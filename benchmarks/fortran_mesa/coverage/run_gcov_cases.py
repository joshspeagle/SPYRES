#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compile and run MESA 26.4.1 test_suite cases against a gcov overlay.

Reads cases from ``benchmarks/history_harness/case_manifest.toml``, builds and
runs each selected case inside an isolated work directory using
``GCOV_PREFIX`` so ``.gcda`` files never land in the overlay, maps executed
lines onto ``benchmarks/dashboard/routine_inventory.json``, and writes
compact per-case JSON files under ``--parsed-dir``.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import tomllib
from typing import Any

COVERAGE_DIR = pathlib.Path(__file__).resolve().parent
if str(COVERAGE_DIR) not in sys.path:
    sys.path.insert(0, str(COVERAGE_DIR))

import aggregate_gcov  # noqa: E402

from spyres.testing.harness import regenerated_inputs  # noqa: E402

REPO_ROOT = aggregate_gcov.REPO_ROOT
DEFAULT_MANIFEST = REPO_ROOT / "benchmarks/history_harness/case_manifest.toml"
DEFAULT_TIMINGS = REPO_ROOT / "benchmarks/history_harness/case_timings.toml"
DEFAULT_TERMINATIONS = (
    REPO_ROOT / "benchmarks/history_harness/mesa_terminations.toml"
)
DEFAULT_EXCEPTIONS = (
    REPO_ROOT / "benchmarks/history_harness/mesa_termination_exceptions.toml"
)
DEFAULT_STAGE_STEPS = (
    REPO_ROOT / "benchmarks/history_harness/mesa_stage_steps.json"
)
DEFAULT_MAX_RSS_GB = 5.5
DEFAULT_MAX_TIMEOUT_SEC = 14400
BUNDLE_ENV_VARS = {
    "op_mono_op4stars": "MESA_OP_MONO_DATA_PATH",
    "op_mono_master_grid": "MESA_OP_MONO_MASTER_GRID",
}
_CODE_RE = re.compile(r"^termination code:\s*(.*)$")
_RUNTIME_RE = re.compile(
    r"runtime \(minutes\), retries, steps\s+"
    r"([0-9.Ee+-]+)\s+(\d+)\s+(\d+)\s*$"
)
_MULTI_RE = re.compile(r"^ read inlist_multi_stars_job\s*$", re.M)
_NUM_STARS_RE = re.compile(r"^ num_stars\s+(\d+)\s*$", re.M)
_BINARY_PHOTO_RE = re.compile(
    r"^\s*save \S*\bb_[^,\s]+.*\bfor model\s+(\d+)\s*$", re.M
)
_STEP_ROW_RE = re.compile(r"^\s+(\d+)\s+\d+\.\d+", re.M)


def _env_path(var_name: str) -> pathlib.Path | None:
    """Return a Path from non-empty environment variable ``var_name``."""
    val = os.environ.get(var_name, "").strip()
    return pathlib.Path(val) if val else None


@dataclasses.dataclass(frozen=True)
class CaseSpec:
    """Manifest target with per-case resource limits and baseline timing."""

    suite: str
    case: str
    max_rss_gb: float
    data_bundles: tuple[str, ...]
    mesa_wall_sec: float | None
    regenerated_inputs: tuple[regenerated_inputs.RegeneratedInput, ...] = ()


def tree_rss_kb(root_pid: int) -> int:
    """Return total resident set size (KiB) of ``root_pid`` and descendants."""
    children: dict[int, list[int]] = {}
    rss_map: dict[int, int] = {}
    for proc_dir in glob.glob("/proc/[0-9]*"):
        try:
            pid = int(os.path.basename(proc_dir))
            with open(f"{proc_dir}/status", encoding="utf-8") as fh:
                ppid = 0
                rss = 0
                for ln in fh:
                    if ln.startswith("PPid:"):
                        ppid = int(ln.split()[1])
                    elif ln.startswith("VmRSS:"):
                        rss = int(ln.split()[1])
                children.setdefault(ppid, []).append(pid)
                rss_map[pid] = rss
        except OSError:
            continue
    total = 0
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        total += rss_map.get(p, 0)
        stack.extend(children.get(p, ()))
    return total


def build_mesa_env(
    overlay_dir: pathlib.Path,
    gcda_dir: pathlib.Path,
    caches_dir: pathlib.Path,
    threads: int,
    mode: str,
) -> dict[str, str]:
    """Build sanitized environment for MESA build and execution."""
    env = os.environ.copy()
    raw_sdk = env.get("MESASDK_ROOT", "").strip()
    if not raw_sdk:
        raise RuntimeError("MESASDK_ROOT environment variable must be set")
    sdk = pathlib.Path(raw_sdk)
    raw_sysdeps = env.get("MESA_SYSDEPS_DIR", "").strip()
    sysdeps = pathlib.Path(raw_sysdeps) if raw_sysdeps else None
    multiarch = (
        env.get("MESA_MULTIARCH", "").strip()
        or f"{platform.machine()}-linux-gnu"
    )
    path_parts: list[str] = [str(sdk / "bin")]
    if sysdeps is not None and sysdeps.is_dir():
        path_parts.extend([str(sysdeps / "bin"), str(sysdeps / "usr" / "bin")])
        lib_dir = str(sysdeps / "usr" / "lib" / multiarch)
        env["LIBRARY_PATH"] = (
            f"{lib_dir}:{env['LIBRARY_PATH']}"
            if env.get("LIBRARY_PATH")
            else lib_dir
        )
        inc_base = sysdeps / "usr" / "include"
        cpath = f"{inc_base}:{inc_base / multiarch}"
        env["CPATH"] = f"{cpath}:{env['CPATH']}" if env.get("CPATH") else cpath
    if env.get("PATH"):
        path_parts.append(env["PATH"])
    env["PATH"] = ":".join(path_parts)
    env["MESASDK_ROOT"] = str(sdk)
    env["MESASDK_MATH_SLOT"] = "crmath"
    env["MESA_DIR"] = str(overlay_dir)
    env["MESA_CACHES_DIR"] = str(caches_dir.resolve())
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["GCOV_PREFIX"] = str(gcda_dir)
    env["GCOV_PREFIX_STRIP"] = "0"
    env.pop("DISPLAY", None)
    if mode == "full":
        env.pop("MESA_SKIP_OPTIONAL", None)
    else:
        env["MESA_SKIP_OPTIONAL"] = "t"
    return env


def validate_isolated_dir(
    path: pathlib.Path,
    label: str,
    forbidden_roots: list[tuple[str, pathlib.Path]],
) -> pathlib.Path:
    """Reject ``path`` equal to or nested with any forbidden root."""
    resolved = path.resolve()
    for root_label, root_path in forbidden_roots:
        root_res = root_path.resolve()
        if (
            resolved == root_res
            or resolved.is_relative_to(root_res)
            or root_res.is_relative_to(resolved)
        ):
            raise ValueError(
                f"{label} ({resolved}) must not equal or nest with "
                f"{root_label} ({root_res})"
            )
    return resolved


def snapshot_directory_tree(
    root: pathlib.Path,
) -> dict[str, tuple[int, int, int]]:
    """Record ``(mode_type, size, mtime_ns)`` for all entries under tree."""
    root_real = os.path.realpath(root)
    snap: dict[str, tuple[int, int, int]] = {}
    st_root = os.lstat(root_real)
    snap["."] = (
        stat.S_IFMT(st_root.st_mode),
        st_root.st_size,
        st_root.st_mtime_ns,
    )
    for dirpath, dirnames, filenames in os.walk(
        root_real, topdown=True, followlinks=False
    ):
        for name in (*dirnames, *filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root_real)
            st = os.lstat(full)
            snap[rel] = (
                stat.S_IFMT(st.st_mode),
                st.st_size,
                st.st_mtime_ns,
            )
    return snap


def verify_tree_unchanged(
    root: pathlib.Path,
    before: dict[str, tuple[int, int, int]],
    context: str,
) -> None:
    """Raise ``RuntimeError`` if any entry under ``root`` changed."""
    after = snapshot_directory_tree(root)
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(
        k for k in (set(after) & set(before)) if after[k] != before[k]
    )
    if added or removed or modified:
        raise RuntimeError(
            f"Pristine MESA_DIR modified during {context}: "
            f"added={added[:5]} removed={removed[:5]} modified={modified[:5]}"
        )


def clean_case_build_artifacts(case_work: pathlib.Path) -> None:
    """Remove pre-copied binaries/objects before compiling with overlay."""
    for name in ("star", "binary", "test_memory"):
        p = case_work / name
        if p.is_file():
            p.unlink()
    mk_dir = case_work / "make"
    if mk_dir.is_dir():
        for p in mk_dir.iterdir():
            if p.is_file() and p.suffix in (
                ".o",
                ".mod",
                ".smod",
                ".gcno",
                ".gcda",
            ):
                p.unlink()
            elif p.is_file() and p.name == ".depend":
                p.unlink()


def _split_stages(
    text: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Split a MESA terminal log into per-stage stats and termination codes."""
    stages: list[dict[str, Any]] = []
    codes: list[str] = []
    current = ""
    for raw in text.splitlines():
        line = raw.rstrip()
        code_m = _CODE_RE.match(line)
        if code_m:
            current = code_m.group(1).strip()
            continue
        run_m = _RUNTIME_RE.search(line)
        if run_m:
            stages.append(
                {
                    "mesa_runtime_min": float(run_m.group(1)),
                    "retries": int(run_m.group(2)),
                    "steps": int(run_m.group(3)),
                }
            )
            codes.append(current)
            current = ""
    if current:
        if codes:
            codes[-1] = current
        else:
            codes.append(current)
    return stages, codes


def last_final_message(text: str) -> str:
    """Return last astero ``have reached ...`` message of the final stage."""
    lines = text.splitlines()
    runs = [
        i for i, line in enumerate(lines) if _RUNTIME_RE.search(line.rstrip())
    ]
    start = runs[-2] + 1 if len(runs) > 1 else 0
    found = [ln.strip() for ln in lines[start:] if "have reached" in ln]
    return found[-1] if found else ""


def parse_mesa_telemetry(out_text: str, suite: str = "star") -> dict[str, Any]:
    """Extract per-stage steps, termination codes, retries, and astero msg."""
    stages, codes = _split_stages(out_text)
    raw_steps = [int(s["steps"]) for s in stages]
    stage_steps = raw_steps
    stage_codes = codes
    if suite == "binary" and raw_steps:
        photos = _BINARY_PHOTO_RE.findall(out_text)
        if len(raw_steps) == 1 and photos:
            stage_steps = [int(photos[-1])]
            stage_codes = codes
    elif raw_steps:
        found = _NUM_STARS_RE.search(out_text)
        if _MULTI_RE.search(out_text) and found is not None:
            n_stars = int(found.group(1))
            if (
                len(raw_steps) == n_stars + 1
                and raw_steps[-1] == raw_steps[n_stars - 1]
            ):
                last_code = codes[-1] or codes[n_stars - 1]
                stage_steps = raw_steps[:n_stars]
                stage_codes = [*codes[: n_stars - 1], last_code]

    if not stage_steps:
        step_hits = _STEP_ROW_RE.findall(out_text)
        if step_hits:
            stage_steps = [int(step_hits[-1])]

    non_empty_codes = [c for c in stage_codes if c]
    term_code = (
        stage_codes[-1]
        if stage_codes and stage_codes[-1]
        else (non_empty_codes[-1] if non_empty_codes else None)
    )
    if term_code is None:
        for pat in (
            r"^(Terminate\b.+?)\s*$",
            r"^(terminate due to\b.+?)\s*$",
            r"^(stop because\b.+?)\s*$",
        ):
            hits = [
                m.group(1).strip() for m in re.finditer(pat, out_text, re.M)
            ]
            if hits:
                term_code = hits[-1]
                break

    return {
        "termination_code": term_code,
        "stage_steps": stage_steps,
        "stage_codes": stage_codes,
        "last_final_message": last_final_message(out_text),
        "steps": stage_steps[-1] if stage_steps else None,
        "retries": stages[-1]["retries"] if stages else None,
        "total_steps_all_stages": sum(stage_steps) if stage_steps else None,
        "total_retries_all_stages": (
            sum(int(s["retries"]) for s in stages) if stages else None
        ),
        "stages": stages,
    }


def load_terminations_reference(
    terminations_path: pathlib.Path,
    exceptions_path: pathlib.Path | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load MESA reference stage steps, codes, and evidence from ledger."""
    if not terminations_path.is_file():
        raise FileNotFoundError(
            f"Missing MESA reference terminations ledger: {terminations_path}"
        )
    data = tomllib.loads(terminations_path.read_text(encoding="utf-8"))
    exc_kinds: dict[tuple[str, str], str] = {}
    if exceptions_path is not None and exceptions_path.is_file():
        exc_raw = tomllib.loads(exceptions_path.read_text(encoding="utf-8"))
        for row in exc_raw.get("exceptions", ()):
            exc_kinds[(str(row["suite"]), str(row["case"]))] = str(
                row.get("kind", "")
            )
    ref: dict[tuple[str, str], dict[str, Any]] = {}
    for run in data.get("runs", ()):
        key = (str(run["suite"]), str(run["case"]))
        entry = dict(run)
        if key in exc_kinds:
            entry["exception_kind"] = exc_kinds[key]
        ref[key] = entry
    return ref


def load_stage_steps_reference(
    stage_steps_path: pathlib.Path,
) -> dict[tuple[str, str], list[int]]:
    """Load MESA reference per-stage step counts from JSON ledger."""
    if not stage_steps_path.is_file():
        raise FileNotFoundError(
            f"Missing MESA reference stage steps ledger: {stage_steps_path}"
        )
    raw = json.loads(stage_steps_path.read_text(encoding="utf-8"))
    cases = raw.get("cases")
    if not isinstance(cases, dict):
        raise ValueError(
            f"Malformed stage steps ledger (missing cases dict): "
            f"{stage_steps_path}"
        )
    out: dict[tuple[str, str], list[int]] = {}
    for cid, entry in cases.items():
        if "/" not in cid or not isinstance(entry, dict):
            continue
        suite, case = cid.split("/", 1)
        out[(suite, case)] = [int(s) for s in entry.get("stage_steps", ())]
    return out


def check_reference_match(
    suite: str,
    case: str,
    out_text: str,
    telem: dict[str, Any],
    ref_entry: dict[str, Any] | None,
    stage_steps_ref: list[int] | None = None,
) -> tuple[bool, str | None]:
    """Verify run stage steps, codes, and exception messages vs MESA 26.4.1."""
    if ref_entry is None:
        return (
            False,
            f"Missing MESA reference entry for {suite}/{case}",
        )
    if str(ref_entry.get("run_status", "")) != "ok":
        return (
            False,
            f"Reference ledger run_status={ref_entry.get('run_status')!r}",
        )
    want_codes = [str(c) for c in ref_entry.get("stage_codes", ())]
    got_codes = [str(c) for c in telem.get("stage_codes", ())]
    if got_codes != want_codes:
        return (
            False,
            f"stage_codes mismatch: got {got_codes!r}, expected {want_codes!r}",
        )

    want_steps = [int(s) for s in ref_entry.get("stage_steps", ())]
    got_steps = [int(s) for s in telem.get("stage_steps", ())]
    if not want_steps and not want_codes:
        # The reference run has no evolution stage (an RSP LINA scan ends
        # in other_rsp_build_model before any stage summary). The run must
        # report no stage either; the model rows it prints are scan models,
        # not steps, and the termination evidence below decides the match,
        # so a reference without evidence cannot match.
        if not ref_entry.get("evidence"):
            return (
                False,
                "reference has no stage and no termination evidence",
            )
        if telem.get("stages") or stage_steps_ref:
            return (
                False,
                f"stage_steps mismatch: got {len(telem.get('stages') or [])} "
                f"stage(s), expected none (mesa_stage_steps.json: "
                f"{stage_steps_ref!r})",
            )
    elif not got_steps or got_steps != want_steps:
        return (
            False,
            f"stage_steps mismatch: got {got_steps!r}, expected {want_steps!r}",
        )
    elif stage_steps_ref is not None:
        want_json_steps = [int(s) for s in stage_steps_ref]
        if got_steps != want_json_steps:
            return (
                False,
                f"mesa_stage_steps.json mismatch: got {got_steps!r}, "
                f"expected {want_json_steps!r}",
            )

    exc_kind = str(ref_entry.get("exception_kind", ""))
    for ev in ref_entry.get("evidence", ()):
        msg = str(ev)
        if exc_kind == "astero_search_message":
            if msg != telem.get("last_final_message", ""):
                return (
                    False,
                    f"astero final message mismatch: expected {msg!r}, "
                    f"got {telem.get('last_final_message', '')!r}",
                )
        elif msg not in out_text:
            return (
                False,
                f"expected reference termination evidence {msg!r} absent",
            )
    return (True, None)


def collect_gcda_pairs(
    gcda_dir: pathlib.Path,
) -> list[tuple[pathlib.Path, pathlib.Path]]:
    """Pair each ``.gcda`` under ``gcda_dir`` with its matching ``.gcno``."""
    pairs: list[tuple[pathlib.Path, pathlib.Path]] = []
    for gcda in sorted(gcda_dir.rglob("*.gcda")):
        rel = gcda.relative_to(gcda_dir)
        orig_gcno = (pathlib.Path("/") / rel).with_suffix(".gcno")
        if not orig_gcno.is_file():
            raise FileNotFoundError(
                f"Missing matching .gcno at {orig_gcno} for runtime {gcda}"
            )
        pairs.append((orig_gcno, gcda))
    return pairs


def collect_case_gcov_pairs(
    case_work: pathlib.Path,
    gcda_dir: pathlib.Path,
) -> tuple[
    list[tuple[pathlib.Path, pathlib.Path]],
    list[tuple[pathlib.Path, pathlib.Path | None]],
]:
    """Return runtime ``gcda`` pairs plus all case ``.gcno`` pairs."""
    gcda_pairs = collect_gcda_pairs(gcda_dir) if gcda_dir.is_dir() else []
    all_pairs: list[tuple[pathlib.Path, pathlib.Path | None]] = []
    seen_gcnos: set[pathlib.Path] = set()
    for gcno, gcda in gcda_pairs:
        seen_gcnos.add(gcno.resolve())
        all_pairs.append((gcno, gcda))
    if case_work.is_dir():
        for gcno in sorted(case_work.rglob("*.gcno")):
            resolved = gcno.resolve()
            if resolved not in seen_gcnos:
                seen_gcnos.add(resolved)
                all_pairs.append((gcno, None))
    return gcda_pairs, all_pairs


def validate_overlay_data_caches(overlay_dir: pathlib.Path) -> list[str]:
    """Ensure ``overlay_dir/data`` isolates hard-wired cache subdirectories."""
    data_dir = overlay_dir / "data"
    if not data_dir.is_dir() or data_dir.is_symlink():
        raise RuntimeError(
            f"Overlay data directory must be a real directory: {data_dir}"
        )
    summary_path = overlay_dir / "gcov_build_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Overlay lacks gcov_build_summary.json: {summary_path}"
        )
    summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
    isolated = summary_doc.get("isolated_data_caches")
    if not isinstance(isolated, list) or not isolated:
        raise RuntimeError(
            f"Overlay {overlay_dir} lacks isolated_data_caches in "
            "gcov_build_summary.json; rebuild overlay first"
        )
    subs = [str(s) for s in isolated]
    for req in ("eosPC_support_data", "kap_data"):
        if req not in subs:
            raise RuntimeError(
                f"Overlay {overlay_dir} missing isolated cache dir for {req}"
            )
    for sub in subs:
        sub_dir = data_dir / sub
        cache_dir = sub_dir / "cache"
        if not sub_dir.is_dir() or sub_dir.is_symlink():
            raise RuntimeError(
                f"Overlay data subdir must be a real directory: {sub_dir}"
            )
        if not cache_dir.is_dir() or cache_dir.is_symlink():
            raise RuntimeError(
                f"Overlay data cache must be a real directory: {cache_dir}"
            )
    return sorted(subs)


def load_timings(
    timings_path: pathlib.Path | None,
) -> dict[tuple[str, str], float]:
    """Load baseline ``mesa_wall_sec`` timings from ``case_timings.toml``."""
    if timings_path is None or not timings_path.is_file():
        return {}
    raw = tomllib.loads(timings_path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], float] = {}
    for entry in raw.get("cases", ()):
        suite = str(entry.get("suite", ""))
        case = str(entry.get("case", ""))
        wall = entry.get("mesa_wall_sec")
        if suite and case and isinstance(wall, (int, float)) and wall > 0:
            out[(suite, case)] = float(wall)
    return out


def case_needs_rel_root(src_case: pathlib.Path) -> bool:
    """Return True if active ``rn`` or ``inlist*`` lines use ``../../..``."""
    rn_path = src_case / "rn"
    if rn_path.is_file():
        for ln in rn_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            s = ln.lstrip()
            if s and not s.startswith("#") and "../../.." in s:
                return True
    for inl in sorted(src_case.glob("inlist*")):
        if not inl.is_file():
            continue
        for ln in inl.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            s = ln.lstrip()
            if s and not s.startswith("!") and "../../.." in s:
                return True
    return False


def stage_case_work(
    src_case: pathlib.Path,
    suite: str,
    case: str,
    slug: str,
    overlay_dir: pathlib.Path,
    work_dir: pathlib.Path,
    *,
    allow_overwrite: bool,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Copy a test_suite case into an isolated work directory."""
    rel_root = case_needs_rel_root(src_case)
    cleanup_root = work_dir / f"_rel_{slug}" if rel_root else work_dir / slug
    work_dir.mkdir(parents=True, exist_ok=True)
    for stale in (work_dir / slug, work_dir / f"_rel_{slug}"):
        if stale.exists():
            if not allow_overwrite:
                raise FileExistsError(
                    f"Refusing to overwrite {stale}; pass --overwrite"
                )
            if stale.parent.resolve() != work_dir.resolve():
                raise ValueError(f"Refusing unsafe rmtree path: {stale}")
            shutil.rmtree(stale)

    if rel_root:
        ts_dir = cleanup_root / suite / "test_suite"
        ts_dir.mkdir(parents=True, exist_ok=True)
        for entry in overlay_dir.iterdir():
            if entry.name in (suite, ".build_gcda"):
                continue
            os.symlink(entry, cleanup_root / entry.name)
        for entry in (overlay_dir / suite).iterdir():
            if entry.name == "test_suite":
                continue
            os.symlink(entry, cleanup_root / suite / entry.name)
        for entry in (overlay_dir / suite / "test_suite").iterdir():
            if entry.name == case:
                continue
            os.symlink(entry, ts_dir / entry.name)
        case_work = ts_dir / case
    else:
        case_work = work_dir / slug

    shutil.copytree(src_case, case_work, symlinks=False)
    clean_case_build_artifacts(case_work)
    (case_work / "gcda").mkdir(parents=True, exist_ok=True)
    return (case_work, cleanup_root)


def resolve_existing_case_work(
    work_dir: pathlib.Path, suite: str, case: str, slug: str
) -> pathlib.Path:
    """Locate an existing case work directory for ``--parse-only`` runs."""
    rel_case = work_dir / f"_rel_{slug}" / suite / "test_suite" / case
    if rel_case.is_dir():
        return rel_case
    return work_dir / slug


def load_manifest_cases(
    manifest_path: pathlib.Path,
    timings_map: dict[tuple[str, str], float],
    suites: set[str],
    selected_cases: list[str] | None,
    excluded_cases: list[str] | None,
    order: str,
    limit: int | None,
) -> list[CaseSpec]:
    """Load ordered :class:`CaseSpec` targets from ``case_manifest.toml``."""
    raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    all_specs: list[CaseSpec] = []
    for c in raw["cases"]:
        suite = str(c["suite"])
        case = str(c["case"])
        raw_rss = c.get("max_rss_gb")
        if isinstance(raw_rss, (int, float)) and float(raw_rss) > 0:
            rss_limit = max(float(raw_rss) + 2.0, DEFAULT_MAX_RSS_GB)
        else:
            rss_limit = DEFAULT_MAX_RSS_GB
        bundles = tuple(str(b) for b in c.get("data_bundles", ()))
        regen = regenerated_inputs.parse_regenerated_inputs(
            c.get("regenerated_inputs"), f"{suite}/{case}"
        )
        all_specs.append(
            CaseSpec(
                suite=suite,
                case=case,
                max_rss_gb=rss_limit,
                data_bundles=bundles,
                mesa_wall_sec=timings_map.get((suite, case)),
                regenerated_inputs=regen,
            )
        )

    if selected_cases:
        want = set(selected_cases)
        filtered = [
            sp
            for sp in all_specs
            if (f"{sp.suite}/{sp.case}" in want or sp.case in want)
            and sp.suite in suites
        ]
        if not filtered:
            raise ValueError(
                f"No manifest cases matched {sorted(suites)} {selected_cases}"
            )
    else:
        filtered = [sp for sp in all_specs if sp.suite in suites]

    if excluded_cases:
        excl = set(excluded_cases)
        filtered = [
            sp
            for sp in filtered
            if f"{sp.suite}/{sp.case}" not in excl and sp.case not in excl
        ]

    if order == "fastest":
        filtered.sort(
            key=lambda sp: (
                sp.mesa_wall_sec
                if sp.mesa_wall_sec is not None
                else float("inf"),
                sp.suite,
                sp.case,
            )
        )

    if limit is not None:
        filtered = filtered[:limit]
    return filtered


def compute_case_timeout(
    spec: CaseSpec,
    base_timeout_sec: int,
    timeout_mult: float,
    max_timeout_sec: int,
) -> int:
    """Compute effective timeout (seconds) from baseline timing metadata."""
    eff = base_timeout_sec
    if spec.mesa_wall_sec is not None and spec.mesa_wall_sec > 0:
        eff = max(eff, int(timeout_mult * spec.mesa_wall_sec))
    if max_timeout_sec > 0:
        eff = min(max_timeout_sec, eff)
    return eff


def validate_case_data_bundles(spec: CaseSpec) -> None:
    """Require all declared data bundle env vars to be populated."""
    case_id = f"{spec.suite}/{spec.case}"
    for bundle in spec.data_bundles:
        env_key = BUNDLE_ENV_VARS.get(bundle)
        if env_key is None:
            raise RuntimeError(
                f"{case_id} declares unknown data_bundle={bundle!r}"
            )
        if not os.environ.get(env_key, "").strip():
            raise RuntimeError(
                f"{case_id} declares data_bundle={bundle!r} "
                f"but required env var {env_key} is unset"
            )


def run_single_case(
    spec: CaseSpec,
    *,
    mesa_dir: pathlib.Path,
    overlay_dir: pathlib.Path,
    work_dir: pathlib.Path,
    parsed_dir: pathlib.Path,
    caches_dir: pathlib.Path,
    caches_dir_started_empty: bool | None,
    provenance: dict[str, Any],
    mapper: aggregate_gcov.InventoryMapper,
    gcov_bin: str,
    mode: str,
    threads: int,
    timeout_sec: int,
    max_rss_gb: float,
    overwrite: bool,
    parse_only: bool,
    cleanup_work: bool,
    isolated_data_caches: list[str] | tuple[str, ...] = (),
    catalog_routine_keys: frozenset[str] = frozenset(),
    catalog_forum_keys: frozenset[str] = frozenset(),
    catalog_frag_keys: frozenset[str] = frozenset(),
    terminations_ref: dict[tuple[str, str], dict[str, Any]] | None = None,
    stage_steps_ref: dict[tuple[str, str], list[int]] | None = None,
    pristine_snapshot: dict[str, tuple[int, int, int]] | None = None,
) -> dict[str, Any]:
    """Build (if needed), execute, and parse gcov coverage for one case."""
    suite = spec.suite
    case = spec.case
    case_id = f"{suite}/{case}"
    slug = f"{suite}__{case}"
    out_json = parsed_dir / f"{slug}.json"

    if not parse_only:
        validate_case_data_bundles(spec)

    compile_s = 0.0
    wall_s = 0.0
    peak_rss_kb = 0
    rn_rc = 0
    compile_failed = False
    timed_out = False
    rss_killed = False
    error_msg: str | None = None
    cleanup_root: pathlib.Path | None = None
    gcda_pairs: list[tuple[pathlib.Path, pathlib.Path]] = []
    all_gcov_pairs: list[tuple[pathlib.Path, pathlib.Path | None]] = []
    compiled_files: list[str] = []
    compact_routines: dict[str, dict[str, Any]] = {}
    compact_forum: dict[str, dict[str, Any]] = {}
    compact_frags: dict[str, dict[str, Any]] = {}
    compact_zero_inc: dict[str, dict[str, Any]] = {}
    unresolved_overlay_files: list[str] = []
    routines_exec_count = 0
    forum_exec_count = 0
    frags_exec_count = 0
    lines_executed = 0
    dek_inc_exec = 0
    fypp_exec = 0
    out_text = ""
    overlay_caches_empty: dict[str, bool] = {}
    caches_before: set[str] = set()
    ov_caches_before: dict[str, set[str]] = {}
    caches_dir_files_created: list[str] = []
    overlay_cache_files_created: dict[str, list[str]] = {}

    if parse_only:
        if not out_json.is_file():
            raise FileNotFoundError(
                f"--parse-only requires prior per-case JSON at {out_json}"
            )
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        prev_rc = prev.get("rn_exit_code")
        if not isinstance(prev_rc, int):
            raise ValueError(
                f"--parse-only requires integer rn_exit_code in {out_json}"
            )
        compile_s = float(prev.get("compile_s", 0.0))
        wall_s = float(prev.get("wall_s", 0.0))
        peak_rss_kb = round(float(prev.get("peak_rss_mb", 0.0)) * 1024.0)
        rn_rc = prev_rc
        prev_ce = prev.get("caches_dir_started_empty")
        if caches_dir_started_empty is None and isinstance(prev_ce, bool):
            caches_dir_started_empty = prev_ce
        prev_ov_caches = prev.get("overlay_data_caches_started_empty")
        if isinstance(prev_ov_caches, dict):
            overlay_caches_empty = {
                str(k): bool(v) for k, v in prev_ov_caches.items()
            }
        prev_c_created = prev.get("caches_dir_files_created")
        if isinstance(prev_c_created, list):
            caches_dir_files_created = sorted(
                {str(x) for x in prev_c_created if isinstance(x, str) and x}
            )
        prev_ov_created = prev.get("overlay_cache_files_created")
        if isinstance(prev_ov_created, dict):
            overlay_cache_files_created = {
                str(k): sorted({str(x) for x in v if isinstance(x, str) and x})
                for k, v in prev_ov_created.items()
                if isinstance(v, list)
            }
        case_work = resolve_existing_case_work(work_dir, suite, case, slug)
        gcda_dir = case_work / "gcda"
    else:
        caches_dir.mkdir(parents=True, exist_ok=True)
        caches_before = aggregate_gcov.list_relative_files(caches_dir)
        caches_dir_started_empty = not caches_before
        ov_caches_before = {
            sub: aggregate_gcov.list_relative_files(
                overlay_dir / "data" / sub / "cache"
            )
            for sub in sorted(isolated_data_caches)
        }
        overlay_caches_empty = {
            sub: not files for sub, files in ov_caches_before.items()
        }
        src_case = mesa_dir / suite / "test_suite" / case
        if not src_case.is_dir():
            raise FileNotFoundError(
                f"Missing pristine test_suite case: {src_case}"
            )
        src_case = regenerated_inputs.stage_case_dir(
            suite, src_case, spec.regenerated_inputs, REPO_ROOT
        )
        case_work, cleanup_root = stage_case_work(
            src_case,
            suite,
            case,
            slug,
            overlay_dir,
            work_dir,
            allow_overwrite=overwrite,
        )
        gcda_dir = case_work / "gcda"

    caches_dir.mkdir(parents=True, exist_ok=True)
    env = build_mesa_env(overlay_dir, gcda_dir, caches_dir, threads, mode)

    try:
        if not parse_only:
            t_mk0 = time.monotonic()
            if (case_work / "Makefile").is_file() or (
                case_work / "makefile"
            ).is_file():
                mk_cmd = [
                    "make",
                    f"MESA_DIR={overlay_dir}",
                    "WITH_PGSTAR=no",
                ]
            else:
                mk_cmd = ["make", "-C", "make", f"MESA_DIR={overlay_dir}"]
            try:
                with (case_work / "mk.log").open(
                    "w", encoding="utf-8"
                ) as mk_fh:
                    subprocess.run(
                        mk_cmd,
                        cwd=case_work,
                        env=env,
                        stdout=mk_fh,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            except subprocess.CalledProcessError as exc:
                compile_failed = True
                rn_rc = exc.returncode
                error_msg = f"make failed with exit code {exc.returncode}"
            compile_s = round(time.monotonic() - t_mk0, 3)

            if not compile_failed:
                out_log = case_work / "out.txt"
                t_rn0 = time.monotonic()
                with out_log.open("w", encoding="utf-8") as out_fh:
                    proc = subprocess.Popen(
                        ["bash", "./rn"],
                        cwd=case_work,
                        env=env,
                        stdout=out_fh,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    max_rss_kb = (
                        int(max_rss_gb * 1024 * 1024) if max_rss_gb > 0 else 0
                    )
                    try:
                        while proc.poll() is None:
                            rss_now = tree_rss_kb(proc.pid)
                            if rss_now > peak_rss_kb:
                                peak_rss_kb = rss_now
                            if max_rss_kb > 0 and rss_now > max_rss_kb:
                                rss_killed = True
                                error_msg = (
                                    f"RSS exceeded {max_rss_gb:.2f} GiB "
                                    f"(peak {peak_rss_kb / 1024.0:.1f} MB)"
                                )
                                os.killpg(proc.pid, signal.SIGKILL)
                                break
                            if (time.monotonic() - t_rn0) > timeout_sec:
                                timed_out = True
                                error_msg = f"Timed out after {timeout_sec}s"
                                os.killpg(proc.pid, signal.SIGKILL)
                                break
                            time.sleep(0.25)
                        rn_rc = proc.wait(timeout=30)
                    except Exception as exc:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
                            pass
                        error_msg = f"Runner error: {exc}"
                        if rn_rc == 0:
                            rn_rc = -1
                wall_s = round(time.monotonic() - t_rn0, 3)

            if pristine_snapshot is not None:
                verify_tree_unchanged(mesa_dir, pristine_snapshot, case_id)

        leaked_overlay = list(overlay_dir.rglob("*.gcda"))
        if leaked_overlay:
            raise RuntimeError(
                f".gcda leaked into overlay during {case_id}: "
                f"{leaked_overlay[:5]}"
            )

        gcda_pairs, all_gcov_pairs = collect_case_gcov_pairs(
            case_work, gcda_dir
        )
        if all_gcov_pairs and gcda_pairs:
            docs = aggregate_gcov.run_gcov_staged(all_gcov_pairs, gcov_bin)
            mapped = aggregate_gcov.extract_gcov_coverage(
                docs, mapper, overlay_dir, case_work
            )
            compiled_files = list(mapped["compiled_files"])
            unresolved_overlay_files = mapped["unresolved_overlay_files"]
            for r_key, rec in mapped["routines"].items():
                hits = rec["hit_lines"]
                if not hits and r_key in catalog_routine_keys:
                    continue
                if hits:
                    routines_exec_count += 1
                    lines_executed += len(hits)
                    if rec["file"].endswith((".dek", ".inc", ".incl")):
                        dek_inc_exec += 1
                    elif rec["file"].endswith((".fypp", ".fpp")):
                        fypp_exec += 1
                compact_routines[r_key] = {
                    "file": rec["file"],
                    "routine": rec["routine"],
                    "module": rec["module"],
                    "instrumented_lines": rec["instrumented_lines"],
                    "hit_lines": hits,
                }

            for r_key, rec in mapped["forum_routines"].items():
                hits = rec["hit_lines"]
                if not hits and r_key in catalog_forum_keys:
                    continue
                if hits:
                    forum_exec_count += 1
                    lines_executed += len(hits)
                    if rec["file"].endswith((".fypp", ".fpp")):
                        fypp_exec += 1
                compact_forum[r_key] = {
                    "file": rec["file"],
                    "routine": rec["routine"],
                    "routine_key": rec["routine_key"],
                    "module": rec["module"],
                    "first": rec.get("first", 0),
                    "instrumented_lines": rec["instrumented_lines"],
                    "hit_lines": hits,
                }

            for f_key, rec in mapped["included_fragments"].items():
                hits = rec["hit_lines"]
                if not hits and f_key in catalog_frag_keys:
                    continue
                if hits:
                    frags_exec_count += 1
                    lines_executed += len(hits)
                    dek_inc_exec += 1
                compact_frags[f_key] = {
                    "file": rec["file"],
                    "routine": rec["routine"],
                    "routine_key": rec["routine_key"],
                    "module": rec["module"],
                    "first": rec.get("first", 0),
                    "host_file": rec.get("host_file", ""),
                    "enclosing_routines": rec.get("enclosing_routines", []),
                    "instrumented_lines": rec["instrumented_lines"],
                    "hit_lines": hits,
                }

            for inc_file, rec in mapped["zero_routine_includes"].items():
                if rec["hit_lines"]:
                    compact_zero_inc[inc_file] = {
                        "file": rec["file"],
                        "module": rec["module"],
                        "instrumented_count": len(rec["instrumented_lines"]),
                        "hit_lines": rec["hit_lines"],
                        "host_files": rec["host_files"],
                    }
        elif not gcda_pairs and error_msg is None:
            error_msg = f"Zero .gcda files produced in {gcda_dir}"

        out_txt_path = case_work / "out.txt"
        out_text = (
            out_txt_path.read_text(encoding="utf-8", errors="replace")
            if out_txt_path.is_file()
            else ""
        )
    finally:
        if not parse_only:
            caches_dir_files_created = sorted(
                aggregate_gcov.list_relative_files(caches_dir) - caches_before
            )
            overlay_cache_files_created = {
                sub: sorted(
                    aggregate_gcov.list_relative_files(
                        overlay_dir / "data" / sub / "cache"
                    )
                    - ov_caches_before.get(sub, set())
                )
                for sub in sorted(isolated_data_caches)
            }
        if (
            cleanup_work
            and not parse_only
            and cleanup_root is not None
            and cleanup_root.exists()
        ):
            if cleanup_root.parent.resolve() != work_dir.resolve():
                raise ValueError(f"Refusing unsafe rmtree path: {cleanup_root}")
            shutil.rmtree(cleanup_root)

    telem = parse_mesa_telemetry(out_text, suite=suite)

    status = "ok"
    if compile_failed:
        status = "compile_failed"
    elif timed_out:
        status = "timeout"
    elif rss_killed:
        status = "rss_exceeded"
    elif rn_rc != 0:
        status = "failed"
        if error_msg is None:
            error_msg = f"./rn exited with code {rn_rc}"
    elif "this test was intentionally skipped" in out_text.lower():
        status = "skipped_upstream"
    elif not gcda_pairs:
        status = "no_gcda"

    ref_matched: bool | None = None
    if status == "ok" and terminations_ref is not None:
        stage_entry: list[int] | None = None
        if stage_steps_ref is not None:
            stage_entry = stage_steps_ref.get((suite, case))
            if stage_entry is None:
                ref_matched = False
                ref_reason = (
                    f"Missing MESA reference stage steps entry for "
                    f"{suite}/{case}"
                )
        if ref_matched is None:
            ref_matched, ref_reason = check_reference_match(
                suite,
                case,
                out_text,
                telem,
                terminations_ref.get((suite, case)),
                stage_steps_ref=stage_entry,
            )
        if not ref_matched:
            status = "ref_mismatch"
            error_msg = ref_reason

    payload: dict[str, Any] = {
        "schema_version": aggregate_gcov.SCHEMA_VERSION,
        "provenance": provenance,
        "caches_dir": str(caches_dir.resolve()),
        "caches_dir_started_empty": caches_dir_started_empty,
        "overlay_data_caches_started_empty": overlay_caches_empty,
        "caches_dir_files_created": caches_dir_files_created,
        "overlay_cache_files_created": overlay_cache_files_created,
        "case_id": case_id,
        "suite": suite,
        "case": case,
        "mode": mode,
        "status": status,
        "rn_exit_code": rn_rc,
        "timeout_sec_limit": timeout_sec,
        "max_rss_gb_limit": max_rss_gb,
        "compile_s": compile_s,
        "wall_s": wall_s,
        "peak_rss_mb": round(peak_rss_kb / 1024.0, 2),
        "termination_code": telem["termination_code"],
        "stage_steps": telem["stage_steps"],
        "stage_codes": telem["stage_codes"],
        "steps": telem["steps"],
        "retries": telem["retries"],
        "ref_matched": ref_matched,
        "gcda_count": len(gcda_pairs),
        "compiled_files": compiled_files,
        "routines_executed": routines_exec_count,
        "forum_routines_executed": forum_exec_count,
        "included_fragments_executed": frags_exec_count,
        "lines_executed": lines_executed,
        "dek_inc_routines_executed": dek_inc_exec,
        "fypp_routines_executed": fypp_exec,
        "zero_routine_includes": compact_zero_inc,
        "routines": compact_routines,
        "forum_routines": compact_forum,
        "included_fragments": compact_frags,
        "unresolved_overlay_files": unresolved_overlay_files,
    }
    if error_msg is not None:
        payload["error"] = error_msg

    parsed_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )

    return {
        k: v
        for k, v in payload.items()
        if k
        not in (
            "compiled_files",
            "routines",
            "forum_routines",
            "included_fragments",
            "zero_routine_includes",
            "caches_dir_files_created",
            "overlay_cache_files_created",
        )
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to run MESA coverage cases and aggregate outputs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    ap.add_argument(
        "--timings-toml", type=pathlib.Path, default=DEFAULT_TIMINGS
    )
    ap.add_argument(
        "--terminations-toml",
        type=pathlib.Path,
        default=DEFAULT_TERMINATIONS,
    )
    ap.add_argument(
        "--exceptions-toml", type=pathlib.Path, default=DEFAULT_EXCEPTIONS
    )
    ap.add_argument(
        "--stage-steps-json", type=pathlib.Path, default=DEFAULT_STAGE_STEPS
    )
    ap.add_argument(
        "--mesa-dir", type=pathlib.Path, default=_env_path("MESA_DIR")
    )
    ap.add_argument(
        "--overlay-dir", type=pathlib.Path, default=_env_path("GCOV_OVERLAY")
    )
    ap.add_argument(
        "--work-dir", type=pathlib.Path, default=_env_path("GCOV_WORK")
    )
    ap.add_argument(
        "--parsed-dir", type=pathlib.Path, default=_env_path("GCOV_PARSED")
    )
    ap.add_argument(
        "--caches-dir",
        type=pathlib.Path,
        default=_env_path("MESA_CACHES_DIR"),
        help="Per-sweep MESA_CACHES_DIR outside $MESA_DIR and $GCOV_OVERLAY.",
    )
    ap.add_argument("--suites", default="star,binary,astero")
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--exclude-cases", nargs="*", default=None)
    ap.add_argument(
        "--order", choices=("manifest", "fastest"), default="manifest"
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mode", choices=("skip", "full"), default="skip")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout-sec", type=int, default=1800)
    ap.add_argument("--timeout-mult", type=float, default=6.0)
    ap.add_argument(
        "--max-timeout-sec", type=int, default=DEFAULT_MAX_TIMEOUT_SEC
    )
    ap.add_argument("--max-rss-gb", type=float, default=0.0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help=(
            "Skip cases with ok + matching-provenance JSONs; "
            "implicitly overwrites work dirs for non-ok or stale cases."
        ),
    )
    ap.add_argument("--parse-only", action="store_true")
    ap.add_argument("--cleanup-work", action="store_true")
    ap.add_argument("--rebuild-catalog", action="store_true")
    ap.add_argument("--out-tsv", type=pathlib.Path, default=None)
    ap.add_argument("--executed-only", action="store_true")
    ap.add_argument("--all-inventory", action="store_true")
    ap.add_argument("--allow-incomplete", action="store_true")
    ns = ap.parse_args(argv)

    if ns.mesa_dir is None:
        ap.error("--mesa-dir or $MESA_DIR is required")
    if ns.overlay_dir is None:
        ap.error("--overlay-dir or $GCOV_OVERLAY is required")
    if ns.work_dir is None:
        ap.error("--work-dir or $GCOV_WORK is required")
    if ns.parsed_dir is None:
        ap.error("--parsed-dir or $GCOV_PARSED is required")
    if ns.caches_dir is None:
        ap.error("--caches-dir or $MESA_CACHES_DIR is required")

    if not (ns.overlay_dir / ".spyres_gcov_overlay").is_file():
        raise SystemExit(f"ERROR: {ns.overlay_dir} lacks .spyres_gcov_overlay")

    validate_isolated_dir(
        ns.overlay_dir,
        "--overlay-dir",
        [("MESA_DIR", ns.mesa_dir)],
    )
    validate_isolated_dir(
        ns.caches_dir,
        "--caches-dir",
        [("MESA_DIR", ns.mesa_dir), ("GCOV_OVERLAY", ns.overlay_dir)],
    )
    validate_isolated_dir(
        ns.work_dir,
        "--work-dir",
        [("MESA_DIR", ns.mesa_dir), ("GCOV_OVERLAY", ns.overlay_dir)],
    )
    validate_isolated_dir(
        ns.parsed_dir,
        "--parsed-dir",
        [("MESA_DIR", ns.mesa_dir), ("GCOV_OVERLAY", ns.overlay_dir)],
    )

    suites = (
        {"star", "binary", "astero"}
        if ns.suites == "all"
        else {s.strip() for s in ns.suites.split(",") if s.strip()}
    )
    timings_map = load_timings(ns.timings_toml)
    targets = load_manifest_cases(
        ns.manifest,
        timings_map,
        suites,
        ns.cases,
        ns.exclude_cases,
        ns.order,
        ns.limit,
    )
    if not ns.parse_only:
        for spec in targets:
            validate_case_data_bundles(spec)

    isolated_data_caches: list[str] = []
    if not ns.parse_only:
        isolated_data_caches = validate_overlay_data_caches(ns.overlay_dir)

    terminations_ref = load_terminations_reference(
        ns.terminations_toml, ns.exceptions_toml
    )
    stage_steps_ref = load_stage_steps_reference(ns.stage_steps_json)
    mapper = aggregate_gcov.InventoryMapper(REPO_ROOT)
    gcov_bin = aggregate_gcov.find_gcov_bin()
    provenance = aggregate_gcov.compute_overlay_provenance(
        ns.overlay_dir, mapper, verify_sources=True
    )

    catalog_path = ns.parsed_dir / "_overlay_gcno_catalog.json"
    if ns.rebuild_catalog or not catalog_path.is_file():
        print(f"Building overlay .gcno catalog at {catalog_path}...")
        cat_doc = aggregate_gcov.build_overlay_catalog(
            ns.overlay_dir, catalog_path, mapper, gcov_bin, verify_sources=True
        )
        print(
            f"Catalog ready: gcno={cat_doc['gcno_count']} "
            f"routines={cat_doc['routines_count']} "
            f"forum={cat_doc['forum_routines_count']} "
            f"frags={cat_doc['included_fragments_count']}"
        )
    else:
        cat_doc = json.loads(catalog_path.read_text(encoding="utf-8"))
        if cat_doc.get(
            "schema_version"
        ) != aggregate_gcov.SCHEMA_VERSION or not (
            aggregate_gcov._provenance_matches(
                cat_doc.get("provenance"), provenance
            )
        ):
            raise SystemExit(
                f"ERROR: catalog {catalog_path} provenance/schema is stale; "
                "re-run with --rebuild-catalog"
            )

    catalog_routine_keys = frozenset(cat_doc.get("routines", {}).keys())
    catalog_forum_keys = frozenset(cat_doc.get("forum_routines", {}).keys())
    catalog_frag_keys = frozenset(cat_doc.get("included_fragments", {}).keys())

    ns.caches_dir.mkdir(parents=True, exist_ok=True)
    pristine_snapshot = (
        None if ns.parse_only else snapshot_directory_tree(ns.mesa_dir)
    )

    summaries: list[dict[str, Any]] = []
    for spec in targets:
        case_id = f"{spec.suite}/{spec.case}"
        out_json = ns.parsed_dir / f"{spec.suite}__{spec.case}.json"
        if ns.skip_existing and not ns.overwrite and out_json.is_file():
            try:
                existing = json.loads(out_json.read_text(encoding="utf-8"))
                if (
                    existing.get("status") == "ok"
                    and existing.get("schema_version")
                    == aggregate_gcov.SCHEMA_VERSION
                    and aggregate_gcov._provenance_matches(
                        existing.get("provenance"), provenance
                    )
                ):
                    print(f"=== Skipping existing ok case {case_id} ===")
                    summaries.append(
                        {
                            k: v
                            for k, v in existing.items()
                            if k
                            not in (
                                "compiled_files",
                                "routines",
                                "forum_routines",
                                "included_fragments",
                                "zero_routine_includes",
                                "caches_dir_files_created",
                                "overlay_cache_files_created",
                            )
                        }
                    )
                    continue
            except (OSError, json.JSONDecodeError):
                pass

        eff_timeout = compute_case_timeout(
            spec, ns.timeout_sec, ns.timeout_mult, ns.max_timeout_sec
        )
        eff_rss_gb = ns.max_rss_gb if ns.max_rss_gb > 0 else spec.max_rss_gb
        print(
            f"=== Running gcov case {case_id} "
            f"(timeout={eff_timeout}s, max_rss={eff_rss_gb:.1f}GiB) ==="
        )
        pre_caches: set[str] = set()
        pre_ov: dict[str, set[str]] = {}
        if not ns.parse_only:
            pre_caches = aggregate_gcov.list_relative_files(ns.caches_dir)
            pre_ov = {
                sub: aggregate_gcov.list_relative_files(
                    ns.overlay_dir / "data" / sub / "cache"
                )
                for sub in sorted(isolated_data_caches)
            }
        try:
            res = run_single_case(
                spec,
                mesa_dir=ns.mesa_dir,
                overlay_dir=ns.overlay_dir,
                work_dir=ns.work_dir,
                parsed_dir=ns.parsed_dir,
                caches_dir=ns.caches_dir,
                caches_dir_started_empty=None,
                provenance=provenance,
                mapper=mapper,
                gcov_bin=gcov_bin,
                mode=ns.mode,
                threads=ns.threads,
                timeout_sec=eff_timeout,
                max_rss_gb=eff_rss_gb,
                overwrite=ns.overwrite or ns.skip_existing,
                parse_only=ns.parse_only,
                cleanup_work=ns.cleanup_work,
                isolated_data_caches=isolated_data_caches,
                catalog_routine_keys=catalog_routine_keys,
                catalog_forum_keys=catalog_forum_keys,
                catalog_frag_keys=catalog_frag_keys,
                terminations_ref=terminations_ref,
                stage_steps_ref=stage_steps_ref,
                pristine_snapshot=pristine_snapshot,
            )
        except Exception as exc:
            err_str = str(exc)
            if (
                ".gcda leaked" in err_str
                or "Pristine MESA_DIR modified" in err_str
            ):
                raise
            c_created = (
                sorted(
                    aggregate_gcov.list_relative_files(ns.caches_dir)
                    - pre_caches
                )
                if not ns.parse_only
                else []
            )
            ov_created = (
                {
                    sub: sorted(
                        aggregate_gcov.list_relative_files(
                            ns.overlay_dir / "data" / sub / "cache"
                        )
                        - pre_ov.get(sub, set())
                    )
                    for sub in sorted(isolated_data_caches)
                }
                if not ns.parse_only
                else {}
            )
            res = {
                "schema_version": aggregate_gcov.SCHEMA_VERSION,
                "provenance": provenance,
                "caches_dir": str(ns.caches_dir.resolve()),
                "caches_dir_started_empty": (
                    not pre_caches if not ns.parse_only else None
                ),
                "overlay_data_caches_started_empty": (
                    {sub: not files for sub, files in pre_ov.items()}
                    if not ns.parse_only
                    else {}
                ),
                "caches_dir_files_created": c_created,
                "overlay_cache_files_created": ov_created,
                "case_id": case_id,
                "suite": spec.suite,
                "case": spec.case,
                "mode": ns.mode,
                "status": "failed",
                "error": err_str,
            }
            ns.parsed_dir.mkdir(parents=True, exist_ok=True)
            out_json.write_text(
                json.dumps(res, indent=1, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(res, sort_keys=True))
        summaries.append(res)

    if pristine_snapshot is not None:
        verify_tree_unchanged(
            ns.mesa_dir, pristine_snapshot, "end of coverage sweep"
        )

    if ns.out_tsv is not None:
        agg = aggregate_gcov.aggregate_parsed_cases(
            ns.parsed_dir,
            catalog_path,
            ns.out_tsv,
            executed_only=ns.executed_only,
            all_inventory=ns.all_inventory,
            allow_incomplete=ns.allow_incomplete,
            overlay_dir=ns.overlay_dir,
            caches_dir=ns.caches_dir,
            manifest_path=ns.manifest,
            repo_root=REPO_ROOT,
        )
        print("=== Aggregated TSV summary ===")
        print(json.dumps(agg, indent=2, sort_keys=True))

    failed = [s for s in summaries if s["status"] != "ok"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
