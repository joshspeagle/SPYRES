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
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from typing import Any

COVERAGE_DIR = pathlib.Path(__file__).resolve().parent
if str(COVERAGE_DIR) not in sys.path:
    sys.path.insert(0, str(COVERAGE_DIR))

import aggregate_gcov  # noqa: E402

REPO_ROOT = aggregate_gcov.REPO_ROOT
DEFAULT_MANIFEST = REPO_ROOT / "benchmarks/history_harness/case_manifest.toml"
DEFAULT_TIMINGS = REPO_ROOT / "benchmarks/history_harness/case_timings.toml"
DEFAULT_MAX_RSS_GB = 8.0
DEFAULT_MAX_TIMEOUT_SEC = 14400
BUNDLE_ENV_VARS = {
    "op_mono_op4stars": "MESA_OP_MONO_DATA_PATH",
    "op_mono_master_grid": "MESA_OP_MONO_MASTER_GRID",
}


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
    path_parts: list[str] = [str(sdk / "bin")]
    if sysdeps is not None and sysdeps.is_dir():
        path_parts.extend([str(sysdeps / "bin"), str(sysdeps / "usr" / "bin")])
        lib_dir = str(sysdeps / "usr" / "lib" / "x86_64-linux-gnu")
        env["LIBRARY_PATH"] = (
            f"{lib_dir}:{env['LIBRARY_PATH']}"
            if env.get("LIBRARY_PATH")
            else lib_dir
        )
        inc_base = sysdeps / "usr" / "include"
        cpath = f"{inc_base}:{inc_base / 'x86_64-linux-gnu'}"
        env["CPATH"] = f"{cpath}:{env['CPATH']}" if env.get("CPATH") else cpath
    if env.get("PATH"):
        path_parts.append(env["PATH"])
    env["PATH"] = ":".join(path_parts)
    env["MESASDK_ROOT"] = str(sdk)
    env["MESASDK_MATH_SLOT"] = "crmath"
    env["MESA_DIR"] = str(overlay_dir)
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


def parse_mesa_telemetry(out_text: str) -> dict[str, Any]:
    """Extract termination code, step counts, and retry counts from out.txt."""
    stages: list[dict[str, Any]] = []
    for m in re.finditer(
        r"runtime \(minutes\), retries, steps\s+([0-9.Ee+-]+)\s+(\d+)\s+(\d+)",
        out_text,
    ):
        stages.append(
            {
                "mesa_runtime_min": float(m.group(1)),
                "retries": int(m.group(2)),
                "steps": int(m.group(3)),
            }
        )
    terms = [
        m.group(1).strip()
        for m in re.finditer(r"^termination code:\s*(.+?)\s*$", out_text, re.M)
    ]
    if not terms:
        for pat in (
            r"^(Terminate\b.+?)\s*$",
            r"^(terminate due to\b.+?)\s*$",
            r"^(stop because\b.+?)\s*$",
        ):
            found = [
                m.group(1).strip() for m in re.finditer(pat, out_text, re.M)
            ]
            if found:
                terms = found
                break
    return {
        "termination_code": terms[-1] if terms else None,
        "steps": stages[-1]["steps"] if stages else None,
        "retries": stages[-1]["retries"] if stages else None,
        "total_steps_all_stages": sum(s["steps"] for s in stages)
        if stages
        else None,
        "total_retries_all_stages": (
            sum(s["retries"] for s in stages) if stages else None
        ),
        "stages": stages,
    }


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
        all_specs.append(
            CaseSpec(
                suite=suite,
                case=case,
                max_rss_gb=rss_limit,
                data_bundles=bundles,
                mesa_wall_sec=timings_map.get((suite, case)),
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


def run_single_case(
    spec: CaseSpec,
    *,
    mesa_dir: pathlib.Path,
    overlay_dir: pathlib.Path,
    work_dir: pathlib.Path,
    parsed_dir: pathlib.Path,
    mapper: aggregate_gcov.InventoryMapper,
    gcov_bin: str,
    mode: str,
    threads: int,
    timeout_sec: int,
    max_rss_gb: float,
    overwrite: bool,
    parse_only: bool,
    cleanup_work: bool,
) -> dict[str, Any]:
    """Build (if needed), execute, and parse gcov coverage for one MESA case."""
    suite = spec.suite
    case = spec.case
    case_id = f"{suite}/{case}"
    slug = f"{suite}__{case}"
    out_json = parsed_dir / f"{slug}.json"

    for bundle in spec.data_bundles:
        env_key = BUNDLE_ENV_VARS.get(bundle)
        if env_key and not os.environ.get(env_key):
            print(
                f"WARNING: {case_id} declares data_bundle={bundle!r} "
                f"but {env_key} is unset",
                file=sys.stderr,
            )

    compile_s = 0.0
    wall_s = 0.0
    peak_rss_kb = 0
    rn_rc = 0
    compile_failed = False
    timed_out = False
    rss_killed = False
    error_msg: str | None = None
    cleanup_root: pathlib.Path | None = None
    pairs: list[tuple[pathlib.Path, pathlib.Path]] = []
    compact_routines: dict[str, dict[str, Any]] = {}
    compact_zero_inc: dict[str, dict[str, Any]] = {}
    unresolved_overlay_files: list[str] = []
    lines_executed = 0
    dek_inc_exec = 0
    fypp_exec = 0
    out_text = ""

    if parse_only and out_json.is_file():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        compile_s = float(prev.get("compile_s", 0.0))
        wall_s = float(prev.get("wall_s", 0.0))
        peak_rss_kb = round(float(prev.get("peak_rss_mb", 0.0)) * 1024.0)
        rn_rc = int(prev.get("rn_exit_code", 0))

    if parse_only:
        case_work = resolve_existing_case_work(work_dir, suite, case, slug)
        gcda_dir = case_work / "gcda"
    else:
        src_case = mesa_dir / suite / "test_suite" / case
        if not src_case.is_dir():
            raise FileNotFoundError(
                f"Missing pristine test_suite case: {src_case}"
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

    env = build_mesa_env(overlay_dir, gcda_dir, threads, mode)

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

        leaked_overlay = list(overlay_dir.rglob("*.gcda"))
        if leaked_overlay:
            raise RuntimeError(
                f".gcda leaked into overlay during {case_id}: "
                f"{leaked_overlay[:5]}"
            )

        if gcda_dir.is_dir():
            pairs = collect_gcda_pairs(gcda_dir)
        if pairs:
            docs = aggregate_gcov.run_gcov_staged(
                [(no, da) for no, da in pairs], gcov_bin
            )
            mapped = aggregate_gcov.extract_gcov_coverage(
                docs, mapper, overlay_dir, case_work
            )
            unresolved_overlay_files = mapped["unresolved_overlay_files"]
            for r_key, rec in mapped["routines"].items():
                hits = rec["hit_lines"]
                if not hits:
                    continue
                lines_executed += len(hits)
                if rec["file"].endswith((".dek", ".inc", ".incl")):
                    dek_inc_exec += 1
                elif rec["file"].endswith((".fypp", ".fpp")):
                    fypp_exec += 1
                entry_out: dict[str, Any] = {
                    "file": rec["file"],
                    "routine": rec["routine"],
                    "module": rec["module"],
                    "instrumented_lines": rec["instrumented_lines"],
                    "hit_lines": hits,
                }
                compact_routines[r_key] = entry_out

            for inc_file, rec in mapped["zero_routine_includes"].items():
                if rec["hit_lines"]:
                    compact_zero_inc[inc_file] = {
                        "file": rec["file"],
                        "module": rec["module"],
                        "instrumented_count": len(rec["instrumented_lines"]),
                        "hit_lines": rec["hit_lines"],
                        "host_files": rec["host_files"],
                    }
        elif error_msg is None:
            error_msg = f"Zero .gcda files produced in {gcda_dir}"

        out_txt_path = case_work / "out.txt"
        out_text = (
            out_txt_path.read_text(encoding="utf-8", errors="replace")
            if out_txt_path.is_file()
            else ""
        )
    finally:
        if (
            cleanup_work
            and not parse_only
            and cleanup_root is not None
            and cleanup_root.exists()
        ):
            if cleanup_root.parent.resolve() != work_dir.resolve():
                raise ValueError(f"Refusing unsafe rmtree path: {cleanup_root}")
            shutil.rmtree(cleanup_root)

    telem = parse_mesa_telemetry(out_text)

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
    elif not pairs:
        status = "no_gcda"

    payload: dict[str, Any] = {
        "schema_version": 1,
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
        "steps": telem["steps"],
        "retries": telem["retries"],
        "gcda_count": len(pairs),
        "routines_executed": len(compact_routines),
        "lines_executed": lines_executed,
        "dek_inc_routines_executed": dek_inc_exec,
        "fypp_routines_executed": fypp_exec,
        "zero_routine_includes": compact_zero_inc,
        "routines": compact_routines,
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
        if k not in ("routines", "zero_routine_includes")
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to run MESA coverage cases and aggregate outputs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    ap.add_argument(
        "--timings-toml", type=pathlib.Path, default=DEFAULT_TIMINGS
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
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--parse-only", action="store_true")
    ap.add_argument("--cleanup-work", action="store_true")
    ap.add_argument("--rebuild-catalog", action="store_true")
    ap.add_argument("--out-tsv", type=pathlib.Path, default=None)
    ap.add_argument("--executed-only", action="store_true")
    ap.add_argument("--all-inventory", action="store_true")
    ns = ap.parse_args(argv)

    if ns.mesa_dir is None:
        ap.error("--mesa-dir or $MESA_DIR is required")
    if ns.overlay_dir is None:
        ap.error("--overlay-dir or $GCOV_OVERLAY is required")
    if ns.work_dir is None:
        ap.error("--work-dir or $GCOV_WORK is required")
    if ns.parsed_dir is None:
        ap.error("--parsed-dir or $GCOV_PARSED is required")

    if not (ns.overlay_dir / ".spyres_gcov_overlay").is_file():
        raise SystemExit(f"ERROR: {ns.overlay_dir} lacks .spyres_gcov_overlay")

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

    mapper = aggregate_gcov.InventoryMapper(REPO_ROOT)
    gcov_bin = aggregate_gcov.find_gcov_bin()
    catalog_path = ns.parsed_dir / "_overlay_gcno_catalog.json"
    if ns.rebuild_catalog or not catalog_path.is_file():
        print(f"Building overlay .gcno catalog at {catalog_path}...")
        cat_summary = aggregate_gcov.build_overlay_catalog(
            ns.overlay_dir, catalog_path, mapper, gcov_bin
        )
        print(
            f"Catalog ready: gcno={cat_summary['gcno_count']} "
            f"routines={cat_summary['routines_count']}"
        )

    summaries: list[dict[str, Any]] = []
    for spec in targets:
        case_id = f"{spec.suite}/{spec.case}"
        out_json = ns.parsed_dir / f"{spec.suite}__{spec.case}.json"
        if ns.skip_existing and not ns.overwrite and out_json.is_file():
            try:
                existing = json.loads(out_json.read_text(encoding="utf-8"))
                if existing.get("status") == "ok":
                    print(f"=== Skipping existing ok case {case_id} ===")
                    summaries.append(
                        {
                            k: v
                            for k, v in existing.items()
                            if k not in ("routines", "zero_routine_includes")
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
        try:
            res = run_single_case(
                spec,
                mesa_dir=ns.mesa_dir,
                overlay_dir=ns.overlay_dir,
                work_dir=ns.work_dir,
                parsed_dir=ns.parsed_dir,
                mapper=mapper,
                gcov_bin=gcov_bin,
                mode=ns.mode,
                threads=ns.threads,
                timeout_sec=eff_timeout,
                max_rss_gb=eff_rss_gb,
                overwrite=ns.overwrite or ns.skip_existing,
                parse_only=ns.parse_only,
                cleanup_work=ns.cleanup_work,
            )
        except Exception as exc:
            if ".gcda leaked" in str(exc):
                raise
            res = {
                "schema_version": 1,
                "case_id": case_id,
                "suite": spec.suite,
                "case": spec.case,
                "mode": ns.mode,
                "status": "failed",
                "error": str(exc),
            }
            ns.parsed_dir.mkdir(parents=True, exist_ok=True)
            out_json.write_text(
                json.dumps(res, indent=1, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(res, sort_keys=True))
        summaries.append(res)

    if ns.out_tsv is not None:
        agg = aggregate_gcov.aggregate_parsed_cases(
            ns.parsed_dir,
            catalog_path,
            ns.out_tsv,
            executed_only=ns.executed_only,
            all_inventory=ns.all_inventory,
            repo_root=REPO_ROOT,
        )
        print("=== Aggregated TSV summary ===")
        print(json.dumps(agg, indent=2, sort_keys=True))

    failed = [s for s in summaries if s["status"] != "ok"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
