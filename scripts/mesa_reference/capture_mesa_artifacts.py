#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture MESA 26.4.1 non-history reference artifacts (``#1024``).

Builds and runs requested MESA ``26.4.1`` test-suite cases cleanly in scratch
directories, snapshots per-stage ``LOGS`` and ``profiles`` into
``stage_logs/part_NN_<inlist>/``, and preserves every non-history artifact
(``.mod``, ``LOGS*/profile*.data``, ``profiles.index``, ``photos*/*``,
``map.data``, ``outputs/*``, and extras outputs) without deleting profiles or
photos. Optionally packs a deterministic ``.tar.zst`` archive reusing
``build_mesa_histories.py`` canonical zstd and text sanitization helpers.

Each case is staged as the gcov census stages it
(``benchmarks/fortran_mesa/coverage/run_gcov_cases.py``): the manifest's
``regenerated_inputs`` replace the shipped models, cases whose ``rn`` or
inlists reach ``../../..`` run inside a linked copy of the MESA tree, and the
run's per-stage step counts and termination codes are checked against
``mesa_terminations.toml`` and ``mesa_stage_steps.json``. A case whose counts
differ is recorded as ``ref_mismatch`` and the script exits non-zero: its
artifacts are not a reference (fail closed).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
from collections.abc import Sequence
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
import _release_config  # noqa: E402

SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

COVERAGE_DIR = REPO_ROOT / "benchmarks" / "fortran_mesa" / "coverage"
if str(COVERAGE_DIR) not in sys.path:
    sys.path.insert(0, str(COVERAGE_DIR))

import run_gcov_cases  # noqa: E402

from spyres.testing.compare import declared_artifacts  # noqa: E402
from spyres.testing.compare.history.types import (  # noqa: E402
    DEFAULT_IGNORED_HEADER_KEYS,
)
from spyres.testing.harness import (  # noqa: E402
    photo_restart,
    regenerated_inputs,
)

_SKIP_PRE_TOP: frozenset[str] = frozenset(
    {"docs", "make", "src", ".mesa_temp_cache", "LOGS", "photos"}
)
_SKIP_COLLECT_TOP: frozenset[str] = frozenset(
    {"docs", "make", "src", ".mesa_temp_cache"}
)
_BINARY_EXES: frozenset[str] = frozenset(
    {"star", "binary", "star_astero", "rn", "re", "ck", "clean", "mk"}
)
_PHOTO_BINARY_MAGIC: tuple[bytes, ...] = (b"FMPHOTO2", b"FMBINPH")

_STAGE_ARTIFACT_HELPER = """\
#!/usr/bin/env bash
if declare -F do_one > /dev/null 2>&1 \\
    && ! declare -F _mesa_orig_do_one > /dev/null 2>&1; then
    eval "$(declare -f do_one \\
        | sed '1s/^do_one[[:space:]]*()/_mesa_orig_do_one()/')"
fi
_ART_STAGE_SEQ=${_ART_STAGE_SEQ:-0}
function do_one {
    local inlist_arg="${1:-}"
    local stage_label="${inlist_arg:-inlist}"
    stage_label="${stage_label//[^A-Za-z0-9._-]/_}"
    _ART_STAGE_SEQ=$((_ART_STAGE_SEQ + 1))
    local part_dir
    part_dir=$(printf "stage_logs/part_%02d_%s" \\
        "$_ART_STAGE_SEQ" "$stage_label")
    _mesa_orig_do_one "$@"
    local src_logs="${3:-LOGS}"
    if [ -d "$src_logs" ]; then
        mkdir -p "$part_dir"
        for f in history.data map_history.data binary_history.data \\
                 profiles.index map.data; do
            if [ -f "$src_logs/$f" ]; then
                cp -p "$src_logs/$f" "$part_dir/$f"
            fi
        done
        for p in "$src_logs"/*prof*.data; do
            if [ -f "$p" ]; then
                cp -p "$p" "$part_dir/"
            fi
        done
        printf '%s\t%s\n' "$part_dir" "$src_logs" \\
            >> stage_logs/.stage_logs_dirs.tsv
    fi
}
"""

# Written by the helper above: one "<part_dir>\t<LOGS dir>" line per stage.
_STAGE_LOGS_DIRS_RECORD = "stage_logs/.stage_logs_dirs.tsv"


def stage_logs_needed(work_case: pathlib.Path) -> bool:
    """Return whether the captured ``stage_logs/`` snapshots are artifacts.

    The harness snapshots each stage only when at least two stages share a
    LOGS directory, since a stage that writes its own directory leaves its
    outputs in place
    (``spyres.testing.harness._stage_logs_runner.run_star_case_with_stage_logs``).
    The capture follows the same rule, judged from the LOGS directory the
    helper recorded for each executed stage.

    Args:
        work_case: The case directory the capture ran in.

    Returns:
        True when more than one stage ran and two of them wrote the same
        LOGS directory.
    """
    record = work_case / _STAGE_LOGS_DIRS_RECORD
    if not record.is_file():
        return False
    dirs = [
        line.split("\t", 1)[1].strip().strip("/").removeprefix("./")
        for line in record.read_text(encoding="utf-8").splitlines()
        if "\t" in line
    ]
    return len(dirs) > 1 and len(set(dirs)) < len(dirs)


def resolve_upstream_restart_photo(
    suite: str,
    case: str,
    *,
    mesa_dir: pathlib.Path,
    work_case: pathlib.Path,
) -> str | None:
    """Resolve the photo upstream ``each_test_run`` restarts from.

    Prefers an explicit ``restart_photo: <name>`` entry logged to
    ``testhub.yml`` when present, otherwise follows
    ``<mesa_dir>/<suite>/test_suite/do1_test_source`` and evaluates
    ``antepenultimate_photo`` on the freshly written ``work_case/photos``
    timestamps when the directive requests ``auto``.
    """
    testhub_path = work_case / "testhub.yml"
    if testhub_path.is_file():
        for raw_line in testhub_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            key, sep, val = raw_line.partition(":")
            if sep and key.strip() == "restart_photo":
                name = val.strip()
                return name or None

    do1_path = mesa_dir / suite / "test_suite" / "do1_test_source"
    if not do1_path.is_file():
        return None
    directives = photo_restart.parse_do1_test_source(
        do1_path.read_text(encoding="utf-8", errors="replace")
    )
    directive = directives.get(case)
    if directive is None or not directive.restarts:
        return None
    if directive.photo == "auto":
        return photo_restart.antepenultimate_photo(
            work_case / "photos", binary=(suite == "binary")
        )
    return directive.photo


def _load_bmh(repo_root: pathlib.Path) -> Any:
    path = repo_root / "scripts" / "data" / "build_mesa_histories.py"
    spec = importlib.util.spec_from_file_location("_spyres_bmh_cap", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_spyres_bmh_cap"] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Files of a mesa-histories-v4 case directory that record how the reference
# was run, not what the run wrote. pulse_tap/ and tracks/ hold the outputs of
# instrumentation that the capture build does not carry (the astero search
# tracks come from benchmarks/fortran_mesa/astero_track_tap).
_V4_METADATA_NAMES: frozenset[str] = frozenset(
    {"case_result.json", "command.txt", "mk.log", "out.txt", "testhub.yml"}
)
_V4_METADATA_TOP: frozenset[str] = frozenset({"inlists", "pulse_tap", "tracks"})
_V4_METADATA_RELPATHS: frozenset[str] = frozenset({"stage_logs/stages.tsv"})


def check_against_v4(
    work_case: pathlib.Path,
    v4_case: pathlib.Path,
    sanitize: Any,
) -> tuple[int, list[str]]:
    """Compare a run's outputs with the stored mesa-histories-v4 case.

    Every file of ``v4_case`` that the run is expected to write (all but the
    v4 run metadata) must exist in ``work_case`` with the same bytes after
    ``sanitize`` (the host-path scrub the v4 archive applied to text).
    A file in MESA's history or profile layout may differ only in the
    values of the provenance header fields, as in the harness comparison.

    Returns:
        The number of files compared and a list of ``"<status> <relpath>"``
        entries for each file that is missing or differs.
    """
    compared = 0
    problems: list[str] = []
    for ref_path in sorted(v4_case.rglob("*")):
        if not ref_path.is_file():
            continue
        rel_p = ref_path.relative_to(v4_case)
        rel = rel_p.as_posix()
        if (
            rel_p.parts[0] in _V4_METADATA_TOP
            or rel in _V4_METADATA_NAMES
            or rel in _V4_METADATA_RELPATHS
        ):
            continue
        compared += 1
        run_path = work_case / rel_p
        if not run_path.is_file():
            problems.append(f"missing {rel}")
            continue
        ref = ref_path.read_bytes()
        run = run_path.read_bytes()
        if not _is_binary_artifact(rel, run):
            run = sanitize(run)
        if run == ref:
            continue
        if (
            declared_artifacts.provenance_skips(
                ref, run, DEFAULT_IGNORED_HEADER_KEYS
            )
            is not None
        ):
            continue
        problems.append(f"differs {rel}")
    return compared, problems


def _snapshot_tree(
    root: pathlib.Path, skip_top: frozenset[str]
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if not root.is_dir():
        return hashes
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_p = path.relative_to(root)
        if rel_p.parts[0] in skip_top:
            continue
        hashes[rel_p.as_posix()] = _sha256_bytes(path.read_bytes())
    return hashes


def _inject_stage_helper(rn_text: str, helper_path: pathlib.Path) -> str:
    out_lines: list[str] = []
    hooked = False
    for line in rn_text.splitlines(keepends=True):
        out_lines.append(line)
        if "test_suite_helpers" in line and line.lstrip().startswith(
            ("source ", ". ")
        ):
            out_lines.append(f'source "{helper_path}"\n')
            hooked = True
    if not hooked:
        raise RuntimeError("rn does not source test_suite_helpers")
    return "".join(out_lines)


def _run_subprocess(
    cmd: list[str],
    cwd: pathlib.Path,
    env: dict[str, str],
    log_path: pathlib.Path,
    timeout_sec: int,
    max_rss_gb: float | None = None,
) -> tuple[int, str | None, float]:
    """Run ``cmd`` in its own process group under a wall and RSS limit.

    The resident set of the whole process tree is polled, as the gcov
    census does (``run_gcov_cases.tree_rss_kb``), rather than capping the
    address space: OpenMP thread stacks reserve far more virtual memory
    than MESA touches.

    Returns:
        Exit code (``-9`` when killed), the limit that killed the run
        (``"timeout"`` or ``"rss_exceeded"``, else ``None``) and the peak
        resident set of the tree in MiB.
    """
    max_kb = int(max_rss_gb * 1024 * 1024) if max_rss_gb else 0
    peak_kb = 0
    killed: str | None = None
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        while proc.poll() is None:
            rss_kb = run_gcov_cases.tree_rss_kb(proc.pid)
            peak_kb = max(peak_kb, rss_kb)
            if max_kb > 0 and rss_kb > max_kb:
                killed = "rss_exceeded"
            elif time.monotonic() - t0 > timeout_sec:
                killed = "timeout"
            if killed is not None:
                os.killpg(proc.pid, signal.SIGKILL)
                break
            time.sleep(0.25)
        rc = proc.wait()
    return rc, killed, round(peak_kb / 1024.0, 1)


def _mesa_env(
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    caches_dir: pathlib.Path,
    threads: int,
) -> dict[str, str]:
    """Return the environment of a pristine MESA ``26.4.1`` case run.

    Matches the gcov census (``run_gcov_cases.build_mesa_env``) except that
    nothing is instrumented: the pristine tree, ``MESASDK_MATH_SLOT=crmath``,
    ``MESA_SKIP_OPTIONAL=t`` and a private ``MESA_CACHES_DIR``.
    """
    env = os.environ.copy()
    env["MESA_DIR"] = str(mesa_dir)
    env["MESASDK_ROOT"] = str(mesasdk_root)
    env["MESASDK_MATH_SLOT"] = "crmath"
    env["MESA_CACHES_DIR"] = str(caches_dir)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MESA_SKIP_OPTIONAL"] = "t"
    env.pop("DISPLAY", None)
    sdk_bin = str(mesasdk_root / "bin")
    env["PATH"] = f"{sdk_bin}{os.pathsep}{env.get('PATH', '')}"
    return env


@dataclasses.dataclass(frozen=True)
class CaseReference:
    """What a case's MESA ``26.4.1`` reference run must reproduce.

    Attributes:
        terminations: The case's ``mesa_terminations.toml`` entry (stage
            steps, stage codes, evidence), or ``None`` when it has none.
        stage_steps: The case's ``mesa_stage_steps.json`` step counts, or
            ``None`` when it has none.
        regenerated: The manifest's ``regenerated_inputs`` of the case.
    """

    terminations: dict[str, Any] | None
    stage_steps: list[int] | None
    regenerated: tuple[regenerated_inputs.RegeneratedInput, ...] = ()


def should_skip_capture_rel(
    rel_p: pathlib.PurePath,
    *,
    keep_stage_logs: bool,
) -> bool:
    """Return True if ``rel_p`` is internal staging or excluded output."""
    if not rel_p.parts:
        return True
    rel = rel_p.as_posix()
    if rel_p.parts[0] in _SKIP_COLLECT_TOP:
        return True
    if len(rel_p.parts) == 1 and rel in _BINARY_EXES:
        return True
    if rel in (
        ".rn_stage_capture",
        ".stage_artifacts_helper.sh",
        _STAGE_LOGS_DIRS_RECORD,
    ):
        return True
    if rel_p.parts[0] == "stage_logs" and not keep_stage_logs:
        return True
    return False


def capture_one_case(
    *,
    suite: str,
    case: str,
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    out_root: pathlib.Path,
    work_root: pathlib.Path,
    caches_dir: pathlib.Path,
    threads: int,
    timeout_sec: int,
    max_rss_gb: float,
    skip_existing: bool,
    cleanup_work: bool,
    reference: CaseReference,
    v4_runs_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Build, execute, check and collect non-history artifacts of one case.

    The record's ``status`` is ``ok`` only when ``./rn`` exits 0 and the
    per-stage steps and codes match ``reference``; otherwise it is
    ``compile_failed``, ``timeout``, ``rss_exceeded``, ``exit_<rc>`` or
    ``ref_mismatch`` (with ``ref_reason``). With ``v4_runs_dir`` (the
    ``runs/`` root of mesa-histories-v4), every output the stored v4 case
    holds must also match it byte for byte (:func:`check_against_v4`), or
    the record is ``ref_mismatch``: a run that does not reproduce v4 is not
    a reference. Artifacts are collected in every case so a failure can be
    inspected, but only ``ok`` records are a reference.
    """
    case_out = out_root / "runs" / suite / case
    manifest_file = case_out / "artifacts_manifest.json"
    if skip_existing and manifest_file.is_file():
        existing = json.loads(manifest_file.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            return dict(existing)

    src_case = mesa_dir / suite / "test_suite" / case
    if not src_case.is_dir():
        raise FileNotFoundError(f"missing MESA case dir: {src_case}")
    # Replace shipped models as the manifest declares (#866), then stage
    # the case as the gcov census does: a case that reaches ../../.. runs
    # inside a linked copy of the MESA tree.
    src_case = regenerated_inputs.stage_case_dir(
        suite, src_case, reference.regenerated, REPO_ROOT
    )
    work_case, cleanup_root = run_gcov_cases.stage_case_work(
        src_case,
        suite,
        case,
        f"{suite}__{case}",
        mesa_dir,
        work_root,
        allow_overwrite=True,
    )
    # stage_case_work makes an empty gcda/ for the coverage runs; this run
    # is not instrumented.
    (work_case / "gcda").rmdir()

    pre_hashes = _snapshot_tree(work_case, _SKIP_PRE_TOP)
    caches_dir.mkdir(parents=True, exist_ok=True)
    env = _mesa_env(mesa_dir, mesasdk_root, caches_dir, threads)

    t0 = time.monotonic()
    mk_cmd = (
        ["make", f"MESA_DIR={mesa_dir}", "WITH_PGSTAR=no"]
        if (work_case / "Makefile").is_file()
        or (work_case / "makefile").is_file()
        else ["make", "-C", "make", f"MESA_DIR={mesa_dir}"]
    )
    mk_rc, mk_killed, _ = _run_subprocess(
        mk_cmd, work_case, env, work_case / "mk.log", timeout_sec=600
    )
    if mk_rc != 0:
        return {
            "suite": suite,
            "case": case,
            "status": "compile_timeout" if mk_killed else "compile_failed",
            "wall_sec": round(time.monotonic() - t0, 3),
            "files": {},
        }

    helper_path = work_case / ".stage_artifacts_helper.sh"
    helper_path.write_text(_STAGE_ARTIFACT_HELPER, encoding="utf-8")
    rn_wrap = work_case / ".rn_stage_capture"
    rn_wrap.write_text(
        _inject_stage_helper(
            (work_case / "rn").read_text(encoding="utf-8", errors="replace"),
            helper_path,
        ),
        encoding="utf-8",
    )
    rn_wrap.chmod(0o755)
    rn_rc, rn_killed, peak_rss_mb = _run_subprocess(
        ["bash", str(rn_wrap)],
        work_case,
        env,
        work_case / "out.txt",
        timeout_sec=timeout_sec,
        max_rss_gb=max_rss_gb,
    )
    wall_sec = round(time.monotonic() - t0, 3)

    out_text = (work_case / "out.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    telem = run_gcov_cases.parse_mesa_telemetry(out_text, suite=suite)
    ref_matched, ref_reason = run_gcov_cases.check_reference_match(
        suite,
        case,
        out_text,
        telem,
        reference.terminations,
        reference.stage_steps,
    )
    if reference.stage_steps is None:
        ref_matched = False
        ref_reason = f"no mesa_stage_steps.json entry for {suite}/{case}"

    v4_checked: int | None = None
    v4_problems: list[str] = []
    if v4_runs_dir is not None:
        v4_case = v4_runs_dir / suite / case
        if v4_case.is_dir():
            v4_checked, v4_problems = check_against_v4(
                work_case, v4_case, _load_bmh(REPO_ROOT).sanitize_text_bytes
            )
        else:
            v4_checked, v4_problems = (
                0,
                [f"no v4 case directory {suite}/{case}"],
            )
        if v4_problems and ref_matched:
            ref_matched = False
            ref_reason = (
                f"outputs differ from mesa-histories-v4: {v4_problems[:5]}"
            )

    case_out.mkdir(parents=True, exist_ok=True)
    for meta_name in ("mk.log", "out.txt"):
        meta_p = work_case / meta_name
        if meta_p.is_file():
            shutil.copy2(meta_p, case_out / meta_name)

    keep_stage_logs = stage_logs_needed(work_case)

    collected: dict[str, dict[str, Any]] = {}
    kind_counts: collections.Counter[str] = collections.Counter()
    for path in sorted(work_case.rglob("*")):
        if not path.is_file():
            continue
        rel_p = path.relative_to(work_case)
        if should_skip_capture_rel(rel_p, keep_stage_logs=keep_stage_logs):
            continue
        rel = rel_p.as_posix()
        kind = declared_artifacts.classify_artifact_kind(rel)
        if kind is None:
            continue
        raw = path.read_bytes()
        sha = _sha256_bytes(raw)
        if pre_hashes.get(rel) == sha:
            continue
        dst = case_out / rel_p
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        collected[rel] = {"kind": kind, "bytes": len(raw), "sha256": sha}
        kind_counts[kind] += 1

    upstream_restart_photo = resolve_upstream_restart_photo(
        suite, case, mesa_dir=mesa_dir, work_case=work_case
    )

    if rn_killed is not None:
        status = rn_killed
    elif rn_rc != 0:
        status = f"exit_{rn_rc}"
    elif not ref_matched:
        status = "ref_mismatch"
    else:
        status = "ok"
    record: dict[str, Any] = {
        "suite": suite,
        "case": case,
        "status": status,
        "rn_exit_code": rn_rc,
        "ref_matched": ref_matched,
        "ref_reason": ref_reason,
        "v4_files_checked": v4_checked,
        "v4_mismatches": v4_problems,
        "stage_steps": telem.get("stage_steps"),
        "stage_codes": telem.get("stage_codes"),
        "regenerated_inputs": [r.file for r in reference.regenerated],
        "upstream_restart_photo": upstream_restart_photo,
        "threads": threads,
        "wall_sec": wall_sec,
        "peak_rss_mb": peak_rss_mb,
        "counts_by_kind": dict(sorted(kind_counts.items())),
        "files": collected,
    }
    manifest_file.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if cleanup_work and cleanup_root.exists():
        shutil.rmtree(cleanup_root)
    return record


def _is_binary_artifact(rel: str, raw: bytes) -> bool:
    top = pathlib.PurePosixPath(rel).parts[0]
    if top in ("photos", "photos1", "photos2") or rel.endswith(".photo"):
        return True
    if raw.startswith(_PHOTO_BINARY_MAGIC) or b"\x00" in raw[:4096]:
        return True
    return False


def assemble_archive(
    out_root: pathlib.Path,
    archive_path: pathlib.Path,
    repo_root: pathlib.Path,
) -> tuple[str, int]:
    """Pack captured ``out_root`` into a canonical ``.tar.zst`` archive."""
    bmh = _load_bmh(repo_root)
    runs_dir = out_root / "runs"
    rows: list[str] = []
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with bmh._open_zstd_writer(archive_path, level=10) as zout:
        with tarfile.open(fileobj=zout, mode="w|") as tf:
            for path in sorted(out_root.rglob("*")):
                if not path.is_file() or path == archive_path:
                    continue
                rel = path.relative_to(out_root).as_posix()
                if rel == "SHA256SUMS.tsv":
                    continue
                raw = path.read_bytes()
                is_bin = _is_binary_artifact(rel, raw) or not runs_dir.exists()
                payload = raw if is_bin else bmh.sanitize_text_bytes(raw)
                sha, sz = bmh._add_member(tf, rel, payload, is_binary=is_bin)
                rows.append(f"{sha}\t{sz}\t{rel}")
            sums_bytes = (
                "# sha256\tsize_bytes\trelpath\n" + "\n".join(rows) + "\n"
            ).encode("utf-8")
            bmh._add_member(tf, "SHA256SUMS.tsv", sums_bytes, is_binary=False)
    return bmh._sha256_file(archive_path), archive_path.stat().st_size


def _load_manifest_cases(repo_root: pathlib.Path) -> list[tuple[str, str]]:
    manifest = tomllib.loads(
        (repo_root / "benchmarks/history_harness/case_manifest.toml").read_text(
            encoding="utf-8"
        )
    )
    return [(str(c["suite"]), str(c["case"])) for c in manifest["cases"]]


def load_case_references(
    repo_root: pathlib.Path,
) -> dict[tuple[str, str], CaseReference]:
    """Return the reference every manifest case's run is checked against.

    Reads the case manifest (``regenerated_inputs``), the termination ledger
    with its exceptions, and ``mesa_stage_steps.json``, through the gcov
    census's own loaders so both runs judge a case the same way.
    """
    hh = repo_root / "benchmarks" / "history_harness"
    manifest = tomllib.loads(
        (hh / "case_manifest.toml").read_text(encoding="utf-8")
    )
    terms = run_gcov_cases.load_terminations_reference(
        hh / "mesa_terminations.toml",
        hh / "mesa_termination_exceptions.toml",
    )
    steps = run_gcov_cases.load_stage_steps_reference(
        hh / "mesa_stage_steps.json"
    )
    out: dict[tuple[str, str], CaseReference] = {}
    for c in manifest["cases"]:
        key = (str(c["suite"]), str(c["case"]))
        out[key] = CaseReference(
            terminations=terms.get(key),
            stage_steps=steps.get(key),
            regenerated=regenerated_inputs.parse_regenerated_inputs(
                c.get("regenerated_inputs"), f"{key[0]}/{key[1]}"
            ),
        )
    return out


def _select_cases(
    all_cases: Sequence[tuple[str, str]],
    requested: Sequence[str] | None,
) -> list[tuple[str, str]]:
    if not requested:
        return list(all_cases)
    want = set(requested)
    out = [(s, c) for s, c in all_cases if c in want or f"{s}/{c}" in want]
    if not out:
        raise ValueError(f"no manifest cases matched {list(requested)!r}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for MESA artifact reference capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    _release_config.add_release_args(parser)
    parser.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--mesasdk-root",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("MESASDK_ROOT", "")),
    )
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--work-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--caches-dir",
        type=pathlib.Path,
        default=pathlib.Path(tempfile.gettempdir()) / "mesa-artifacts-caches",
    )
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timeout-sec", type=int, default=3600)
    parser.add_argument("--max-rss-gb", type=float, default=12.0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--cleanup-work", action="store_true")
    parser.add_argument("--assemble-archive", type=pathlib.Path, default=None)
    parser.add_argument(
        "--v4-runs-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "runs/ root of the mesa-histories-v4 bundle: every output the "
            "stored case holds must match it byte for byte, or the case is "
            "ref_mismatch"
        ),
    )
    ns = parser.parse_args(list(argv) if argv is not None else None)
    cfg = _release_config.config_from_args(ns)

    selected = _select_cases(_load_manifest_cases(REPO_ROOT), ns.cases)
    refs = load_case_references(REPO_ROOT)
    records = [
        capture_one_case(
            suite=s,
            case=c,
            mesa_dir=ns.mesa_dir.resolve(),
            mesasdk_root=ns.mesasdk_root.resolve(),
            out_root=ns.out_dir.resolve(),
            work_root=ns.work_dir.resolve(),
            caches_dir=ns.caches_dir.resolve(),
            threads=ns.threads,
            timeout_sec=ns.timeout_sec,
            max_rss_gb=ns.max_rss_gb,
            skip_existing=ns.skip_existing,
            cleanup_work=ns.cleanup_work,
            reference=refs[(s, c)],
            v4_runs_dir=(
                ns.v4_runs_dir.resolve() if ns.v4_runs_dir is not None else None
            ),
        )
        for s, c in selected
    ]
    prov = {
        "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "mesa_release": cfg.mesa_release,
        "sdk_version": cfg.upstream.sdk_version,
        "bundle_tag": cfg.release.tag,
        "cases": len(records),
        "ok": sum(1 for r in records if r["status"] == "ok"),
        "records": records,
    }
    ns.out_dir.resolve().mkdir(parents=True, exist_ok=True)
    (ns.out_dir.resolve() / "PROVENANCE.json").write_text(
        json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if ns.assemble_archive is not None:
        sha, sz = assemble_archive(
            ns.out_dir.resolve(), ns.assemble_archive.resolve(), REPO_ROOT
        )
        print(f"Archive: {ns.assemble_archive} ({sz} B, sha256={sha})")
    return 0 if all(r["status"] == "ok" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
