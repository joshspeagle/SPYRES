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
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import resource
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
from collections.abc import Sequence
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from spyres.testing.compare import declared_artifacts  # noqa: E402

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
    fi
}
"""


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


def _rss_limit_preexec(max_rss_gb: float | None) -> Any:
    if max_rss_gb is None or max_rss_gb <= 0.0:
        return None
    limit_bytes = int(max_rss_gb * (1024**3))

    def _set_limit() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))

    return _set_limit


def _run_subprocess(
    cmd: list[str],
    cwd: pathlib.Path,
    env: dict[str, str],
    log_path: pathlib.Path,
    timeout_sec: int,
    max_rss_gb: float | None = None,
) -> tuple[int, bool]:
    with log_path.open("w", encoding="utf-8") as log_fh:
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                timeout=timeout_sec,
                preexec_fn=_rss_limit_preexec(max_rss_gb),
                check=False,
            )
            return proc.returncode, False
        except subprocess.TimeoutExpired:
            return 124, True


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
) -> dict[str, Any]:
    """Build, execute, and collect non-history artifacts of one MESA case."""
    case_out = out_root / "runs" / suite / case
    manifest_file = case_out / "artifacts_manifest.json"
    if skip_existing and manifest_file.is_file():
        existing = json.loads(manifest_file.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            return dict(existing)

    src_case = mesa_dir / suite / "test_suite" / case
    if not src_case.is_dir():
        raise FileNotFoundError(f"missing MESA case dir: {src_case}")

    work_case = work_root / suite / case
    if work_case.exists():
        shutil.rmtree(work_case)
    work_case.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_case, work_case, symlinks=True)

    pre_hashes = _snapshot_tree(work_case, _SKIP_PRE_TOP)
    caches_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MESA_DIR"] = str(mesa_dir)
    env["MESASDK_ROOT"] = str(mesasdk_root)
    env["MESA_CACHES_DIR"] = str(caches_dir)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MESA_SKIP_OPTIONAL"] = "t"
    sdk_bin = str(mesasdk_root / "bin")
    env["PATH"] = f"{sdk_bin}{os.pathsep}{env.get('PATH', '')}"

    t0 = time.monotonic()
    mk_cmd = (
        ["make", f"MESA_DIR={mesa_dir}", "WITH_PGSTAR=no"]
        if (work_case / "Makefile").is_file()
        or (work_case / "makefile").is_file()
        else ["make", "-C", "make", f"MESA_DIR={mesa_dir}"]
    )
    mk_rc, mk_to = _run_subprocess(
        mk_cmd, work_case, env, work_case / "mk.log", timeout_sec=600
    )
    if mk_rc != 0:
        return {
            "suite": suite,
            "case": case,
            "status": "compile_timeout" if mk_to else "compile_failed",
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
    rn_rc, rn_to = _run_subprocess(
        ["bash", str(rn_wrap)],
        work_case,
        env,
        work_case / "out.txt",
        timeout_sec=timeout_sec,
        max_rss_gb=max_rss_gb,
    )
    wall_sec = round(time.monotonic() - t0, 3)

    case_out.mkdir(parents=True, exist_ok=True)
    for meta_name in ("mk.log", "out.txt"):
        meta_p = work_case / meta_name
        if meta_p.is_file():
            shutil.copy2(meta_p, case_out / meta_name)

    stage_logs_dir = work_case / "stage_logs"
    executed_stages = (
        sum(1 for p in stage_logs_dir.iterdir() if p.is_dir())
        if stage_logs_dir.is_dir()
        else 0
    )

    collected: dict[str, dict[str, Any]] = {}
    kind_counts: collections.Counter[str] = collections.Counter()
    for path in sorted(work_case.rglob("*")):
        if not path.is_file():
            continue
        rel_p = path.relative_to(work_case)
        rel = rel_p.as_posix()
        if rel_p.parts[0] in _SKIP_COLLECT_TOP:
            continue
        if len(rel_p.parts) == 1 and rel in _BINARY_EXES:
            continue
        if rel in (".rn_stage_capture", ".stage_artifacts_helper.sh"):
            continue
        if executed_stages <= 1 and rel_p.parts[0] == "stage_logs":
            continue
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

    status = "timeout" if rn_to else ("ok" if rn_rc == 0 else f"exit_{rn_rc}")
    record: dict[str, Any] = {
        "suite": suite,
        "case": case,
        "status": status,
        "rn_exit_code": rn_rc,
        "threads": threads,
        "wall_sec": wall_sec,
        "counts_by_kind": dict(sorted(kind_counts.items())),
        "files": collected,
    }
    manifest_file.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if cleanup_work and work_case.exists():
        shutil.rmtree(work_case)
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
    """CLI entrypoint for MESA ``26.4.1`` artifact reference capture."""
    parser = argparse.ArgumentParser(description=__doc__)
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
    ns = parser.parse_args(list(argv) if argv is not None else None)

    selected = _select_cases(_load_manifest_cases(REPO_ROOT), ns.cases)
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
        )
        for s, c in selected
    ]
    prov = {
        "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "mesa_release": "26.4.1",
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
