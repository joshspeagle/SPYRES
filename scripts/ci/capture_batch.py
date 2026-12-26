#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate, verify, and summarize jobs for the ``capture-batch`` workflow.

All free-text workflow inputs enter through environment variables or CLI flags,
never through shell interpolation.

Subcommands:

``plan``
    Reads ``CAPTURE_REF``, ``RECIPE``, ``TARGETS``, ``DEFAULT_WINDOW``,
    ``TIMEOUT_SEC``, ``MAX_RSS_GB``, and ``KEEP_RAW_DUMP`` from the
    environment, validates them against the recipe TOML (enforcing ``1..16``
    targets per dispatch), and emits GitHub Actions outputs.

``verify-snapshot``
    Verifies ``manifest.toml`` file hashes, ``missing_models``,
    ``incomplete_models``, and ``missing_artifacts``. When
    ``--keep-raw-dump false`` is given, removes ``stepdump.raw.txt`` *after*
    verification and re-checks every hash listed in ``manifest.toml``. Writes
    a per-job Markdown summary and optional JSON result record.

``summarize``
    Aggregates per-job JSON result records into a Markdown workflow summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import sys
import tomllib
from collections.abc import Mapping

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from case_run_inputs import (
    HEADROOM_MIN,
    MAX_JOB_MIN,
    MAX_RSS_LIMIT_GB,
    MAX_TIMEOUT_SEC,
    InputError,
)

MAX_TARGETS = 16
DEFAULT_TIMEOUT_SEC = 1800
DEFAULT_MAX_RSS_GB = 6.0
MANIFEST_NAME = "manifest.toml"
RAW_DUMP_NAME = "stepdump.raw.txt"
STEPDUMP_NAME = "stepdump.txt"

_REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]*")
_REL_TOML_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]*\.toml")
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _sha256_file(path: pathlib.Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _parse_bool_env(
    env: Mapping[str, str], name: str, *, default: bool
) -> bool:
    raw = env.get(name, "").strip().lower()
    if not raw:
        return default
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise InputError(f"bad boolean for {name}: {raw!r}")


def _validate_ref(raw: str) -> str:
    ref = raw.strip()
    if not ref or ".." in ref or not _REF_RE.fullmatch(ref):
        raise InputError(f"invalid capture_ref: {raw!r}")
    return ref


def _validate_recipe_relpath(raw: str) -> str:
    rel = raw.strip()
    if (
        not rel
        or rel.startswith("/")
        or ".." in pathlib.PurePosixPath(rel).parts
        or not _REL_TOML_RE.fullmatch(rel)
    ):
        raise InputError(f"invalid recipe path: {raw!r}")
    return rel


def _load_recipe_index(
    recipe_path: pathlib.Path,
) -> dict[str, tuple[dict[str, object], dict[str, dict[str, object]]]]:
    if not recipe_path.is_file():
        raise InputError(f"recipe file not found: {recipe_path}")
    doc = tomllib.loads(recipe_path.read_text(encoding="utf-8"))
    raw_targets = doc.get("targets")
    if not isinstance(raw_targets, list):
        raise InputError(f"{recipe_path}: missing [[targets]] array")
    index: dict[
        str, tuple[dict[str, object], dict[str, dict[str, object]]]
    ] = {}
    for entry in raw_targets:
        if not isinstance(entry, Mapping):
            raise InputError(f"{recipe_path}: target entry must be a table")
        name = str(entry.get("name", "")).strip()
        if not name or not _TOKEN_RE.fullmatch(name):
            raise InputError(f"{recipe_path}: invalid target name {name!r}")
        if name in index:
            raise InputError(f"{recipe_path}: duplicate target {name!r}")
        suite = str(entry.get("suite", "")).strip()
        case = str(entry.get("case", "")).strip()
        part = entry.get("part", 1)
        if not suite or not case or not isinstance(part, int) or part < 1:
            raise InputError(
                f"{recipe_path}: invalid suite/case/part for target {name!r}"
            )
        windows: dict[str, dict[str, object]] = {}
        for win in entry.get("windows", []):
            if not isinstance(win, Mapping):
                raise InputError(
                    f"{recipe_path}: window for {name!r} must be a table"
                )
            label = str(win.get("label", "")).strip()
            if not label or not _TOKEN_RE.fullmatch(label):
                raise InputError(
                    f"{recipe_path}: invalid window label {label!r} on {name!r}"
                )
            if label in windows:
                raise InputError(
                    f"{recipe_path}: duplicate window {label!r} on {name!r}"
                )
            windows[label] = dict(win)
        index[name] = (
            {"name": name, "suite": suite, "case": case, "part": part},
            windows,
        )
    return index


def parse_target_specs(
    raw_targets: str,
    default_window: str,
) -> list[tuple[str, str]]:
    """Parse space-separated ``target`` or ``target:window`` specs.

    Args:
        raw_targets: Whitespace-separated list of target specifications.
        default_window: Window label used when ``:window`` is omitted.

    Returns:
        List of ``(target, window)`` pairs in dispatch order.

    Raises:
        InputError: If empty, exceeds ``MAX_TARGETS``, malformed, or duplicated.
    """
    def_win = default_window.strip()
    if not def_win or not _TOKEN_RE.fullmatch(def_win):
        raise InputError(f"invalid default_window: {default_window!r}")

    tokens = raw_targets.split()
    if not tokens:
        raise InputError("targets must contain at least 1 entry")
    if len(tokens) > MAX_TARGETS:
        raise InputError(
            f"targets has {len(tokens)} entries; at most {MAX_TARGETS} allowed"
        )

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for tok in tokens:
        if tok.count(":") > 1:
            raise InputError(f"invalid target spec {tok!r} (too many ':')")
        target, sep, window = tok.partition(":")
        win = window if sep else def_win
        if not _TOKEN_RE.fullmatch(target) or not _TOKEN_RE.fullmatch(win):
            raise InputError(f"invalid target spec {tok!r}")
        key = (target, win)
        if key in seen:
            raise InputError(f"duplicate target spec: {target}:{win}")
        seen.add(key)
        pairs.append(key)
    return pairs


def plan(
    env: Mapping[str, str],
    recipe_path: pathlib.Path,
) -> dict[str, str]:
    """Validate workflow inputs against ``recipe_path`` and return outputs."""
    capture_ref = _validate_ref(env.get("CAPTURE_REF", "lab/v030"))
    recipe_rel = _validate_recipe_relpath(
        env.get("RECIPE", "benchmarks/v030/capture_targets.toml")
    )
    default_window = env.get("DEFAULT_WINDOW", "start").strip() or "start"
    pairs = parse_target_specs(env.get("TARGETS", ""), default_window)
    keep_raw_dump = _parse_bool_env(env, "KEEP_RAW_DUMP", default=False)

    raw_timeout = env.get("TIMEOUT_SEC", "").strip()
    raw_rss = env.get("MAX_RSS_GB", "").strip()
    try:
        timeout_sec = int(raw_timeout) if raw_timeout else DEFAULT_TIMEOUT_SEC
        max_rss_gb = float(raw_rss) if raw_rss else DEFAULT_MAX_RSS_GB
    except ValueError as exc:
        raise InputError(f"bad numeric input: {exc}") from exc
    if not (1 <= timeout_sec <= MAX_TIMEOUT_SEC):
        raise InputError(f"timeout_sec must be in 1..{MAX_TIMEOUT_SEC}")
    if not (
        math.isfinite(max_rss_gb) and 0.5 <= max_rss_gb <= MAX_RSS_LIMIT_GB
    ):
        raise InputError(f"max_rss_gb must be in 0.5..{MAX_RSS_LIMIT_GB}")

    job_minutes = min(MAX_JOB_MIN, math.ceil(timeout_sec / 60) + HEADROOM_MIN)
    index = _load_recipe_index(recipe_path)
    include: list[dict[str, object]] = []
    for target, window in pairs:
        if target not in index:
            raise InputError(f"target {target!r} not found in {recipe_path}")
        meta, windows = index[target]
        if window not in windows:
            raise InputError(
                f"window {window!r} not found for target {target!r} "
                f"(available: {', '.join(sorted(windows))})"
            )
        suite = str(meta["suite"])
        case = str(meta["case"])
        part = int(str(meta["part"]))
        snapshot_rel = f"{suite}/{case}/p{part}_{window}"
        include.append(
            {
                "target": target,
                "window": window,
                "suite": suite,
                "case": case,
                "part": part,
                "snapshot_rel": snapshot_rel,
                "artifact_name": f"capture-{target}-{window}",
                "job_minutes": job_minutes,
            }
        )

    return {
        "matrix": json.dumps({"include": include}, separators=(",", ":")),
        "capture_ref": capture_ref,
        "recipe": recipe_rel,
        "timeout_sec": str(timeout_sec),
        "job_minutes": str(job_minutes),
        "max_rss_gb": str(max_rss_gb),
        "keep_raw_dump": "true" if keep_raw_dump else "false",
        "target_count": str(len(include)),
    }


def _check_manifest_hashes(
    snapshot_dir: pathlib.Path,
) -> tuple[dict[str, object], list[str]]:
    manifest_path = snapshot_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return {}, [f"{MANIFEST_NAME}: missing"]
    doc = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for entry in doc.get("files", []):
        rel = str(entry["path"])
        fpath = snapshot_dir / rel
        if not fpath.is_file():
            problems.append(f"{rel}: missing")
            continue
        digest, size = _sha256_file(fpath)
        if digest != entry["sha256"] or size != entry["bytes"]:
            problems.append(
                f"{rel}: sha256 {digest} ({size} bytes) differs from "
                f"recorded {entry['sha256']} ({entry['bytes']} bytes)"
            )
    return doc, problems


def verify_snapshot(
    *,
    snapshot_dir: pathlib.Path,
    keep_raw_dump: bool,
    wall_s: float,
    target: str,
    window: str,
    expected_engine_commit: str | None = None,
    expected_capture_commit: str | None = None,
    step_summary_path: pathlib.Path | None = None,
    result_json_path: pathlib.Path | None = None,
) -> tuple[int, dict[str, object]]:
    """Verify a captured snapshot, optionally pruning ``stepdump.raw.txt``.

    Returns:
        Tuple ``(exit_code, result_record)`` where ``exit_code`` is ``0`` iff
        manifest hashes match, ``engine.commit`` is non-empty (and matches any
        expected commits), and no models/artifacts are missing or incomplete.
    """
    doc, hash_problems = _check_manifest_hashes(snapshot_dir)
    raw_engine = doc.get("engine")
    engine_tbl: Mapping[str, object] = (
        raw_engine if isinstance(raw_engine, Mapping) else {}
    )
    engine_commit = str(engine_tbl.get("commit", "")).strip()
    capture_commit = str(engine_tbl.get("capture_commit", "")).strip()
    commit_problems: list[str] = []
    if doc:
        if not engine_commit:
            commit_problems.append("engine.commit: missing or empty")
        elif (
            expected_engine_commit is not None
            and engine_commit != expected_engine_commit.strip()
        ):
            commit_problems.append(
                f"engine.commit: recorded {engine_commit!r} differs from "
                f"expected {expected_engine_commit.strip()!r}"
            )
        if expected_capture_commit is not None:
            exp_cap = expected_capture_commit.strip()
            if capture_commit != exp_cap:
                commit_problems.append(
                    f"engine.capture_commit: recorded {capture_commit!r} "
                    f"differs from expected {exp_cap!r}"
                )
    raw_req = doc.get("request")
    req: Mapping[str, object] = raw_req if isinstance(raw_req, Mapping) else {}
    raw_case = doc.get("case")
    case_tbl: Mapping[str, object] = (
        raw_case if isinstance(raw_case, Mapping) else {}
    )
    raw_mm = req.get("missing_models")
    missing_models = list(raw_mm) if isinstance(raw_mm, list) else []
    raw_im = req.get("incomplete_models")
    incomplete_models = list(raw_im) if isinstance(raw_im, list) else []
    raw_ma = req.get("missing_artifacts")
    missing_artifacts = list(raw_ma) if isinstance(raw_ma, list) else []

    raw_pruned = False
    raw_path = snapshot_dir / RAW_DUMP_NAME
    if (
        not keep_raw_dump
        and not hash_problems
        and not commit_problems
        and not missing_models
        and not incomplete_models
        and not missing_artifacts
        and raw_path.is_file()
    ):
        raw_path.unlink()
        raw_pruned = True
        _, hash_problems = _check_manifest_hashes(snapshot_dir)

    verify_problems = [*hash_problems, *commit_problems]
    raw_snaps = doc.get("snapshots")
    snaps = raw_snaps if isinstance(raw_snaps, list) else []
    nz_list = [
        int(s["nz"]) for s in snaps if isinstance(s, Mapping) and "nz" in s
    ]
    stepdump_path = snapshot_dir / STEPDUMP_NAME
    stepdump_sha = (
        _sha256_file(stepdump_path)[0] if stepdump_path.is_file() else ""
    )
    manifest_path = snapshot_dir / MANIFEST_NAME
    manifest_sha = (
        _sha256_file(manifest_path)[0] if manifest_path.is_file() else ""
    )

    ok = (
        bool(doc)
        and not verify_problems
        and not missing_models
        and not incomplete_models
        and not missing_artifacts
    )
    result: dict[str, object] = {
        "target": target,
        "window": window,
        "suite": str(case_tbl.get("suite", "")),
        "case": str(case_tbl.get("case", "")),
        "part": case_tbl.get("part"),
        "engine_commit": engine_commit,
        "capture_commit": capture_commit,
        "first_model": req.get("first_model"),
        "last_model": req.get("last_model"),
        "nz": nz_list,
        "stepdump_sha256": stepdump_sha,
        "manifest_sha256": manifest_sha,
        "wall_s": round(float(wall_s), 2),
        "raw_dump_pruned": raw_pruned,
        "missing_models": missing_models,
        "incomplete_models": incomplete_models,
        "missing_artifacts": missing_artifacts,
        "verify_problems": verify_problems,
        "status": "ok" if ok else "failed",
    }

    if result_json_path is not None:
        result_json_path.parent.mkdir(parents=True, exist_ok=True)
        result_json_path.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    nz_txt = ",".join(str(x) for x in nz_list) if nz_list else "n/a"
    md = "\n".join(
        [
            f"### Capture `{target}:{window}` — **{'OK' if ok else 'FAILED'}**",
            "",
            f"- Case: `{result['suite']}/{result['case']}` (part "
            f"`{result['part']}`)",
            f"- Engine commit: `{engine_commit or 'missing'}`",
            f"- Capture commit: `{capture_commit or 'missing'}`",
            f"- Models: `{result['first_model']}..{result['last_model']}`",
            f"- `nz`: `{nz_txt}`",
            f"- `stepdump.txt` SHA-256: `{stepdump_sha or 'missing'}`",
            f"- `manifest.toml` SHA-256: `{manifest_sha or 'missing'}`",
            f"- Wall time: `{result['wall_s']} s`",
            f"- Raw dump pruned: `{str(raw_pruned).lower()}`",
            f"- Verify problems: `{len(verify_problems)}` | "
            f"missing models: `{len(missing_models)}` | "
            f"incomplete models: `{len(incomplete_models)}` | "
            f"missing artifacts: `{len(missing_artifacts)}`",
            "",
        ]
    )
    if step_summary_path is not None:
        with step_summary_path.open("a", encoding="utf-8") as fh:
            fh.write(md + "\n")

    if not ok:
        print(
            f"::error::capture {target}:{window} verification failed: "
            f"problems={verify_problems} missing_models={missing_models} "
            f"incomplete_models={incomplete_models} "
            f"missing_artifacts={missing_artifacts}",
            file=sys.stderr,
        )
        return 1, result
    return 0, result


def summarize(
    results_dir: pathlib.Path,
    step_summary_path: pathlib.Path | None = None,
) -> str:
    """Aggregate per-job result JSON files into a Markdown summary table."""
    records: list[dict[str, object]] = []
    if results_dir.is_dir():
        for path in sorted(results_dir.rglob("result.json")):
            records.append(json.loads(path.read_text(encoding="utf-8")))

    ok_count = sum(1 for r in records if r.get("status") == "ok")
    lines = [
        f"## Capture Batch Summary ({ok_count}/{len(records)} ok)",
        "",
        "| Target | Case | `engine_commit` | `capture_commit` | "
        "`first_model` | `nz` | `stepdump.txt` SHA-256 | `wall_s` | Status |",
        "| :-- | :-- | :-- | :-- | --: | :-- | :-- | --: | :-- |",
    ]
    for r in records:
        nz = r.get("nz")
        nz_txt = (
            ",".join(str(x) for x in nz)
            if isinstance(nz, list) and nz
            else "n/a"
        )
        sha = str(r.get("stepdump_sha256", ""))
        sha_short = f"{sha[:12]}..." if len(sha) > 12 else (sha or "missing")
        eng = str(r.get("engine_commit", ""))
        eng_short = f"{eng[:12]}" if eng else "missing"
        cap = str(r.get("capture_commit", ""))
        cap_short = f"{cap[:12]}" if cap else "missing"
        lines.append(
            f"| `{r.get('target')}:{r.get('window')}` | "
            f"`{r.get('suite')}/{r.get('case')}` | "
            f"`{eng_short}` | `{cap_short}` | "
            f"{r.get('first_model', 'n/a')} | `{nz_txt}` | "
            f"`{sha_short}` | {r.get('wall_s', 'n/a')} | "
            f"`{r.get('status', 'unknown')}` |"
        )
    lines.append("")
    text = "\n".join(lines)
    if step_summary_path is not None:
        with step_summary_path.open("a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return text


def _write_github_output(
    path: pathlib.Path, outputs: Mapping[str, str]
) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for key, value in outputs.items():
            if "\n" in value or "\r" in value:
                raise InputError(f"output {key!r} contains a newline")
            fh.write(f"{key}={value}\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``scripts/ci/capture_batch.py``."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Validate targets and emit matrix.")
    p_plan.add_argument("--recipe-file", type=pathlib.Path, required=True)
    p_plan.add_argument("--github-output", type=pathlib.Path, default=None)

    p_ver = sub.add_parser(
        "verify-snapshot", help="Verify snapshot manifest and prune raw dump."
    )
    p_ver.add_argument("--snapshot-dir", type=pathlib.Path, required=True)
    p_ver.add_argument("--target", required=True)
    p_ver.add_argument("--window", required=True)
    p_ver.add_argument(
        "--keep-raw-dump", choices=("true", "false"), default="false"
    )
    p_ver.add_argument("--wall-s", type=float, default=0.0)
    p_ver.add_argument("--expected-engine-commit", default=None)
    p_ver.add_argument("--expected-capture-commit", default=None)
    p_ver.add_argument("--step-summary", type=pathlib.Path, default=None)
    p_ver.add_argument("--result-json", type=pathlib.Path, default=None)

    p_sum = sub.add_parser(
        "summarize", help="Aggregate per-job result JSONs into Markdown."
    )
    p_sum.add_argument("--results-dir", type=pathlib.Path, required=True)
    p_sum.add_argument("--step-summary", type=pathlib.Path, default=None)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "plan":
            outputs = plan(os.environ, args.recipe_file)
            if args.github_output is not None:
                _write_github_output(args.github_output, outputs)
            print(json.dumps(outputs, indent=2, sort_keys=True))
            return 0
        if args.cmd == "verify-snapshot":
            rc, _ = verify_snapshot(
                snapshot_dir=args.snapshot_dir,
                keep_raw_dump=(args.keep_raw_dump == "true"),
                wall_s=args.wall_s,
                target=args.target,
                window=args.window,
                expected_engine_commit=args.expected_engine_commit,
                expected_capture_commit=args.expected_capture_commit,
                step_summary_path=args.step_summary,
                result_json_path=args.result_json,
            )
            return rc
        if args.cmd == "summarize":
            print(summarize(args.results_dir, args.step_summary))
            return 0
        raise InputError(f"unexpected command: {args.cmd}")
    except (InputError, OSError, tomllib.TOMLDecodeError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
