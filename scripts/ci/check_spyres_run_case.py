# SPDX-License-Identifier: GPL-3.0-or-later
"""Run one manifest case through ``spyres run`` and compare to MESA 26.4.1.

Validates the user-facing ``spyres run`` CLI end to end on a converted
``spyres-config/1`` configuration:

1. Resolves the case directory and any ported ``tests.case_extras`` handler
   (using the class ``pkg.mod:qualname`` spec directly when zero-arg
   instantiable, or generating a temporary zero-arg wrapper module inside the
   staging directory otherwise).
2. Stages ``spyres.toml`` and ``spyres.provenance.toml`` via
   :func:`spyres.testing.harness.config_stage.stage_case_config`.
3. Executes a negative-control subprocess with a broken
   ``missing_pkg.missing_mod:missing_factory`` spec and requires non-zero exit
   plus an explicit handler/import diagnostic before running the real case.
4. Executes ``spyres run`` as a subprocess, validates ``run_record.json`` via
   :func:`spyres.testing.harness.run_record_gate.validate_run_record`, and
   checks that ``extras`` matches the expected binding.
5. Evaluates logs, step counts, termination, and declared artifacts against
   MESA ``26.4.1`` references using the existing harness comparators and writes
   ``case_table.json`` and ``case_table.md`` under ``--out-dir``.
"""

from __future__ import annotations

import argparse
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
from dataclasses import dataclass
from typing import Any

from spyres.data import fetch
from spyres.extras.loader import ExtrasFactoryError, load_handler
from spyres.testing.compare import (
    artifact_compare,
    artifact_masks,
    declared_artifacts,
)
from spyres.testing.compare.history import case_diff as _hist_case_diff
from spyres.testing.compare.history import types as _hist_types
from spyres.testing.compare.history.types import DEFAULT_IGNORED_HEADER_KEYS
from spyres.testing.harness import (
    _case_verdict,
    _trace_types,
    _verdict_types,
    case_manifest,
    config_stage,
    report_json,
    report_markdown,
    run_record_gate,
)

BROKEN_HANDLER_SPEC = "missing_pkg.missing_mod:missing_factory"
_WRAPPER_MODULE_NAME = "spyres_run_extras_factory"


@dataclass(frozen=True)
class StockWorkSpec:
    """Reference metadata for one stock MESA 26.4.1 work template (#2005)."""

    scenario: str
    expected_steps: int
    expected_termination_exact: str | None
    expected_termination_suffix: str | None
    case_id: str = ""
    max_steps: int | None = None
    max_model_number_section: str | None = None
    max_model_number: int | None = None
    cap_note: str | None = None
    check_astero_track_copy: bool = False
    excluded_files: tuple[tuple[str, str], ...] = ()


STOCK_WORK_SPECS: dict[tuple[str, str], StockWorkSpec] = {
    ("star", "work"): StockWorkSpec(
        scenario="star_work",
        case_id="star/work",
        expected_steps=207,
        expected_termination_exact="Lnuc_div_L_zams_limit",
        expected_termination_suffix=None,
        excluded_files=(
            (
                "LOGS/pgstar.dat",
                "PGPLOT live-plot state file written by MESA; not emitted "
                "headlessly (deferred under #804).",
            ),
        ),
    ),
    ("binary", "work"): StockWorkSpec(
        scenario="binary_work_1000",
        case_id="binary/work",
        expected_steps=1000,
        expected_termination_exact="max_model_number",
        expected_termination_suffix=None,
        max_model_number_section="[binary.star1.controls]",
        max_model_number=1000,
        cap_note=(
            "capped at 1000 binary models: stock template sets no termination"
        ),
        excluded_files=(
            (
                "LOGS1/pgstar.dat",
                "PGPLOT live-plot state file written by MESA; not emitted "
                "headlessly (deferred under #804).",
            ),
        ),
    ),
    ("astero", "work"): StockWorkSpec(
        scenario="astero_work",
        case_id="astero/work",
        expected_steps=676,
        expected_termination_exact=None,
        expected_termination_suffix="term=limit_num_chi2_too_big",
        check_astero_track_copy=True,
        excluded_files=(
            (
                "tracks/sample_0001_history.data",
                "SPYRES-only copy of LOGS/history.data (not emitted by MESA "
                "astero/work); checked byte-equal to LOGS/history.data.",
            ),
        ),
    ),
}


@dataclass(frozen=True)
class ResolvedHandlerSpec:
    """Resolved Python ``pkg.mod:factory`` binding for a manifest case."""

    active: bool
    spec: str | None
    extras_paths: tuple[pathlib.Path, ...]
    wrapped: bool = False


def _render_wrapper_module(suite: str, case_dir: pathlib.Path) -> str:
    """Render a zero-arg factory delegating to ``resolve_case_extras``."""
    return (
        "from __future__ import annotations\n\n"
        "import pathlib\n\n"
        "from tests import case_extras\n\n\n"
        "def make_handler() -> object:\n"
        f"    handler = case_extras.resolve_case_extras(\n"
        f"        {suite!r}, pathlib.Path({str(case_dir)!r})\n"
        "    )\n"
        "    if handler is None:\n"
        "        raise RuntimeError(\n"
        "            'resolve_case_extras returned None for "
        f"{suite}/{case_dir.name}'\n"
        "        )\n"
        "    return handler\n"
    )


def resolve_handler_spec(
    suite: str,
    case_dir: pathlib.Path,
    staging_dir: pathlib.Path,
    *,
    repo_root: pathlib.Path,
) -> ResolvedHandlerSpec:
    """Resolve a zero-arg ``pkg.mod:factory`` spec for ``suite/case_dir``.

    Prefers the handler class's own ``module:qualname`` spec when
    :func:`spyres.extras.loader.load_handler` can instantiate it with no
    arguments. Falls back to generating a temporary zero-arg wrapper module in
    ``staging_dir`` for parameterized handlers (such as RSP cases).
    """
    repo_str = str(repo_root.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from tests import case_extras

    handler = case_extras.resolve_case_extras(suite, case_dir)
    if handler is None:
        return ResolvedHandlerSpec(active=False, spec=None, extras_paths=())

    cls = type(handler)
    direct_spec = f"{cls.__module__}:{cls.__qualname__}"
    try:
        load_handler(
            direct_spec,
            expected_suite=suite,  # type: ignore[arg-type]
            search_paths=[repo_root],
        )
        return ResolvedHandlerSpec(
            active=True,
            spec=direct_spec,
            extras_paths=(repo_root,),
            wrapped=False,
        )
    except ExtrasFactoryError:
        staging_dir.mkdir(parents=True, exist_ok=True)
        wrapper_path = staging_dir / f"{_WRAPPER_MODULE_NAME}.py"
        wrapper_path.write_text(
            _render_wrapper_module(suite, case_dir),
            encoding="utf-8",
        )
        wrapped_spec = f"{_WRAPPER_MODULE_NAME}:make_handler"
        load_handler(
            wrapped_spec,
            expected_suite=suite,  # type: ignore[arg-type]
            search_paths=[staging_dir, repo_root],
        )
        return ResolvedHandlerSpec(
            active=True,
            spec=wrapped_spec,
            extras_paths=(staging_dir, repo_root),
            wrapped=True,
        )


def build_broken_config_toml(config_toml: str) -> str:
    """Return a copy of ``config_toml`` with a deliberately broken handler."""
    parsed: dict[str, Any] = tomllib.loads(config_toml)
    if isinstance(parsed.get("extras"), dict) and (
        parsed["extras"].get("status") == "unported_fortran_stub"
    ):
        updated, changed = config_stage.activate_python_extras_toml(
            config_toml, BROKEN_HANDLER_SPEC
        )
        if changed:
            return updated

    raw_lines = config_toml.splitlines()
    out: list[str] = []
    i = 0
    saw_extras = False
    while i < len(raw_lines):
        line = raw_lines[i]
        if line.strip() == "[extras]":
            saw_extras = True
            j = i + 1
            while j < len(raw_lines) and not raw_lines[j].strip().startswith(
                "["
            ):
                j += 1
            out.extend(
                [
                    "[extras]",
                    'language = "python"',
                    'status = "active"',
                    f'handler = "{BROKEN_HANDLER_SPEC}"',
                ]
            )
            i = j
            continue
        out.append(line)
        i += 1
    if not saw_extras:
        if out and out[-1].strip():
            out.append("")
        out.extend(
            [
                "[extras]",
                'language = "python"',
                'status = "active"',
                f'handler = "{BROKEN_HANDLER_SPEC}"',
            ]
        )
    result = "\n".join(out) + "\n"
    tomllib.loads(result)
    return result


def _parse_trailing_json_object(stdout_text: str) -> dict[str, Any]:
    """Extract the final JSON report object emitted on stdout."""
    stripped = stdout_text.strip()
    if not stripped:
        raise ValueError("spyres run produced empty stdout (expected JSON)")
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    lines = stdout_text.splitlines()
    decoder = json.JSONDecoder()
    for idx in range(len(lines) - 1, -1, -1):
        if lines[idx].lstrip().startswith("{"):
            candidate = "\n".join(lines[idx:])
            try:
                parsed, _end = decoder.raw_decode(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    raise ValueError("could not parse JSON report object from spyres run")


def _spyres_run_cmd(
    config_path: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    extras_paths: Sequence[pathlib.Path] = (),
    numerics_mode: str = "strict",
) -> list[str]:
    """Build the subprocess argv invoking ``spyres run``."""
    cmd = [
        sys.executable,
        "-m",
        "spyres.cli",
        "run",
        str(config_path),
        "--out",
        str(out_dir),
        "--numerics-mode",
        numerics_mode,
        "--json",
    ]
    for path in extras_paths:
        cmd.extend(["--extras-path", str(path)])
    return cmd


def run_negative_control(
    config_toml: str,
    staging_dir: pathlib.Path,
    *,
    timeout_sec: float | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Assert that a broken ``pkg.mod:factory`` spec fails before step 1."""
    neg_dir = staging_dir / "negative_control"
    neg_out = neg_dir / "out"
    neg_dir.mkdir(parents=True, exist_ok=True)
    neg_toml = neg_dir / "spyres.toml"
    neg_toml.write_text(
        build_broken_config_toml(config_toml),
        encoding="utf-8",
    )
    cmd = _spyres_run_cmd(neg_toml, neg_out)
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    combined = f"{proc.stderr}\n{proc.stdout}"
    mentions_handler = BROKEN_HANDLER_SPEC in combined
    mentions_failure = any(
        tok in combined.lower()
        for tok in ("failed to import", "failed to load", "error:")
    )
    passed = proc.returncode != 0 and mentions_handler and mentions_failure
    return {
        "passed": passed,
        "returncode": proc.returncode,
        "handler": BROKEN_HANDLER_SPEC,
        "mentions_handler": mentions_handler,
        "mentions_failure": mentions_failure,
        "stderr": proc.stderr.strip(),
        "stdout": proc.stdout.strip(),
    }


def _resolve_artifact_ref_roots(
    base_dir: pathlib.Path | None,
    artifacts_ref_dir: pathlib.Path | None,
    repo_root: pathlib.Path,
) -> list[pathlib.Path]:
    """Build deduplicated artifact reference search roots."""
    candidates: list[pathlib.Path] = []
    explicit = (
        str(artifacts_ref_dir)
        if artifacts_ref_dir is not None
        else os.environ.get("SPYRES_ARTIFACTS_DIR", "")
    )
    if explicit.strip():
        candidates.append(pathlib.Path(explicit.strip()).expanduser())
    if base_dir is not None:
        candidates.append(base_dir)
    candidates.append(repo_root)
    try:
        candidates.append(fetch.resolve_mesa_artifacts_dir())
    except FileNotFoundError:
        pass
    try:
        candidates.append(fetch.resolve_mesa_histories_dir())
    except FileNotFoundError:
        pass
    candidates.append(
        repo_root / "benchmarks" / "history_harness" / "reference_artifacts"
    )
    roots: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for cand in candidates:
        resolved = cand.resolve()
        if resolved not in seen:
            seen.add(resolved)
            roots.append(cand)
    return roots


def _resolve_history_path(
    suite: str,
    work_dir: pathlib.Path,
    report: dict[str, Any],
) -> pathlib.Path | None:
    """Locate the primary emitted history file inside ``work_dir``."""
    if suite == "binary":
        for cand in (
            work_dir / "LOGS" / "binary_history.data",
            work_dir / "binary_history.data",
        ):
            if cand.is_file():
                return cand
        return None
    stages = report.get("stages")
    if isinstance(stages, list) and stages:
        last_logs = work_dir / "LOGS" / "history.data"
        if last_logs.is_file():
            return last_logs
    direct = work_dir / "LOGS" / "history.data"
    if direct.is_file():
        return direct
    hits = sorted(work_dir.glob("LOGS*/history.data"))
    return hits[-1] if hits else None


def _build_trace_outcome(
    suite: str,
    case: str,
    report: dict[str, Any],
    *,
    work_dir: pathlib.Path,
    returncode: int,
    elapsed_sec: float,
    stdout_text: str,
    stderr_text: str,
    expected_extras: dict[str, str | None],
) -> _trace_types.TraceRunOutcome:
    """Convert a ``spyres run`` report into a ``TraceRunOutcome``."""
    hist_path = _resolve_history_path(suite, work_dir, report)
    raw_stages = report.get("stages")
    stage_steps: tuple[int, ...] = ()
    stages_total = 0
    stage_reached: int | None = None
    if isinstance(raw_stages, list) and raw_stages:
        stage_steps = tuple(
            int(
                st["model_number"]
                if st.get("model_number") is not None
                else st.get("steps_taken", 0)
            )
            for st in raw_stages
            if isinstance(st, dict)
        )
        stages_total = len(raw_stages)
        stage_reached = len(raw_stages)
    tracks: tuple[pathlib.Path, ...] = ()
    if suite == "astero":
        tracks = tuple(sorted(work_dir.rglob("sample_*_history.data")))

    ok = returncode == 0 and bool(report.get("passed", False))
    retry_key = "binary_retries" if suite == "binary" else "total_retries"
    if retry_key in report and report[retry_key] is not None:
        retries = int(report[retry_key])
    elif ok:
        raise KeyError(
            f"{suite}/{case}: missing required {retry_key!r} "
            "in spyres run report"
        )
    else:
        retries = 0
    err_msg = "" if ok else stderr_text.strip()
    return _trace_types.TraceRunOutcome(
        suite=suite,
        case=case,
        status="ok" if ok else "error",
        termination_code=str(report.get("termination_code", "")),
        steps=int(report.get("total_steps", 0)),
        retries=retries,
        wall_time_sec=elapsed_sec,
        peak_rss_gb=0.0,
        history_path=hist_path,
        error_message=err_msg,
        track_history_paths=tracks,
        stage_steps=stage_steps,
        stages_total=stages_total,
        stage_reached=stage_reached,
        star1_final_model_number=(
            int(report["star1_final_model_number"])
            if "star1_final_model_number" in report
            and report["star1_final_model_number"] is not None
            else None
        ),
        star1_retries=(
            int(report["star1_retries"])
            if "star1_retries" in report and report["star1_retries"] is not None
            else None
        ),
        stage_counters=_trace_types.counters_from_report(report),
        stdout_text=stdout_text,
        numerics_mode=str(report.get("numerics_mode", "strict")),
        extras_language=str(expected_extras["language"] or ""),
        extras_handler=expected_extras["handler"],
    )


def _compare_single_artifact(
    entry: case_manifest.CaseManifestEntry,
    outcome: _trace_types.TraceRunOutcome,
    run_dirs: list[pathlib.Path],
    base_dir: pathlib.Path | None,
    repo_root: pathlib.Path,
) -> artifact_compare.ArtifactComparison | None:
    """Compare a manifest-declared single artifact when present."""
    if entry.artifact is None:
        return None
    roots = [repo_root]
    if base_dir is not None:
        roots.insert(0, base_dir)
    root = next(
        (r for r in roots if (r / entry.artifact.reference).is_file()),
        roots[-1],
    )
    return artifact_compare.compare_files(
        entry.artifact, root, run_dirs, run_stdout=outcome.stdout_text
    )


def _expected_extras_block(resolved: ResolvedHandlerSpec) -> dict[str, Any]:
    if resolved.active and resolved.spec is not None:
        return {"language": "python", "handler": resolved.spec}
    return {"language": "none", "handler": None}


def _check_run_record(
    work_dir: pathlib.Path,
    log_copy_dir: pathlib.Path,
    *,
    suite: str,
    case: str,
    expected_extras: dict[str, str | None],
) -> tuple[list[str], pathlib.Path | None, dict[str, Any] | None]:
    """Validate ``run_record.json``, verify ``extras``, and copy to logs."""
    src_rec = work_dir / "run_record.json"
    if not src_rec.is_file():
        return [f"{suite}/{case}: missing {src_rec}"], None, None
    try:
        payload = json.loads(src_rec.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{suite}/{case}: invalid run_record.json: {exc}"], None, None
    errs, _stats = run_record_gate.validate_run_record(
        payload, label=f"{suite}/{case}"
    )
    recorded_extras = payload.get("extras")
    if recorded_extras != expected_extras:
        errs.append(
            f"{suite}/{case}: run_record extras mismatch: "
            f"expected {expected_extras!r}, got {recorded_extras!r}"
        )
    log_copy_dir.mkdir(parents=True, exist_ok=True)
    dst_rec = log_copy_dir / "run_record.json"
    shutil.copy2(src_rec, dst_rec)
    return errs, dst_rec, payload


def _is_shared_logs_multistage_star_case(
    entry: case_manifest.CaseManifestEntry,
    *,
    repo_root: pathlib.Path,
) -> bool:
    """Return ``True`` for multi-stage star cases sharing top-level ``LOGS/``.

    Reads ``entry.reference_path`` from ``case_manifest.toml`` and stage count
    from ``mesa_testhub_26_4_1.json`` rather than matching case names.
    """
    if entry.suite != "star":
        return False
    norm_ref = entry.reference_path.replace("\\", "/")
    if not norm_ref.endswith("/LOGS/history.data"):
        return False
    testhub_path = (
        repo_root
        / "benchmarks"
        / "history_harness"
        / "mesa_testhub_26_4_1.json"
    )
    if not testhub_path.is_file():
        return False
    data = json.loads(testhub_path.read_text(encoding="utf-8"))
    case_entry = data.get("cases", {}).get(f"{entry.suite}/{entry.case}", {})
    inlists = case_entry.get("inlists", [])
    return isinstance(inlists, list) and len(inlists) > 1


def _compare_artifacts_for_spyres_run(
    suite: str,
    case: str,
    ref_roots: Sequence[pathlib.Path],
    work_dir: pathlib.Path,
    *,
    shared_logs_multistage: bool,
    ignored_header_keys: Sequence[str] | frozenset[str],
    masks: Sequence[artifact_masks.ArtifactMask],
) -> tuple[declared_artifacts.CaseArtifactsComparison, list[str]]:
    """Compare declared artifacts, marking ``stage_logs/`` N/A when appropriate.

    ``spyres run`` follows upstream MESA ``./rn`` overwrite semantics and does
    not emit harness-only ``stage_logs/part_NN_*`` snapshots. For multi-stage
    shared-``LOGS`` star cases, ``stage_logs/`` reference entries are returned
    separately as not-applicable rather than counted as missing or dropped
    silently.
    """
    ref_map = declared_artifacts.discover_reference_artifacts(
        suite, case, ref_roots
    )
    ref_manifest = declared_artifacts.has_reference_manifest(
        suite, case, ref_roots
    )
    run_map = declared_artifacts.discover_run_artifacts(work_dir)
    if shared_logs_multistage:
        na_stage_logs = sorted(
            rel for rel in ref_map if rel.startswith("stage_logs/")
        )
        filtered_ref = {
            rel: val
            for rel, val in ref_map.items()
            if not rel.startswith("stage_logs/")
        }
    else:
        na_stage_logs = []
        filtered_ref = ref_map
    comp = declared_artifacts._compare_artifact_maps(
        suite,
        case,
        filtered_ref,
        run_map,
        ref_manifest=ref_manifest,
        no_ref_if_empty=True,
        ignored_header_keys=ignored_header_keys,
        masks=masks,
    )
    return comp, na_stage_logs


def _compare_shared_logs_top_level_history(
    entry: case_manifest.CaseManifestEntry,
    base_dir: pathlib.Path | None,
    work_dir: pathlib.Path,
    staging_dir: pathlib.Path,
    *,
    shared_logs_multistage: bool,
) -> tuple[_hist_types.FullHistoryComparison | None, list[str]]:
    """Compare top-level ``LOGS/`` histories for shared-``LOGS`` star cases."""
    if not shared_logs_multistage or base_dir is None:
        return None, []
    norm_ref = entry.reference_path.replace("\\", "/")
    ref_case_dir = base_dir / pathlib.PurePosixPath(norm_ref).parent.parent
    sl_dir = ref_case_dir / "stage_logs"
    if not sl_dir.is_dir():
        return None, []
    na_stage_logs = sorted(
        p.relative_to(ref_case_dir).as_posix()
        for p in sl_dir.rglob("*")
        if p.is_file()
    )
    ref_view = staging_dir / "ref_top_level"
    ref_view.mkdir(parents=True, exist_ok=True)
    for child in sorted(ref_case_dir.iterdir()):
        if child.name == "stage_logs":
            continue
        link = ref_view / child.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(child)
    comp = _hist_case_diff.compare_case_runs(
        ref_view,
        work_dir,
        suite=entry.suite,
        case=entry.case,
        include_astero_tracks=True,
        prefix_only=False,
        exact_row_match=True,
    )
    return comp, na_stage_logs


def _render_check_markdown(
    base_md: str,
    *,
    neg_ctrl: dict[str, Any],
    expected_extras: dict[str, str | None],
    run_record_errors: list[str],
    run_record_path: pathlib.Path | None,
    not_applicable_stage_logs: Sequence[str] = (),
) -> str:
    """Append a concise ``spyres run`` check section to ``case_table.md``."""
    lines = [
        base_md.rstrip("\n"),
        "",
        "## `spyres run` Check",
        "",
        (
            "- **Expected extras:** "
            f"`{json.dumps(expected_extras, sort_keys=True)}`"
        ),
        (
            f"- **Negative control (`{BROKEN_HANDLER_SPEC}`):** "
            f"`{'pass' if neg_ctrl['passed'] else 'fail'}` "
            f"(exit `{neg_ctrl['returncode']}`)"
        ),
        (
            f"- **Run record:** `{run_record_path}` "
            f"(errors: `{len(run_record_errors)}`)"
        ),
    ]
    for err in run_record_errors:
        lines.append(f"  - `{err}`")
    if not_applicable_stage_logs:
        lines.append(
            "- **Not-applicable `stage_logs/` entries (harness-only, "
            f"`{len(not_applicable_stage_logs)}`):**"
        )
        for rel in not_applicable_stage_logs:
            lines.append(f"  - `{rel}`")
    lines.append("")
    return "\n".join(lines)


def _check_overall_ok(
    *,
    neg_ctrl: dict[str, Any],
    run_rc: int,
    run_record_errors: list[str],
    record: _verdict_types.CaseHarnessRecord,
    arts_comp: declared_artifacts.CaseArtifactsComparison,
) -> bool:
    """Return ``True`` only when every required check succeeded."""
    return (
        bool(neg_ctrl.get("passed", False))
        and run_rc == 0
        and not run_record_errors
        and record.verdict == "pass"
        and record.bit_identical is True
        and record.termination_matches is True
        and arts_comp.ok
    )


def _resolve_case_dir(
    suite: str,
    case: str,
    mesa_dir: pathlib.Path | None,
) -> pathlib.Path:
    """Resolve ``<suite>/test_suite/<case>`` without importing ``_rust``."""
    base = (
        mesa_dir.expanduser().resolve()
        if mesa_dir is not None
        else fetch.resolve_mesa_test_inputs_dir().resolve()
    )
    candidate = base / suite / "test_suite" / case
    if not candidate.is_dir():
        raise FileNotFoundError(
            f"case directory not found: {candidate} "
            "(run 'spyres data fetch --include-test-inputs' or set "
            "MESA_DIR)"
        )
    return candidate


def _is_mesa_table_name(name: str) -> bool:
    return name in ("history.data", "binary_history.data") or (
        name.startswith("profile") and name.endswith(".data")
    )


def _compare_mesa_table_lines(
    ref_path: pathlib.Path,
    run_path: pathlib.Path,
    *,
    ignored_header_keys: frozenset[str] = DEFAULT_IGNORED_HEADER_KEYS,
) -> list[str]:
    """Compare a MESA table file while masking header provenance keys."""
    ref_lines = ref_path.read_text(encoding="utf-8").splitlines()
    run_lines = run_path.read_text(encoding="utf-8").splitlines()
    if len(ref_lines) != len(run_lines):
        return [
            f"line count mismatch: ref={len(ref_lines)}, run={len(run_lines)}"
        ]
    if len(ref_lines) < 3:
        return ["exact byte mismatch"] if ref_lines != run_lines else []

    diffs: list[str] = []
    ref_cols = ref_lines[1].split()
    run_cols = run_lines[1].split()
    ref_vals = ref_lines[2].split()
    run_vals = run_lines[2].split()
    if len(ref_cols) != len(ref_vals) or len(run_cols) != len(run_vals):
        diffs.append("header column/value count mismatch")
    elif ref_cols == run_cols:
        if ref_lines[0] != run_lines[0]:
            diffs.append("line 1 differs")
        if ref_lines[1] != run_lines[1]:
            diffs.append("line 2 differs")
        for idx, (col, rv, sv) in enumerate(
            zip(ref_cols, ref_vals, run_vals, strict=True)
        ):
            if rv != sv and col not in ignored_header_keys:
                diffs.append(
                    f"header key {col!r} (col {idx + 1}) differs: "
                    f"ref={rv!r}, run={sv!r}"
                )
    else:
        # MESA 26.4.1 binary_history.data omits math_backend in its 8-column
        # header while SPYRES emits the 9-column header including math_backend.
        ref_map = dict(zip(ref_cols, ref_vals, strict=True))
        run_map = dict(zip(run_cols, run_vals, strict=True))
        ref_non_ign = [c for c in ref_cols if c not in ignored_header_keys]
        run_non_ign = [c for c in run_cols if c not in ignored_header_keys]
        if ref_non_ign != run_non_ign:
            diffs.append(
                f"header non-ignored columns differ: "
                f"ref={ref_non_ign}, run={run_non_ign}"
            )
        else:
            for col in ref_non_ign:
                if ref_map[col] != run_map[col]:
                    diffs.append(
                        f"header key {col!r} differs: "
                        f"ref={ref_map[col]!r}, run={run_map[col]!r}"
                    )

    for idx in range(3, len(ref_lines)):
        if ref_lines[idx] != run_lines[idx]:
            diffs.append(f"first body mismatch at line {idx + 1}")
            break
    return diffs


def _inject_max_model_number(
    config_toml: str,
    section: str,
    max_model_number: int,
) -> str:
    """Insert ``max_model_number`` into ``section`` of a converted TOML."""
    lines = config_toml.splitlines(keepends=True)
    for idx, line in enumerate(lines):
        if line.strip() == section:
            lines.insert(idx + 1, f"max_model_number = {max_model_number}\n")
            return "".join(lines)
    raise ValueError(f"section {section!r} not found in converted spyres.toml")


def compare_stock_work_outputs(
    ref_dir: pathlib.Path,
    run_dir: pathlib.Path,
    spec: StockWorkSpec,
    *,
    ignored_header_keys: frozenset[str] = DEFAULT_IGNORED_HEADER_KEYS,
    repo_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Compare a ``spyres run`` output directory against committed refs."""
    from spyres.testing.compare import artifact_masks

    eff_repo_root = (
        repo_root.resolve()
        if repo_root is not None
        else case_manifest.repo_root()
    )
    masks = artifact_masks.load_artifact_masks(
        artifact_masks.default_masks_path(eff_repo_root)
    )
    ref_files = sorted(
        p
        for p in ref_dir.rglob("*")
        if p.is_file() and p.name != "run_record.json"
    )
    identical = 0
    differing: list[dict[str, Any]] = []
    missing: list[str] = []
    compared_files: list[dict[str, Any]] = []
    for ref_path in ref_files:
        rel = ref_path.relative_to(ref_dir).as_posix()
        run_path = run_dir / rel
        is_photo = rel.startswith("photos/")
        if _is_mesa_table_name(ref_path.name):
            kind = "mesa_table"
        elif is_photo:
            kind = "photo"
        else:
            kind = "exact_file"
        if not run_path.is_file():
            missing.append(rel)
            compared_files.append(
                {
                    "relpath": rel,
                    "kind": kind,
                    "status": "missing",
                    "masks_applied": {},
                }
            )
            continue
        masks_applied: dict[str, int] = {}
        if kind == "mesa_table":
            reasons = _compare_mesa_table_lines(
                ref_path, run_path, ignored_header_keys=ignored_header_keys
            )
        elif kind == "photo":
            masked = artifact_masks.equal_under_masks(
                rel,
                ref_path.read_bytes(),
                run_path.read_bytes(),
                masks,
                case=spec.case_id or None,
            )
            if masked is None:
                reasons = ["photo byte mismatch outside declared masks"]
            else:
                masks_applied = dict(masked)
                reasons = []
        elif ref_path.read_bytes() != run_path.read_bytes():
            reasons = ["exact byte mismatch"]
        else:
            reasons = []
        if reasons:
            differing.append({"file": rel, "reasons": reasons})
            compared_files.append(
                {
                    "relpath": rel,
                    "kind": kind,
                    "status": "mismatch",
                    "masks_applied": masks_applied,
                }
            )
        else:
            identical += 1
            compared_files.append(
                {
                    "relpath": rel,
                    "kind": kind,
                    "status": "masked_ok" if masks_applied else "ok",
                    "masks_applied": masks_applied,
                }
            )
    extra_checks: list[str] = []
    if spec.check_astero_track_copy:
        track = run_dir / "tracks" / "sample_0001_history.data"
        hist = run_dir / "LOGS" / "history.data"
        if not track.is_file():
            missing.append("tracks/sample_0001_history.data")
        elif hist.is_file() and track.read_bytes() != hist.read_bytes():
            differing.append(
                {
                    "file": "tracks/sample_0001_history.data",
                    "reasons": ["does not match LOGS/history.data"],
                }
            )
        else:
            extra_checks.append("tracks/sample_0001_history.data==LOGS/history")
    ok = not missing and not differing and bool(ref_files)
    return {
        "status": "ok" if ok else "mismatch",
        "identical_files": identical,
        "total_ref_files": len(ref_files),
        "differing_files": len(differing),
        "missing_run_files": len(missing),
        "extra_run_files": 0,
        "differing": differing,
        "missing": missing,
        "extra_checks": extra_checks,
        "compared_files": compared_files,
        "excluded_files": [
            {"relpath": rel, "reason": reason}
            for rel, reason in spec.excluded_files
        ],
    }


def _resolve_stock_work_dir(
    suite: str,
    mesa_dir: pathlib.Path | None,
) -> pathlib.Path:
    """Resolve ``<MESA_DIR>/<suite>/work`` without importing ``_rust``."""
    base = (
        mesa_dir.expanduser().resolve()
        if mesa_dir is not None
        else fetch.resolve_mesa_test_inputs_dir().resolve()
    )
    candidate = base / suite / "work"
    if not candidate.is_dir():
        raise FileNotFoundError(
            f"stock work directory not found: {candidate} "
            "(run 'spyres data fetch --include-test-inputs' or set MESA_DIR)"
        )
    return candidate


def _run_stock_work_check(
    suite: str,
    spec: StockWorkSpec,
    out_dir: pathlib.Path,
    *,
    timeout_sec: float | None = None,
    max_rss_gb: float | None = None,
    mesa_dir: pathlib.Path | None = None,
    repo_root: pathlib.Path | None = None,
) -> int:
    """Convert, execute, and compare one stock MESA 26.4.1 work template."""
    from spyres.migrate import convert

    eff_repo_root = (
        repo_root.resolve()
        if repo_root is not None
        else case_manifest.repo_root()
    )
    eff_mesa_dir = (
        mesa_dir
        if mesa_dir is not None
        else (
            pathlib.Path(os.environ["MESA_DIR"])
            if os.environ.get("MESA_DIR", "").strip()
            else None
        )
    )
    case_dir = _resolve_stock_work_dir(suite, eff_mesa_dir)
    ref_dir = (
        eff_repo_root
        / "benchmarks"
        / "fortran_mesa"
        / "stock_work_oracles"
        / spec.scenario
    )
    if not ref_dir.is_dir():
        print(
            f"error: stock work oracle dir not found: {ref_dir}",
            file=sys.stderr,
        )
        return 1

    out_root = out_dir.resolve()
    work_dir = out_root / "work" / suite / "work"
    log_copy_dir = out_root / "logs" / suite / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    log_copy_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    src_dir = str(eff_repo_root / "src")
    repo_dir = str(eff_repo_root)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        [src_dir, repo_dir, *([prev_pp] if prev_pp else [])]
    )
    expected_extras: dict[str, str | None] = {
        "language": "none",
        "handler": None,
    }

    with tempfile.TemporaryDirectory(prefix="spyres_stock_work_") as tmp_raw:
        staging_dir = pathlib.Path(tmp_raw)
        cfg_dir = staging_dir / "cfg"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        conv = convert.convert_case(
            case_dir,
            mesa_dir=eff_mesa_dir,
            suite=suite,
            repo_root=eff_repo_root,
            validate=True,
        )
        config_text = conv.config_toml
        if (
            spec.max_model_number_section is not None
            and spec.max_model_number is not None
        ):
            config_text = _inject_max_model_number(
                config_text,
                spec.max_model_number_section,
                spec.max_model_number,
            )
        config_path = cfg_dir / "spyres.toml"
        prov_path = cfg_dir / "spyres.provenance.toml"
        config_path.write_text(config_text, encoding="utf-8")
        prov_path.write_text(conv.provenance_toml, encoding="utf-8")

        conv_errors: list[str] = []
        if conv.unclassified_count != 0:
            conv_errors.append(f"unclassified_count={conv.unclassified_count}")
        if conv.extras_refusals:
            conv_errors.append(
                f"unexpected extras refusals: {len(conv.extras_refusals)}"
            )

        neg_ctrl = run_negative_control(
            conv.config_toml,
            staging_dir,
            timeout_sec=timeout_sec,
            env=env,
        )
        cmd = _spyres_run_cmd(config_path, work_dir)
        if spec.max_steps is not None:
            cmd.extend(["--max-steps", str(spec.max_steps)])
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        elapsed_sec = time.monotonic() - t0
        (log_copy_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
        (log_copy_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")

    report: dict[str, Any] = {}
    parse_errors: list[str] = []
    try:
        report = _parse_trailing_json_object(proc.stdout)
    except ValueError as exc:
        parse_errors.append(str(exc))

    rec_errors, rec_path, _rec_payload = _check_run_record(
        work_dir,
        log_copy_dir,
        suite=suite,
        case="work",
        expected_extras=expected_extras,
    )
    all_rec_errors = [*conv_errors, *parse_errors, *rec_errors]
    arts_comp = compare_stock_work_outputs(
        ref_dir, work_dir, spec, repo_root=eff_repo_root
    )

    actual_steps = report.get("total_steps")
    actual_term = str(report.get("termination_code") or "")
    steps_ok = actual_steps == spec.expected_steps
    if spec.expected_termination_exact is not None:
        term_ok = actual_term == spec.expected_termination_exact
    elif spec.expected_termination_suffix is not None:
        term_ok = actual_term.endswith(spec.expected_termination_suffix)
    else:
        term_ok = bool(actual_term)

    ok = (
        bool(neg_ctrl.get("passed", False))
        and proc.returncode == 0
        and not all_rec_errors
        and steps_ok
        and term_ok
        and arts_comp["status"] == "ok"
    )
    verdict = "pass" if ok else "fail"
    row = {
        "suite": suite,
        "case": "work",
        "verdict": verdict,
        "steps": actual_steps,
        "steps_pair": f"{actual_steps}/{spec.expected_steps}",
        "termination_code": actual_term,
        "expected_steps": spec.expected_steps,
        "elapsed_sec": round(elapsed_sec, 3),
        "artifacts_comparison": arts_comp,
    }
    payload: dict[str, Any] = {
        "schema": "spyres-stock-work-check/1",
        "numerics_mode": "strict",
        "cases": [row],
        "spyres_run_check": {
            "suite": suite,
            "case": "work",
            "scenario": spec.scenario,
            "cap_note": spec.cap_note,
            "max_rss_gb": max_rss_gb,
            "expected_extras": expected_extras,
            "negative_control": neg_ctrl,
            "run_returncode": proc.returncode,
            "run_record_path": str(rec_path) if rec_path is not None else None,
            "run_record_errors": all_rec_errors,
            "steps_ok": steps_ok,
            "term_ok": term_ok,
            "artifacts_ok": arts_comp["status"] == "ok",
        },
    }
    md_lines = [
        f"# spyres run Stock Work Check ({suite}/work)",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **Steps:** `{actual_steps}/{spec.expected_steps}`",
        f"- **Termination:** `{actual_term}`",
        (
            f"- **Artifacts:** `{arts_comp['identical_files']}/"
            f"{arts_comp['total_ref_files']}` "
            f"(diff=`{arts_comp['differing_files']}`, "
            f"miss=`{arts_comp['missing_run_files']}`)"
        ),
        (
            f"- **Negative control (`{BROKEN_HANDLER_SPEC}`):** "
            f"`{'pass' if neg_ctrl['passed'] else 'fail'}` "
            f"(exit `{neg_ctrl['returncode']}`)"
        ),
        f"- **Run record errors:** `{len(all_rec_errors)}`",
    ]
    if spec.cap_note is not None:
        md_lines.append(f"- **Cap note:** {spec.cap_note}")
    for err in all_rec_errors:
        md_lines.append(f"  - `{err}`")
    for diff in arts_comp["differing"]:
        md_lines.append(f"  - diff `{diff['file']}`: {diff['reasons']}")
    for miss in arts_comp["missing"]:
        md_lines.append(f"  - missing `{miss}`")
    md_lines.append("")
    (out_root / "case_table.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_root / "case_table.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    return 0 if ok else 1


def run_check(
    suite: str,
    case: str,
    out_dir: pathlib.Path,
    *,
    timeout_sec: float | None = None,
    max_rss_gb: float | None = None,
    artifacts_ref_dir: pathlib.Path | None = None,
    mesa_dir: pathlib.Path | None = None,
    repo_root: pathlib.Path | None = None,
) -> int:
    """Execute the full ``spyres run`` check for one manifest or work case."""
    stock_spec = STOCK_WORK_SPECS.get((suite, case))
    if stock_spec is not None:
        return _run_stock_work_check(
            suite,
            stock_spec,
            out_dir,
            timeout_sec=timeout_sec,
            max_rss_gb=max_rss_gb,
            mesa_dir=mesa_dir,
            repo_root=repo_root,
        )
    eff_repo_root = (
        repo_root.resolve()
        if repo_root is not None
        else case_manifest.repo_root()
    )
    manifest = case_manifest.load_case_manifest()
    known_gaps = case_manifest.load_known_gaps()
    entry = next(
        (c for c in manifest.cases if c.suite == suite and c.case == case),
        None,
    )
    if entry is None:
        print(
            f"error: case {suite}/{case} not found in case_manifest.toml",
            file=sys.stderr,
        )
        return 1

    eff_mesa_dir = (
        mesa_dir
        if mesa_dir is not None
        else (
            pathlib.Path(os.environ["MESA_DIR"])
            if os.environ.get("MESA_DIR", "").strip()
            else None
        )
    )
    case_dir = _resolve_case_dir(suite, case, eff_mesa_dir)
    base_dir: pathlib.Path | None
    try:
        base_dir = fetch.resolve_mesa_histories_dir()
    except FileNotFoundError:
        base_dir = eff_repo_root

    out_root = out_dir.resolve()
    work_dir = out_root / "work" / suite / case
    log_copy_dir = out_root / "logs" / suite / case
    work_dir.mkdir(parents=True, exist_ok=True)
    log_copy_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    src_dir = str(eff_repo_root / "src")
    repo_dir = str(eff_repo_root)
    prev_pp = env.get("PYTHONPATH", "")
    pp_parts = [src_dir, repo_dir]
    if prev_pp:
        pp_parts.append(prev_pp)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    with tempfile.TemporaryDirectory(prefix="spyres_run_chk_") as tmp_raw:
        staging_dir = pathlib.Path(tmp_raw)
        staged_case_dir = staging_dir / case
        shutil.copytree(case_dir, staged_case_dir, symlinks=True)
        resolved = resolve_handler_spec(
            suite,
            staged_case_dir,
            staging_dir,
            repo_root=eff_repo_root,
        )
        expected_extras = _expected_extras_block(resolved)
        staged = config_stage.stage_case_config(
            staged_case_dir,
            staged_case_dir,
            suite=suite,
            mesa_dir=eff_mesa_dir,
            inputs_base_dir=staged_case_dir,
            skip_optional=True,
            extras_active=resolved.active,
            extras_handler=resolved.spec,
            repo_root=eff_repo_root,
        )
        config_toml = staged.config_path.read_text(encoding="utf-8")
        neg_ctrl = run_negative_control(
            config_toml,
            staging_dir,
            timeout_sec=timeout_sec,
            env=env,
        )
        if not neg_ctrl["passed"]:
            print(
                f"error: negative control failed for {suite}/{case}: "
                f"{json.dumps(neg_ctrl, sort_keys=True)}",
                file=sys.stderr,
            )

        t0 = time.monotonic()
        cmd = _spyres_run_cmd(
            staged.config_path,
            work_dir,
            extras_paths=resolved.extras_paths,
        )
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        elapsed_sec = time.monotonic() - t0
        (log_copy_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
        (log_copy_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")

        report: dict[str, Any] = {}
        parse_errors: list[str] = []
        try:
            report = _parse_trailing_json_object(proc.stdout)
        except ValueError as exc:
            parse_errors.append(str(exc))

        rec_errors, rec_path, _rec_payload = _check_run_record(
            work_dir,
            log_copy_dir,
            suite=suite,
            case=case,
            expected_extras=expected_extras,
        )
        all_rec_errors = [*parse_errors, *rec_errors]

        outcome = _build_trace_outcome(
            suite,
            case,
            report,
            work_dir=work_dir,
            returncode=proc.returncode,
            elapsed_sec=elapsed_sec,
            stdout_text=proc.stdout,
            stderr_text=proc.stderr,
            expected_extras=expected_extras,
        )
        shared_logs_multistage = _is_shared_logs_multistage_star_case(
            entry, repo_root=eff_repo_root
        )
        ref_roots = _resolve_artifact_ref_roots(
            base_dir, artifacts_ref_dir, eff_repo_root
        )
        arts_comp, na_art_stage_logs = _compare_artifacts_for_spyres_run(
            suite,
            case,
            ref_roots,
            work_dir,
            shared_logs_multistage=shared_logs_multistage,
            ignored_header_keys=DEFAULT_IGNORED_HEADER_KEYS,
            masks=artifact_masks.load_artifact_masks(
                artifact_masks.default_masks_path(eff_repo_root)
            ),
        )
        precomp_full, na_hist_stage_logs = (
            _compare_shared_logs_top_level_history(
                entry,
                base_dir,
                work_dir,
                staging_dir,
                shared_logs_multistage=shared_logs_multistage,
            )
        )
        not_applicable_stage_logs = sorted(
            {*na_art_stage_logs, *na_hist_stage_logs}
        )
        art_comp = _compare_single_artifact(
            entry, outcome, [case_dir, work_dir], base_dir, eff_repo_root
        )
        record = _case_verdict.evaluate_case_record(
            entry,
            known_gaps,
            outcome,
            root_dir=base_dir,
            enforce_step_counts=True,
            artifact_comparison=art_comp,
            precomputed_full_comparison=precomp_full,
            artifacts_comparison=arts_comp,
            enforce_artifacts=True,
            respect_intervals=True,
        )

    payload = report_json.build_report_payload(
        manifest, [record], known_gaps, numerics_mode="strict"
    )
    payload["spyres_run_check"] = {
        "suite": suite,
        "case": case,
        "max_rss_gb": max_rss_gb,
        "expected_extras": expected_extras,
        "extras_wrapped": resolved.wrapped,
        "shared_logs_multistage": shared_logs_multistage,
        "not_applicable_stage_logs": not_applicable_stage_logs,
        "negative_control": neg_ctrl,
        "run_returncode": proc.returncode,
        "run_record_path": str(rec_path) if rec_path is not None else None,
        "run_record_errors": all_rec_errors,
        "artifacts_ok": arts_comp.ok,
    }
    base_md = report_markdown.render_case_table_markdown(
        manifest,
        [record],
        summary=payload["summary"],
        known_gaps=known_gaps,
        title=f"spyres run Case Check ({suite}/{case})",
    )
    md_text = _render_check_markdown(
        base_md,
        neg_ctrl=neg_ctrl,
        expected_extras=expected_extras,
        run_record_errors=all_rec_errors,
        run_record_path=rec_path,
        not_applicable_stage_logs=not_applicable_stage_logs,
    )
    (out_root / "case_table.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_root / "case_table.md").write_text(md_text, encoding="utf-8")

    ok = _check_overall_ok(
        neg_ctrl=neg_ctrl,
        run_rc=proc.returncode,
        run_record_errors=all_rec_errors,
        record=record,
        arts_comp=arts_comp,
    )
    return 0 if ok else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_spyres_run_case",
        description=(
            "Run one manifest case via `spyres run` and compare outputs "
            "against MESA 26.4.1 references."
        ),
    )
    parser.add_argument(
        "--suite",
        choices=("star", "binary", "astero"),
        required=True,
    )
    parser.add_argument("--case", required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--timeout-sec", type=float, default=None)
    parser.add_argument("--max-rss-gb", type=float, default=None)
    parser.add_argument("--artifacts-ref-dir", type=pathlib.Path, default=None)
    parser.add_argument("--mesa-dir", type=pathlib.Path, default=None)
    parser.add_argument("--repo-root", type=pathlib.Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``check_spyres_run_case.py``."""
    ns = _build_parser().parse_args(argv)
    return run_check(
        ns.suite,
        ns.case,
        ns.out_dir,
        timeout_sec=ns.timeout_sec,
        max_rss_gb=ns.max_rss_gb,
        artifacts_ref_dir=ns.artifacts_ref_dir,
        mesa_dir=ns.mesa_dir,
        repo_root=ns.repo_root,
    )


if __name__ == "__main__":
    raise SystemExit(main())
