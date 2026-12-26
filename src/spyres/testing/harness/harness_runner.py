# SPDX-License-Identifier: GPL-3.0-or-later
"""Guarded execution and diagnostic tracing for upstream MESA trajectories."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import json
import logging
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from spyres import _rust
from spyres.data import fetch
from spyres.testing.compare import declared_artifacts
from spyres.testing.harness import (
    _stage_logs_runner,
    _trace_types,
    config_stage,
    photo_restart,
    runner_paths,
)

if TYPE_CHECKING:
    from spyres.testing.harness import early_stop

_LOGGER = logging.getLogger(__name__)

__all__ = [
    "run_case_with_diagnostic",
    "run_photo_restart_case",
    "run_photo_restart_inprocess",
    "run_restart_inprocess",
    "run_trace_inprocess",
    "run_traced_case",
    "run_traced_photo_restart",
    "run_traced_restart",
]


def run_trace_inprocess(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = False,
    write_profiles: bool = False,
    keep_artifacts: bool = False,
    is_logs_dir: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    extras: Any = None,
    via_config: bool = False,
    mesa_dir: str | None = None,
    stage_inlist: str | None = None,
) -> dict[str, Any]:
    """Invoke the compiled Safe Rust tracer directly in the current process.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case_dir: Path to the upstream case directory.
        out_target: Output directory or explicit history file path.
        max_steps: Optional non-negative per-stage step cap.
        skip_optional: Skip optional multi-stage setup stages when True.
        respect_intervals: Honor ``history_interval`` instead of every step.
        write_profiles: Enable writing radial ``profileN.data`` files.
        keep_artifacts: Preserve models, profiles, photos, and declared outputs
            under ``out_target`` when running against a directory target.
        is_logs_dir: Treat ``out_target`` as a root directory when True.
        numerics_mode: Arithmetic mode (``"strict"`` or ``"fast"``; defaults
            to active ``SPYRES_NUMERICS_MODE`` / process mode).
        allow_unsupported_controls: Bypass strict namelist rejection of
            unread, unused, or unimplemented MESA controls when True.
        extras_factory: Optional ``'module:callable'`` specification returning
            test-side extras handlers from ``(suite, case_dir)``.
        extras: Explicit pre-built test-side extras callback object; overrides
            ``extras_factory`` when provided.

    Returns:
        Raw telemetry dictionary returned by ``spyres._rust``.

    Raises:
        ValueError: If ``max_steps < 0``, ``numerics_mode`` is invalid,
            ``suite`` is unknown, or ``"astero"`` extras lack ``set_param``
            or ``set_constraint_value``.
    """
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")
    if stage_inlist is not None:
        stage_inlist = stage_inlist.strip()
        if not stage_inlist:
            raise ValueError("stage_inlist must not be empty")
        if suite != "star":
            raise ValueError("stage_inlist supports only the 'star' suite")
        if not skip_optional:
            raise ValueError(
                "stage_inlist cannot be combined with skip_optional=False"
            )
        if via_config:
            raise ValueError(
                "stage_inlist cannot be combined with via_config=True"
            )
    eff_mode = runner_paths.resolve_effective_numerics_mode(numerics_mode)
    if is_logs_dir:
        out_target.mkdir(parents=True, exist_ok=True)
    else:
        out_target.parent.mkdir(parents=True, exist_ok=True)

    factory: Any = None
    if extras is None and extras_factory:
        factory = runner_paths.load_extras_factory(extras_factory)

    c_str = str(case_dir)
    o_str = str(out_target)
    if suite == "star":
        return _stage_logs_runner.run_star_case_with_stage_logs(
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            keep_artifacts=keep_artifacts,
            is_logs_dir=is_logs_dir,
            numerics_mode=eff_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras=extras,
            extras_resolver=(
                (lambda cdir: factory(suite, cdir))
                if factory is not None
                else None
            ),
            via_config=via_config,
            mesa_dir=mesa_dir,
            extras_handler=extras_factory,
            stage_inlist=stage_inlist,
        )
    resolved_extras = extras
    if resolved_extras is None and factory is not None:
        resolved_extras = factory(suite, case_dir)
    if suite in ("binary", "astero") and keep_artifacts and is_logs_dir:
        return _stage_logs_runner.run_binary_or_astero_preserving_artifacts(
            suite,
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            is_logs_dir=is_logs_dir,
            numerics_mode=eff_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras=resolved_extras,
            via_config=via_config,
            mesa_dir=mesa_dir,
            extras_handler=extras_factory,
        )
    if via_config and suite in ("binary", "astero"):
        return _stage_logs_runner.run_binary_or_astero_via_config(
            suite,
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            is_logs_dir=is_logs_dir,
            numerics_mode=eff_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras=resolved_extras,
            keep_artifacts=False,
            mesa_dir=mesa_dir,
            extras_handler=extras_factory,
        )
    if suite == "binary":
        return dict(
            _rust.trace_binary_case(
                c_str,
                o_str,
                max_steps=max_steps,
                respect_intervals=respect_intervals,
                is_logs_dir=is_logs_dir,
                numerics_mode=eff_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=resolved_extras,
            )
        )
    if suite == "astero":
        return dict(
            _rust.trace_astero_case(
                c_str,
                o_str,
                max_steps_per_stage=max_steps,
                skip_optional=skip_optional,
                respect_intervals=respect_intervals,
                write_profiles=write_profiles,
                is_logs_dir=is_logs_dir,
                numerics_mode=eff_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=resolved_extras,
                save_search_tracks=is_logs_dir,
            )
        )
    raise ValueError(f"unsupported suite {suite!r}")


_RUST_WORKER_BOOTSTRAP = "\n".join(
    [
        "import argparse, json, os, pathlib",
        "from spyres import _rust",
        "from spyres.testing.harness import _stage_logs_runner",
        "p = argparse.ArgumentParser(prog='spyres-trace-worker')",
        "p.add_argument('_tag')",
        "p.add_argument('suite')",
        "p.add_argument('case_dir')",
        "p.add_argument('out_target')",
        "p.add_argument('meta_json')",
        "g = p.add_mutually_exclusive_group(required=True)",
        "g.add_argument('--is-logs-dir', action='store_true')",
        "g.add_argument('--explicit-file', action='store_true')",
        "p.add_argument('--max-steps', type=int, default=None)",
        "p.add_argument('--full-stages', action='store_true')",
        "p.add_argument('--stage-inlist', default=None)",
        "p.add_argument('--respect-intervals', action='store_true')",
        "p.add_argument('--write-profiles', action='store_true')",
        "p.add_argument('--keep-artifacts', action='store_true')",
        "p.add_argument('--numerics-mode', choices=('strict', 'fast'),",
        "               default='strict')",
        "p.add_argument('--allow-unsupported-controls', action='store_true')",
        "p.add_argument('--via-config', action='store_true')",
        "p.add_argument('--mesa-dir', default=None)",
        "ns = p.parse_args()",
        "if ns.max_steps is not None and ns.max_steps < 0:",
        "    raise ValueError(f'max_steps must be >= 0, got {ns.max_steps}')",
        "out = pathlib.Path(ns.out_target)",
        "(out if ns.is_logs_dir else out.parent).mkdir(",
        "    parents=True, exist_ok=True",
        ")",
        "if ns.suite == 'star':",
        "    rep = _stage_logs_runner.run_star_case_with_stage_logs(",
        "        pathlib.Path(ns.case_dir), out,",
        "        max_steps=ns.max_steps,",
        "        skip_optional=not ns.full_stages,",
        "        respect_intervals=ns.respect_intervals,",
        "        write_profiles=ns.write_profiles,",
        "        keep_artifacts=ns.keep_artifacts,",
        "        is_logs_dir=bool(ns.is_logs_dir),",
        "        numerics_mode=ns.numerics_mode,",
        "        allow_unsupported_controls=bool(",
        "            ns.allow_unsupported_controls",
        "        ),",
        "        via_config=bool(ns.via_config),",
        "        mesa_dir=ns.mesa_dir,",
        "        stage_inlist=ns.stage_inlist,",
        "    )",
        "elif (",
        "    ns.suite in ('binary', 'astero')",
        "    and ns.keep_artifacts",
        "    and ns.is_logs_dir",
        "):",
        "    art_fn = (",
        "        _stage_logs_runner",
        "        .run_binary_or_astero_preserving_artifacts",
        "    )",
        "    rep = art_fn(",
        "        ns.suite, pathlib.Path(ns.case_dir), out,",
        "        max_steps=ns.max_steps,",
        "        skip_optional=not ns.full_stages,",
        "        respect_intervals=ns.respect_intervals,",
        "        write_profiles=ns.write_profiles,",
        "        is_logs_dir=True,",
        "        numerics_mode=ns.numerics_mode,",
        "        allow_unsupported_controls=bool(",
        "            ns.allow_unsupported_controls",
        "        ),",
        "        via_config=bool(ns.via_config),",
        "        mesa_dir=ns.mesa_dir,",
        "    )",
        "elif ns.via_config and ns.suite in ('binary', 'astero'):",
        "    rep = _stage_logs_runner.run_binary_or_astero_via_config(",
        "        ns.suite, pathlib.Path(ns.case_dir), out,",
        "        max_steps=ns.max_steps,",
        "        skip_optional=not ns.full_stages,",
        "        respect_intervals=ns.respect_intervals,",
        "        write_profiles=ns.write_profiles,",
        "        is_logs_dir=bool(ns.is_logs_dir),",
        "        numerics_mode=ns.numerics_mode,",
        "        allow_unsupported_controls=bool(",
        "            ns.allow_unsupported_controls",
        "        ),",
        "        keep_artifacts=False,",
        "        mesa_dir=ns.mesa_dir,",
        "    )",
        "elif ns.suite == 'binary':",
        "    rep = dict(_rust.trace_binary_case(",
        "        ns.case_dir, ns.out_target,",
        "        max_steps=ns.max_steps,",
        "        respect_intervals=ns.respect_intervals,",
        "        is_logs_dir=bool(ns.is_logs_dir),",
        "        numerics_mode=ns.numerics_mode,",
        "        allow_unsupported_controls=bool(",
        "            ns.allow_unsupported_controls",
        "        ),",
        "        extras=None,",
        "    ))",
        "elif ns.suite == 'astero':",
        "    rep = dict(_rust.trace_astero_case(",
        "        ns.case_dir, ns.out_target,",
        "        max_steps_per_stage=ns.max_steps,",
        "        skip_optional=not ns.full_stages,",
        "        respect_intervals=ns.respect_intervals,",
        "        write_profiles=ns.write_profiles,",
        "        is_logs_dir=bool(ns.is_logs_dir),",
        "        numerics_mode=ns.numerics_mode,",
        "        allow_unsupported_controls=bool(",
        "            ns.allow_unsupported_controls",
        "        ),",
        "        save_search_tracks=bool(ns.is_logs_dir),",
        "    ))",
        "else:",
        "    raise ValueError(f'unsupported suite {ns.suite!r}')",
        "rss_kb = 0",
        "try:",
        "    txt = pathlib.Path(f'/proc/{os.getpid()}/status').read_text(",
        "        encoding='utf-8'",
        "    )",
        "    for line in txt.splitlines():",
        "        if line.startswith('VmRSS:'):",
        "            parts = line.split()",
        "            if len(parts) >= 2 and parts[1].isdigit():",
        "                rss_kb = int(parts[1])",
        "            break",
        "except OSError:",
        "    pass",
        "payload = {",
        "    'termination_code': rep.get('termination_code', ''),",
        "    'total_steps': int(rep.get('total_steps', 0)),",
        "    'stage_steps': [",
        "        int(st['model_number'])",
        "        for st in rep.get('stages', ())",
        "        if 'model_number' in st",
        "    ],",
        "    'stage_counters': [",
        "        {k: st.get(k) for k in (",
        "            'inlist_name', 'model_number', 'num_retries',",
        "            'total_num_solver_iterations', 'total_num_solver_calls',",
        "        )}",
        "        for st in rep.get('stages', ())",
        "        if 'num_retries' in st",
        "    ],",
        "    'total_retries': int(",
        "        rep.get('total_retries', rep.get('binary_retries', 0))",
        "    ),",
        "    'rss_gb': rss_kb / 1.0e6,",
        "}",
        "for key in ('status', 'error', 'error_message'):",
        "    if rep.get(key) is not None:",
        "        payload[key] = str(rep[key])",
        "for key in ('star1_final_model_number', 'star1_retries'):",
        "    if rep.get(key) is not None:",
        "        payload[key] = int(rep[key])",
        "if isinstance(rep.get('extras'), dict):",
        "    payload['extras'] = rep['extras']",
        "pathlib.Path(ns.meta_json).write_text(",
        "    json.dumps(payload, allow_nan=False), encoding='utf-8'",
        ")",
    ]
)


def _build_worker_env(
    worker_tmp: pathlib.Path,
    numerics_mode: str,
    *,
    rust_only: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    src_root = str(pathlib.Path(__file__).resolve().parents[3])
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{src_root}{os.pathsep}{existing_py}" if existing_py else src_root
    )
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("PYTHONWARNINGS", "ignore::RuntimeWarning:runpy")
    env["SPYRES_NUMERICS_MODE"] = numerics_mode
    if rust_only:
        env["SPYRES_WORKER_RUST_ONLY"] = "1"
    else:
        env.pop("SPYRES_WORKER_RUST_ONLY", None)
    # Data that upstream locates through environment variables (the OP mono
    # data, `star/job/run_star_support.f90:407-417`) comes from the installed
    # on-demand bundles unless the caller already set the variable.
    for var, path in fetch.bundle_environment().items():
        if not env.get(var, "").strip():
            env[var] = path
    tmp_str = str(worker_tmp)
    env["TMPDIR"] = tmp_str
    env["TEMP"] = tmp_str
    env["TMP"] = tmp_str
    return env


def _kill_worker_group(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.kill()
    proc.wait()


def _has_active_extras_handler(
    suite: str,
    case_dir: pathlib.Path,
    extras_factory: str | None,
) -> bool:
    """Return True when ``extras_factory`` resolves to a live handler."""
    if not extras_factory or not extras_factory.strip():
        return False
    try:
        factory = runner_paths.load_extras_factory(extras_factory)
        return factory is not None and factory(suite, case_dir) is not None
    except (AttributeError, ImportError, ValueError):
        # Defer malformed factory diagnostics to the normal worker path.
        return True


def _extract_extras(mapping: Mapping[str, Any]) -> tuple[str, str | None]:
    """Return ``(language, handler)`` from a worker/report ``extras`` block."""
    raw = mapping.get("extras")
    if not isinstance(raw, Mapping):
        return ("", None)
    lang = raw.get("language")
    if not isinstance(lang, str) or not lang:
        return ("", None)
    handler = raw.get("handler")
    return (lang, handler if isinstance(handler, str) else None)


def _run_traced_worker(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    keep_artifacts: bool,
    is_logs_dir: bool,
    numerics_mode: str,
    allow_unsupported_controls: bool,
    extras_factory: str | None,
    timeout_sec: float | None,
    max_rss_gb: float | None,
    t0: float,
    started_ns: int = 0,
    monitor: early_stop.RunMonitor | None = None,
    monitor_interval_sec: float = runner_paths.MONITOR_INTERVAL_SEC,
    step_cap: int | None = None,
    via_config: bool = False,
    mesa_dir: str | None = None,
    stage_inlist: str | None = None,
) -> _trace_types.TraceRunOutcome:
    case_name = case_dir.name
    with tempfile.TemporaryDirectory(prefix="spyres_worker_") as meta_dir:
        meta_root = pathlib.Path(meta_dir)
        worker_tmp = meta_root / "tmp"
        worker_tmp.mkdir(parents=True, exist_ok=True)
        meta_json = meta_root / "result.json"
        stderr_path = meta_root / "stderr.log"
        # The worker's terminal output is kept for cases whose artifact
        # declares a stdout reference (#925), then echoed as before.
        stdout_path = meta_root / "stdout.log"

        use_rust_only = not _has_active_extras_handler(
            suite, case_dir, extras_factory
        )
        if use_rust_only:
            cmd = [
                sys.executable,
                "-c",
                _RUST_WORKER_BOOTSTRAP,
                "_worker",
                suite,
                str(case_dir),
                str(out_target),
                str(meta_json),
                "--is-logs-dir" if is_logs_dir else "--explicit-file",
                "--numerics-mode",
                numerics_mode,
            ]
        else:
            cmd = [
                sys.executable,
                "-m",
                "spyres.testing.harness.cli.trace",
                "_worker",
                suite,
                str(case_dir),
                str(out_target),
                str(meta_json),
                "--is-logs-dir" if is_logs_dir else "--explicit-file",
                "--numerics-mode",
                numerics_mode,
            ]
        if max_steps is not None:
            cmd.extend(["--max-steps", str(max_steps)])
        if not skip_optional:
            cmd.append("--full-stages")
        if stage_inlist is not None:
            cmd.extend(["--stage-inlist", stage_inlist])
        if respect_intervals:
            cmd.append("--respect-intervals")
        if write_profiles:
            cmd.append("--write-profiles")
        if keep_artifacts:
            cmd.append("--keep-artifacts")
        if allow_unsupported_controls:
            cmd.append("--allow-unsupported-controls")
        if via_config:
            cmd.append("--via-config")
        if mesa_dir:
            cmd.extend(["--mesa-dir", mesa_dir])
        if not use_rust_only and extras_factory:
            cmd.extend(["--extras-factory", extras_factory])

        cap_kb = int(max_rss_gb * 1.0e6) if max_rss_gb is not None else None
        peak_kb = 0
        kill_status = ""
        stop_message = ""
        next_poll = t0 + monitor_interval_sec
        worker_env = _build_worker_env(
            worker_tmp, numerics_mode, rust_only=use_rust_only
        )

        with (
            stderr_path.open("w", encoding="utf-8") as err_fh,
            stdout_path.open("w", encoding="utf-8") as out_fh,
            subprocess.Popen(
                cmd,
                stdout=out_fh,
                stderr=err_fh,
                env=worker_env,
                start_new_session=(os.name == "posix"),
            ) as proc,
        ):
            try:
                while proc.poll() is None:
                    peak_kb = max(peak_kb, runner_paths._proc_rss_kb(proc.pid))
                    elapsed = time.monotonic() - t0
                    if timeout_sec is not None and elapsed > timeout_sec:
                        kill_status = "timeout"
                    elif cap_kb is not None and peak_kb > cap_kb:
                        kill_status = "oom_killed"
                    elif (monitor is not None or step_cap is not None) and (
                        time.monotonic() >= next_poll
                    ):
                        next_poll = time.monotonic() + monitor_interval_sec
                        live = runner_paths.locate_written_history(
                            suite, out_target, is_logs_dir
                        )
                        taken = (
                            runner_paths.history_steps(live)
                            if step_cap is not None and live is not None
                            else None
                        )
                        request = (
                            monitor(live)
                            if monitor is not None
                            and live is not None
                            and runner_paths._sole_history(out_target)
                            else None
                        )
                        if (
                            taken is not None
                            and step_cap is not None
                            and (taken > step_cap)
                        ):
                            # The newest history is the stage now running;
                            # its steps are counted from its first row, so
                            # a stage loaded at a high model number is not
                            # credited with earlier models (#640).
                            kill_status = runner_paths.STEP_OVERRUN_STATUS
                            stop_message = (
                                f"step overrun: {taken} steps in the running "
                                f"history passed the step cap {step_cap}"
                            )
                        elif request is not None:
                            kill_status = request.status
                            stop_message = request.message
                    if kill_status:
                        _kill_worker_group(proc)
                        break
                    try:
                        proc.wait(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                _kill_worker_group(proc)
            retcode = proc.returncode

        wall = time.monotonic() - t0
        hist = runner_paths.locate_written_history(
            suite, out_target, is_logs_dir
        )
        hist_rows, hist_retries, hist_iters, hist_mean_iters = (
            runner_paths._extract_run_history_telemetry(hist, suite)
        )
        err_text = stderr_path.read_text(
            encoding="utf-8", errors="replace"
        ).strip()
        stdout_text = stdout_path.read_text(encoding="utf-8", errors="replace")
        if stdout_text:
            sys.stdout.write(stdout_text)
            sys.stdout.flush()
        payload_ok = retcode == 0 and meta_json.is_file() and not kill_status
        payload: dict[str, Any] = (
            json.loads(meta_json.read_text(encoding="utf-8"))
            if payload_ok
            else {}
        )
        n_stages, reached = runner_paths.stage_progress(
            suite,
            case_dir,
            skip_optional,
            started_ns,
            (
                tuple(int(n) for n in payload.get("stage_steps", ()))
                if payload_ok
                else None
            ),
        )

        if kill_status:
            return _trace_types.TraceRunOutcome(
                suite=suite,
                case=case_name,
                status=kill_status,
                termination_code=kill_status,
                steps=hist_rows,
                retries=hist_retries if hist_retries is not None else 0,
                wall_time_sec=wall,
                peak_rss_gb=peak_kb / 1.0e6,
                history_path=hist,
                error_message=(
                    stop_message
                    or (err_text[-400:] if err_text else kill_status)
                ),
                iters=hist_iters,
                mean_iters=hist_mean_iters,
                stages_total=n_stages,
                stage_reached=reached,
                stdout_text=stdout_text,
                numerics_mode=numerics_mode,
            )

        if payload_ok:
            rep_retries = int(payload.get("total_retries", 0))
            if (
                suite == "binary"
                and rep_retries == 0
                and hist_retries is not None
            ):
                rep_retries = hist_retries
            return _trace_types.TraceRunOutcome(
                suite=suite,
                case=case_name,
                status=str(payload.get("status") or "ok"),
                termination_code=str(payload.get("termination_code", "")),
                steps=int(payload.get("total_steps", 0)),
                stage_steps=tuple(
                    int(n) for n in payload.get("stage_steps", ())
                ),
                retries=rep_retries,
                wall_time_sec=wall,
                peak_rss_gb=max(
                    peak_kb / 1.0e6, float(payload.get("rss_gb", 0.0))
                ),
                history_path=hist,
                error_message=str(
                    payload.get("error_message") or payload.get("error") or ""
                ),
                iters=hist_iters,
                mean_iters=hist_mean_iters,
                stages_total=n_stages,
                stage_reached=reached,
                stdout_text=stdout_text,
                star1_final_model_number=runner_paths._opt_int(
                    payload.get("star1_final_model_number")
                ),
                star1_retries=runner_paths._opt_int(
                    payload.get("star1_retries")
                ),
                stage_counters=_trace_types.counters_from_report(
                    {"stages": payload.get("stage_counters", ())}
                ),
                numerics_mode=numerics_mode,
                extras_language=_extract_extras(payload)[0],
                extras_handler=_extract_extras(payload)[1],
            )

        return _trace_types.TraceRunOutcome(
            suite=suite,
            case=case_name,
            status="error",
            termination_code="",
            steps=hist_rows,
            retries=hist_retries if hist_retries is not None else 0,
            wall_time_sec=wall,
            peak_rss_gb=peak_kb / 1.0e6,
            history_path=hist,
            stages_total=n_stages,
            stage_reached=reached,
            stdout_text=stdout_text,
            error_message=(
                _summarize_worker_error(err_text)
                if err_text
                else f"exit={retcode}"
            ),
            n_controls_ignored=(
                _trace_types.count_unsupported_controls(err_text)
                if _trace_types.is_unsupported_controls_rejection(err_text)
                else 0
            ),
            iters=hist_iters,
            mean_iters=hist_mean_iters,
            numerics_mode=numerics_mode,
        )


def run_traced_case(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = False,
    write_profiles: bool = False,
    keep_artifacts: bool = False,
    is_logs_dir: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    timeout_sec: float | None = None,
    max_rss_gb: float | None = None,
    monitor: early_stop.RunMonitor | None = None,
    monitor_interval_sec: float = runner_paths.MONITOR_INTERVAL_SEC,
    step_cap: int | None = None,
    rates_cache: str = "warm",
    via_config: bool = False,
    mesa_dir: str | None = None,
    rust_extras: bool = False,
    rust_extras_bin: str | pathlib.Path | None = None,
    stage_inlist: str | None = None,
) -> _trace_types.TraceRunOutcome:
    """Execute one upstream case with optional wall-time and RSS guards.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case_dir: Path to the upstream case directory.
        out_target: Output directory or explicit history file path.
        max_steps: Optional non-negative per-stage step cap.
        skip_optional: Skip optional setup stages when True.
        respect_intervals: Honor ``history_interval`` instead of every step.
        write_profiles: Enable writing radial ``profileN.data`` files.
        keep_artifacts: Preserve non-history artifacts under ``out_target``.
        is_logs_dir: Treat ``out_target`` as a root directory when True.
        numerics_mode: Arithmetic mode (``"strict"`` or ``"fast"``; defaults
            to active ``SPYRES_NUMERICS_MODE`` / process mode).
        allow_unsupported_controls: Bypass strict namelist rejection of
            unread, unused, or unimplemented MESA controls when True.
        extras_factory: Optional ``'module:callable'`` specification returning
            test-side extras handlers from ``(suite, case_dir)``.
        timeout_sec: Optional wall-clock timeout in seconds (``s``).
        max_rss_gb: Optional resident-memory ceiling in gigabytes (``GB``).
        monitor: Optional polling hook (``early_stop.EarlyStopMonitor``)
            called with the partial history every ``monitor_interval_sec``
            while the case runs. A ``StopRequest`` stops the case with its
            ``status`` (``"timeout"`` for a step bound, ``"diverged"`` for
            an early divergence stop). Used only with a time or memory
            guard.
        monitor_interval_sec: Seconds between polls.
        step_cap: Optional step cap: the case is stopped with status
            ``"step_overrun"`` once the newest history it has written
            records more steps than this (last minus first model number,
            plus one; ``#640``). Polled every
            ``monitor_interval_sec`` and only in a worker process.
        rates_cache: Rate-table cache state to run from (``#1656``).
            ``"warm"`` isolates each run in a fresh scoped
            ``SPYRES_RATES_CACHE`` directory (optionally seeded from an
            explicit directory in ``SPYRES_RATES_CACHE_SEED`` or a non-default
            ``SPYRES_RATES_CACHE``, never the user's persisted cache under
            ``SPYRES_CACHE_DIR``) and pre-warms every net the case names
            (``_case_net_names``) without evolution. ``"cold"`` runs once
            from an empty scoped directory. Neither mode retries on runtime
            table creations or touches the user cache.

    Returns:
        ``TraceRunOutcome`` summarizing execution status, termination, resource
        usage, emitted history path, the rate-table cache state the run
        started from, and (for ``astero``) the per-track search histories.

    Raises:
        ValueError: If ``max_steps < 0``, ``numerics_mode`` is invalid, or
            ``rates_cache`` is neither ``"warm"`` nor ``"cold"``.
    """
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")
    if rates_cache not in ("warm", "cold"):
        raise ValueError(f"rates_cache must be warm or cold, got {rates_cache}")
    if stage_inlist is not None:
        stage_inlist = stage_inlist.strip()
        if not stage_inlist:
            raise ValueError("stage_inlist must not be empty")
        if suite != "star":
            raise ValueError("stage_inlist supports only the 'star' suite")
        if not skip_optional:
            raise ValueError(
                "stage_inlist cannot be combined with skip_optional=False"
            )
        if via_config:
            raise ValueError(
                "stage_inlist cannot be combined with via_config=True"
            )
        if rust_extras:
            raise ValueError(
                "stage_inlist cannot be combined with rust_extras=True"
            )
    eff_mode = runner_paths.resolve_effective_numerics_mode(numerics_mode)

    def once(
        cache_dir: pathlib.Path, report: pathlib.Path
    ) -> _trace_types.TraceRunOutcome:
        runner_paths._clear_stale_history_outputs(out_target, is_logs_dir)
        if keep_artifacts and is_logs_dir:
            runner_paths.clear_stale_artifact_outputs(out_target)
        elif is_logs_dir:
            stale_nets = out_target / "nets"
            if stale_nets.is_dir():
                shutil.rmtree(stale_nets)
            (out_target / ".temp_net").unlink(missing_ok=True)
        with _rates_cache_env(cache_dir, report):
            return _run_traced_case_once(
                suite,
                case_dir,
                out_target,
                max_steps=max_steps,
                skip_optional=skip_optional,
                respect_intervals=respect_intervals,
                write_profiles=write_profiles,
                keep_artifacts=keep_artifacts,
                is_logs_dir=is_logs_dir,
                numerics_mode=eff_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras_factory=extras_factory,
                timeout_sec=timeout_sec,
                max_rss_gb=max_rss_gb,
                monitor=monitor,
                monitor_interval_sec=monitor_interval_sec,
                step_cap=step_cap,
                via_config=via_config,
                mesa_dir=mesa_dir,
                rust_extras=rust_extras,
                rust_extras_bin=rust_extras_bin,
                stage_inlist=stage_inlist,
            )

    seed_dir = _resolve_warm_seed_dir() if rates_cache == "warm" else None
    with tempfile.TemporaryDirectory(prefix="spyres_rates_cache_") as tmp:
        root = pathlib.Path(tmp)
        scoped_cache = root / "cache"
        scoped_cache.mkdir()
        if rates_cache == "warm":
            state = _prewarm_rates_cache(
                case_dir,
                root / "prewarm.jsonl",
                scoped_cache,
                seed_dir=seed_dir,
            )
        else:
            state = "cold"
        outcome = once(scoped_cache, root / "trace.jsonl")
        created = _created_cacheable_tables(root / "trace.jsonl")
        if created > 0:
            state += f"; {created} created at runtime"
    outcome = dataclasses.replace(outcome, rates_cache_state=state)
    if suite != "astero":
        return outcome
    try:
        tracks = runner_paths.locate_track_histories(out_target, is_logs_dir)
    except ValueError as err:
        msg = f"{outcome.error_message}; {err}".strip("; ")
        return dataclasses.replace(outcome, error_message=msg)
    return dataclasses.replace(outcome, track_history_paths=tracks)


_NET_NAME_RE = re.compile(r"""['"]([^'"\s]+\.net)['"]""")


def _case_net_names(case_dir: pathlib.Path) -> list[str]:
    """Nets a case may load, for pre-warming the rates cache (``#1656``).

    Collects every quoted ``*.net`` name in the case's ``inlist*`` files
    (``new_net_name``, ``change_initial_net`` and the like) and in the
    ``net_name`` header line of its saved models (``*.mod``, read by
    ``load_saved_model``), plus ``basic.net``. A name in a commented-out
    line is harmless: it can only add tables.

    Args:
        case_dir: Test-suite case directory.

    Returns:
        Sorted distinct net file names.
    """
    names = {"basic.net"}
    for path in sorted(case_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name.startswith("inlist"):
            text = path.read_text(encoding="utf-8", errors="replace")
        elif path.suffix == ".mod":
            with path.open(encoding="utf-8", errors="replace") as fh:
                text = "".join(itertools.islice(fh, 80))
        else:
            continue
        names.update(_NET_NAME_RE.findall(text))
    return sorted(names)


def _resolve_warm_seed_dir() -> pathlib.Path | None:
    """Return an explicit pre-warm seed directory, never the user cache.

    Honors ``SPYRES_RATES_CACHE_SEED`` first, else an explicit
    ``SPYRES_RATES_CACHE`` directory (for example one restored in CI), provided
    it exists, is not ``"off"``, and does not point at the default user
    persisted cache directory returned by ``star_rates_cache_dir()``.
    """
    persisted = _rust.star_rates_cache_dir()
    persisted_resolved = (
        pathlib.Path(persisted).resolve() if persisted else None
    )
    for var in ("SPYRES_RATES_CACHE_SEED", "SPYRES_RATES_CACHE"):
        raw = os.environ.get(var, "").strip()
        if not raw or raw == "off":
            continue
        candidate = pathlib.Path(raw)
        if not candidate.is_dir():
            continue
        if (
            persisted_resolved is not None
            and candidate.resolve() == persisted_resolved
        ):
            continue
        return candidate
    return None


def _seed_scoped_cache(
    seed_dir: pathlib.Path, scoped_dir: pathlib.Path
) -> None:
    """Populate ``scoped_dir`` from read-only ``*_1.bin`` cache files."""
    for entry in seed_dir.iterdir():
        if not (entry.is_file() and entry.name.endswith("_1.bin")):
            continue
        dst = scoped_dir / entry.name
        if dst.exists():
            continue
        try:
            os.link(entry, dst)
        except OSError:
            shutil.copy2(entry, dst)


def _prewarm_rates_cache(
    case_dir: pathlib.Path,
    report: pathlib.Path,
    cache_dir: pathlib.Path,
    *,
    seed_dir: pathlib.Path | None = None,
) -> str:
    """Fill a scoped rates-cache directory with the case's nets (``#1656``).

    Copies any explicit read-only seed tables from ``seed_dir`` into
    ``cache_dir`` and builds any remaining tables of ``_case_net_names``
    without evolution, leaving the user's persisted cache untouched. A name
    that is not a readable net is skipped.

    Args:
        case_dir: Test-suite case directory (searched for nets first).
        report: Cache report path for the pre-warm.
        cache_dir: Scoped directory bound to ``SPYRES_RATES_CACHE``.
        seed_dir: Optional read-only pre-warmed cache directory.

    Returns:
        The rates-cache state: ``"warm"`` when nothing had to be created,
        else ``"warm after pre-warm, N created"``.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    if seed_dir is not None:
        _seed_scoped_cache(seed_dir, cache_dir)
    created = 0
    with _rates_cache_env(cache_dir, report):
        for name in _case_net_names(case_dir):
            try:
                created += _rust.star_prewarm_rate_tables([name], str(case_dir))
            except RuntimeError:
                continue
    return "warm" if created == 0 else f"warm after pre-warm, {created} created"


@contextlib.contextmanager
def _rates_cache_env(
    cache_dir: pathlib.Path, report: pathlib.Path
) -> Iterator[None]:
    """Point a run at a scoped rate-table cache and cache report (``#1656``).

    Args:
        cache_dir: Explicit cache directory assigned to ``SPYRES_RATES_CACHE``.
        report: Path assigned to ``SPYRES_RATES_CACHE_REPORT``.

    Yields:
        Nothing; the previous values are restored on exit.
    """
    saved = {
        k: os.environ.get(k)
        for k in ("SPYRES_RATES_CACHE", "SPYRES_RATES_CACHE_REPORT")
    }
    os.environ["SPYRES_RATES_CACHE"] = str(cache_dir)
    os.environ["SPYRES_RATES_CACHE_REPORT"] = str(report)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _created_cacheable_tables(report: pathlib.Path) -> int:
    """Count tables a run created that later runs read from the cache.

    Args:
        report: Cache report written through ``SPYRES_RATES_CACHE_REPORT``.

    Returns:
        The number of ``which = 1`` tables created over all ``do_one``
        stages; ``0`` when the run wrote no report.
    """
    if not report.is_file():
        return 0
    total = 0
    for line in report.read_text(encoding="utf-8").splitlines():
        if line.strip():
            total += len(json.loads(line).get("created_cacheable", ()))
    return total


def _run_traced_case_once(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    keep_artifacts: bool,
    is_logs_dir: bool,
    numerics_mode: str,
    allow_unsupported_controls: bool,
    extras_factory: str | None,
    timeout_sec: float | None,
    max_rss_gb: float | None,
    monitor: early_stop.RunMonitor | None = None,
    monitor_interval_sec: float = runner_paths.MONITOR_INTERVAL_SEC,
    step_cap: int | None = None,
    via_config: bool = False,
    mesa_dir: str | None = None,
    rust_extras: bool = False,
    rust_extras_bin: str | pathlib.Path | None = None,
    stage_inlist: str | None = None,
) -> _trace_types.TraceRunOutcome:
    """Run one case once, without the stale-output clearing of the caller."""
    if via_config and rust_extras:
        raise ValueError("via_config and rust_extras cannot be combined")
    if stage_inlist is not None and (
        suite != "star" or not skip_optional or via_config or rust_extras
    ):
        raise ValueError(
            "stage_inlist requires suite='star', skip_optional=True, "
            "via_config=False, and rust_extras=False"
        )
    eff_mode = runner_paths.resolve_effective_numerics_mode(numerics_mode)
    case_name = case_dir.name
    t0 = time.monotonic()
    started_ns = time.time_ns()

    if rust_extras:
        from spyres.testing.harness import rust_extras_runner

        return rust_extras_runner.run_rust_extras_case(
            suite,
            case_dir,
            out_target,
            rust_extras_bin=rust_extras_bin,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            keep_artifacts=keep_artifacts,
            is_logs_dir=is_logs_dir,
            numerics_mode=eff_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            timeout_sec=timeout_sec,
            max_rss_gb=max_rss_gb,
            monitor=monitor,
            monitor_interval_sec=monitor_interval_sec,
            step_cap=step_cap,
        )

    if (
        timeout_sec is not None
        or max_rss_gb is not None
        or step_cap is not None
    ):
        return _run_traced_worker(
            suite,
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            keep_artifacts=keep_artifacts,
            is_logs_dir=is_logs_dir,
            numerics_mode=eff_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras_factory=extras_factory,
            timeout_sec=timeout_sec,
            max_rss_gb=max_rss_gb,
            t0=t0,
            started_ns=started_ns,
            monitor=monitor,
            monitor_interval_sec=monitor_interval_sec,
            step_cap=step_cap,
            via_config=via_config,
            mesa_dir=mesa_dir,
            stage_inlist=stage_inlist,
        )

    # The in-process path does not capture stdout (stdout_text stays None),
    # so a case declaring an artifact stdout_reference is reported
    # `missing` here; `harness run` always takes the worker path (#925).
    try:
        rep = run_trace_inprocess(
            suite,
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            keep_artifacts=keep_artifacts,
            is_logs_dir=is_logs_dir,
            numerics_mode=eff_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras_factory=extras_factory,
            via_config=via_config,
            mesa_dir=mesa_dir,
            stage_inlist=stage_inlist,
        )
        wall = time.monotonic() - t0
        hist = runner_paths.locate_written_history(
            suite, out_target, is_logs_dir
        )
        _, hist_retries, hist_iters, hist_mean_iters = (
            runner_paths._extract_run_history_telemetry(hist, suite)
        )
        n_stages, reached = runner_paths.stage_progress(
            suite,
            case_dir,
            skip_optional,
            started_ns,
            runner_paths.stage_model_numbers(rep) if suite == "star" else None,
        )
        rep_retries = int(
            rep.get("total_retries", rep.get("binary_retries", 0))
        )
        if suite == "binary" and rep_retries == 0 and hist_retries is not None:
            rep_retries = hist_retries
        return _trace_types.TraceRunOutcome(
            suite=suite,
            case=case_name,
            status=str(rep.get("status") or "ok"),
            termination_code=str(rep.get("termination_code", "")),
            steps=int(rep.get("total_steps", 0)),
            stage_steps=runner_paths.stage_model_numbers(rep),
            stages_total=n_stages,
            stage_reached=reached,
            star1_final_model_number=runner_paths._opt_int(
                rep.get("star1_final_model_number")
            ),
            star1_retries=runner_paths._opt_int(rep.get("star1_retries")),
            stage_counters=(
                _trace_types.counters_from_report(rep)
                if suite == "star"
                else ()
            ),
            retries=rep_retries,
            wall_time_sec=wall,
            peak_rss_gb=runner_paths.proc_rss_gb(os.getpid()),
            history_path=hist,
            error_message=str(
                rep.get("error_message") or rep.get("error") or ""
            ),
            iters=hist_iters,
            mean_iters=hist_mean_iters,
            numerics_mode=eff_mode,
            extras_language=_extract_extras(rep)[0],
            extras_handler=_extract_extras(rep)[1],
        )
    except BaseException as err:
        if isinstance(err, (KeyboardInterrupt, SystemExit, GeneratorExit)):
            raise
        wall = time.monotonic() - t0
        hist = runner_paths.locate_written_history(
            suite, out_target, is_logs_dir
        )
        hist_rows, hist_retries, hist_iters, hist_mean_iters = (
            runner_paths._extract_run_history_telemetry(hist, suite)
        )
        n_stages, reached = runner_paths.stage_progress(
            suite, case_dir, skip_optional, started_ns, None
        )
        return _trace_types.TraceRunOutcome(
            suite=suite,
            case=case_name,
            status="error",
            termination_code="",
            steps=hist_rows,
            stages_total=n_stages,
            stage_reached=reached,
            retries=hist_retries if hist_retries is not None else 0,
            wall_time_sec=wall,
            peak_rss_gb=runner_paths.proc_rss_gb(os.getpid()),
            history_path=hist,
            error_message=str(err),
            n_controls_ignored=(
                _trace_types.count_unsupported_controls(str(err))
                if _trace_types.is_unsupported_controls_rejection(str(err))
                else 0
            ),
            iters=hist_iters,
            mean_iters=hist_mean_iters,
            numerics_mode=eff_mode,
        )


def _summarize_worker_error(err_text: str, limit: int = 500) -> str:
    """Return the final error line of a worker's stderr, cut to ``limit``.

    The last non-empty line of a Python traceback is the exception itself,
    which is the part worth keeping. A long line (for example a list of
    unsupported controls) is cut at the end so that its start, which says
    what kind of error it is, survives.

    Args:
        err_text: Full captured stderr of the worker process.
        limit: Maximum number of characters to keep.

    Returns:
        The summarized message, at most ``limit`` characters long.
    """
    lines = [ln for ln in err_text.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1].strip()
    if len(last) > limit:
        return last[: limit - 3] + "..."
    return last


def run_case_with_diagnostic(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = True,
    keep_artifacts: bool = False,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    timeout_sec: float | None = None,
    max_rss_gb: float | None = None,
    monitor: early_stop.RunMonitor | None = None,
    monitor_interval_sec: float = runner_paths.MONITOR_INTERVAL_SEC,
    step_cap: int | None = None,
    deadline: float | None = None,
    rates_cache: str = "warm",
    via_config: bool = False,
    mesa_dir: str | None = None,
    rust_extras: bool = False,
    rust_extras_bin: str | pathlib.Path | None = None,
) -> _trace_types.TraceRunOutcome:
    """Run one case strictly, then diagnostically if strict rejects it.

    The case is first run under strict ``#147`` control validation. If that
    run stops because the inlists set upstream controls ``SPYRES`` does not
    support, the case is run a second time with those controls ignored, so
    the table still reports steps, termination and deviations. The returned
    outcome of such a rerun has ``controls_ignored`` set, which bars it from
    a ``pass`` verdict in ``evaluate_case_record``.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case_dir: Path to the upstream case directory.
        out_target: Output root directory for the run.
        max_steps: Optional non-negative per-stage step cap.
        respect_intervals: Honor ``history_interval`` instead of writing every
            step (default True so strict harness runs match MESA row cadence).
        numerics_mode: Arithmetic mode (``"strict"`` or ``"fast"``).
        allow_unsupported_controls: Skip the strict run and go straight to
            the diagnostic run when True.
        extras_factory: Optional ``'module:callable'`` specification returning
            test-side extras handlers from ``(suite, case_dir)``.
        timeout_sec: Optional wall-clock timeout in seconds (``s``), applied
            to each of the two runs separately.
        max_rss_gb: Optional resident-memory ceiling in gigabytes (``GB``).
        monitor: Optional polling hook applied to each of the two runs (see
            ``run_traced_case``).
        monitor_interval_sec: Seconds between polls.
        step_cap: Optional step cap applied to each of the two runs (see
            ``run_traced_case``).
        deadline: Optional end of the whole harness run (``time.monotonic``
            seconds). The diagnostic rerun gets at most the time left before
            it; when none is left the strict outcome is returned as a
            ``"timeout"`` (inconclusive, ``#640``).
        rates_cache: Rate-table cache state (see ``run_traced_case``).

    Returns:
        The strict ``TraceRunOutcome`` when strict validation accepted the
        inlists (whatever happened afterwards), otherwise the outcome of the
        diagnostic rerun.
    """
    strict_message = ""
    n_ignored = 0
    if not allow_unsupported_controls:
        strict = run_traced_case(
            suite,
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            keep_artifacts=keep_artifacts,
            numerics_mode=numerics_mode,
            allow_unsupported_controls=False,
            extras_factory=extras_factory,
            timeout_sec=timeout_sec,
            max_rss_gb=max_rss_gb,
            monitor=monitor,
            monitor_interval_sec=monitor_interval_sec,
            step_cap=step_cap,
            rates_cache=rates_cache,
            via_config=via_config,
            mesa_dir=mesa_dir,
            rust_extras=rust_extras,
            rust_extras_bin=rust_extras_bin,
        )
        rejected = strict.status == "error" and (
            strict.n_controls_ignored > 0
            or _trace_types.is_unsupported_controls_rejection(
                strict.error_message
            )
        )
        if not rejected:
            return strict
        strict_message = strict.error_message
        n_ignored = (
            strict.n_controls_ignored
            or _trace_types.count_unsupported_controls(strict.error_message)
        )
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0.0:
                return dataclasses.replace(
                    strict,
                    status="timeout",
                    termination_code="timeout",
                    error_message=(
                        "deadline reached before the diagnostic rerun; "
                        + strict.error_message
                    ),
                )
            timeout_sec = (
                left if timeout_sec is None else min(timeout_sec, left)
            )
    diag = run_traced_case(
        suite,
        case_dir,
        out_target,
        max_steps=max_steps,
        skip_optional=skip_optional,
        respect_intervals=respect_intervals,
        keep_artifacts=keep_artifacts,
        numerics_mode=numerics_mode,
        allow_unsupported_controls=True,
        extras_factory=extras_factory,
        timeout_sec=timeout_sec,
        max_rss_gb=max_rss_gb,
        monitor=monitor,
        monitor_interval_sec=monitor_interval_sec,
        step_cap=step_cap,
        rates_cache=rates_cache,
        via_config=via_config,
        mesa_dir=mesa_dir,
        rust_extras=rust_extras,
        rust_extras_bin=rust_extras_bin,
    )
    return dataclasses.replace(
        diag,
        controls_ignored=True,
        n_controls_ignored=n_ignored,
        strict_rejection=strict_message,
    )


def _stage_cold_nets_into_dir(
    cold_nets_dir: pathlib.Path,
    case_dir: pathlib.Path,
) -> None:
    """Copy cold-run net files into ``case_dir/nets``, keeping existing ones."""
    if not cold_nets_dir.is_dir():
        raise FileNotFoundError(
            f"cold_nets_dir {cold_nets_dir} does not exist or is not a "
            "directory"
        )
    dst_nets = case_dir / "nets"
    for entry in sorted(cold_nets_dir.iterdir()):
        if not entry.is_file():
            continue
        dst = dst_nets / entry.name
        if dst.exists():
            continue
        dst_nets.mkdir(parents=True, exist_ok=True)
        shutil.copy2(entry, dst)
        dst.chmod(dst.stat().st_mode | 0o200)


def _last_active_config_stage_name(
    config_path: pathlib.Path,
    *,
    skip_optional: bool,
) -> str | None:
    """Return the final active stage name for multi-stage star configs."""
    parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    raw_stages = parsed.get("stages")
    if not isinstance(raw_stages, list):
        return None
    active = [
        st
        for st in raw_stages
        if isinstance(st, dict)
        and not (bool(st.get("optional", False)) and skip_optional)
    ]
    if len(active) <= 1:
        return None
    raw_name = active[-1].get("name")
    if isinstance(raw_name, str) and raw_name.strip():
        return raw_name.strip()
    return None


def _attach_config_restart_fields(
    rep: dict[str, Any],
    *,
    suite: str,
    photo_path: pathlib.Path,
    out_dir: pathlib.Path,
    target_mod: str,
) -> dict[str, Any]:
    """Attach photo-restart report keys absent from ``run_*_config`` dicts."""
    hdr = photo_restart._read_photo_model_and_time(
        photo_path, binary=(suite == "binary")
    )
    photo_mnum = hdr[0] if hdr is not None else None
    rep["photo_model_number"] = photo_mnum
    saved_mod = (
        out_dir / target_mod
        if target_mod != "skip" and (out_dir / target_mod).is_file()
        else None
    )
    rep["saved_model_path"] = str(saved_mod) if saved_mod is not None else None
    hist_path = runner_paths.locate_written_history(suite, out_dir, True)
    rep["history_path"] = str(hist_path) if hist_path is not None else None
    if suite == "binary":
        stem = (
            photo_path.name[2:]
            if photo_path.name.startswith("b_")
            else photo_path.name
        )
        for idx in (1, 2):
            comp_photo = photo_path.parent / f"{idx}_{stem}"
            comp_hdr = (
                photo_restart._read_photo_model_and_time(
                    comp_photo, binary=False
                )
                if comp_photo.is_file()
                else None
            )
            rep[f"star{idx}_photo_model_number"] = (
                comp_hdr[0] if comp_hdr is not None else photo_mnum
            )
            comp_hist = out_dir / f"LOGS{idx}" / "history.data"
            rep[f"star{idx}_history_path"] = (
                str(comp_hist) if comp_hist.is_file() else None
            )
    return rep


def run_photo_restart_inprocess(
    suite: str,
    case_dir: pathlib.Path,
    photo_path: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = True,
    write_profiles: bool = False,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    extras: Any = None,
    final_model: str | None = None,
    cold_nets_dir: pathlib.Path | None = None,
    via_config: bool = False,
    mesa_dir: str | None = None,
) -> dict[str, Any]:
    """Invoke photo restart directly or via ``run_{star,binary}_config``."""
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")
    eff_mode = runner_paths.resolve_effective_numerics_mode(numerics_mode)
    runner_paths._clear_stale_history_outputs(out_dir, True)
    target_mod = (
        final_model.strip()
        if isinstance(final_model, str) and final_model.strip()
        else "final.mod"
    )
    if target_mod != "skip":
        (out_dir / target_mod).unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_extras = extras
    if resolved_extras is None and extras_factory:
        factory = runner_paths.load_extras_factory(extras_factory)
        if factory is not None:
            resolved_extras = factory(suite, case_dir)
    cold_nets_arg = str(cold_nets_dir) if cold_nets_dir is not None else None

    if via_config:
        if suite not in ("star", "binary"):
            raise ValueError(
                f"photo restart is not supported for suite {suite!r}"
            )
        extras_handler = (
            extras_factory
            or (
                f"{type(resolved_extras).__module__}:"
                f"{type(resolved_extras).__qualname__}"
            )
            if resolved_extras is not None
            else None
        )
        with tempfile.TemporaryDirectory(prefix="spyres_pre_cfg_") as tmp_dir:
            tmp_root = pathlib.Path(tmp_dir)
            cfg_dir = tmp_root / "cfg"
            if cold_nets_dir is not None:
                run_case_dir = _stage_logs_runner._stage_case_tree(
                    case_dir, tmp_root / "case_stage"
                )
                _stage_cold_nets_into_dir(cold_nets_dir, run_case_dir)
            else:
                run_case_dir = case_dir
            staged = config_stage.stage_case_config(
                run_case_dir,
                cfg_dir,
                suite=suite,
                mesa_dir=mesa_dir,
                inputs_base_dir=run_case_dir,
                skip_optional=skip_optional,
                allow_unsupported_controls=allow_unsupported_controls,
                extras_active=resolved_extras is not None,
                extras_handler=extras_handler,
            )
            rust_mod: Any = _rust
            if suite == "star":
                restart_stage = _last_active_config_stage_name(
                    staged.config_path, skip_optional=skip_optional
                )
                rep = dict(
                    rust_mod.run_star_config(
                        str(staged.config_path),
                        str(out_dir),
                        max_steps_per_stage=max_steps,
                        skip_optional=skip_optional,
                        respect_intervals=respect_intervals,
                        write_profiles=write_profiles,
                        numerics_mode=eff_mode,
                        allow_unsupported_controls=allow_unsupported_controls,
                        inputs_base_dir=str(staged.inputs_base_dir),
                        restart_photo=str(photo_path),
                        restart_stage=restart_stage,
                        extras=resolved_extras,
                    )
                )
            else:
                rep = dict(
                    rust_mod.run_binary_config(
                        str(staged.config_path),
                        str(out_dir),
                        max_steps=max_steps,
                        respect_intervals=respect_intervals,
                        numerics_mode=eff_mode,
                        allow_unsupported_controls=allow_unsupported_controls,
                        inputs_base_dir=str(staged.inputs_base_dir),
                        restart_photo=str(photo_path),
                        extras=resolved_extras,
                    )
                )
        return _attach_config_restart_fields(
            rep,
            suite=suite,
            photo_path=photo_path,
            out_dir=out_dir,
            target_mod=target_mod,
        )

    if suite == "star":
        return dict(
            _rust.trace_star_photo_restart(
                str(case_dir),
                str(photo_path),
                str(out_dir),
                max_steps=max_steps,
                skip_optional=skip_optional,
                respect_intervals=respect_intervals,
                write_profiles=write_profiles,
                numerics_mode=eff_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=resolved_extras,
                final_model=final_model,
                cold_nets_dir=cold_nets_arg,
            )
        )
    if suite == "binary":
        return dict(
            _rust.trace_binary_photo_restart(
                str(case_dir),
                str(photo_path),
                str(out_dir),
                max_steps=max_steps,
                respect_intervals=respect_intervals,
                numerics_mode=eff_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=resolved_extras,
                final_model=final_model,
                cold_nets_dir=cold_nets_arg,
            )
        )
    raise ValueError(f"photo restart is not supported for suite {suite!r}")


def _dir_has_artifacts(root: pathlib.Path) -> bool:
    if not root.is_dir():
        return False
    if (root / "PROVENANCE.json").is_file() or (root / "runs").is_dir():
        return True
    return any((root / s).is_dir() for s in _trace_types.VALID_SUITES)


def _invoke_photo_restart_worker(
    suite: str,
    case_dir: pathlib.Path,
    photo_path: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    max_steps: int | None,
    respect_intervals: bool,
    eff_mode: str,
    allow_unsupported_controls: bool,
    extras_factory: str | None,
    timeout_sec: float | None,
    max_rss_gb: float | None,
    final_model: str | None,
    cold_nets_dir: pathlib.Path | None = None,
    skip_optional: bool = True,
    write_profiles: bool = False,
    via_config: bool = False,
    mesa_dir: str | None = None,
) -> tuple[dict[str, Any], float, str, str]:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="spyres_pre_worker_") as meta_dir:
        meta_root = pathlib.Path(meta_dir)
        worker_tmp = meta_root / "tmp"
        worker_tmp.mkdir(parents=True, exist_ok=True)
        meta_json = meta_root / "result.json"
        stderr_path = meta_root / "stderr.log"
        stdout_path = meta_root / "stdout.log"

        cmd = [
            sys.executable,
            "-m",
            "spyres.testing.harness.harness_runner",
            "--photo-restart-worker",
            suite,
            str(case_dir),
            str(photo_path),
            str(out_dir),
            str(meta_json),
            "--numerics-mode",
            eff_mode,
        ]
        if max_steps is not None:
            cmd.extend(["--max-steps", str(max_steps)])
        if not skip_optional:
            cmd.append("--full-stages")
        if respect_intervals:
            cmd.append("--respect-intervals")
        if write_profiles:
            cmd.append("--write-profiles")
        if allow_unsupported_controls:
            cmd.append("--allow-unsupported-controls")
        if extras_factory:
            cmd.extend(["--extras-factory", extras_factory])
        if final_model:
            cmd.extend(["--final-model", final_model])
        if cold_nets_dir is not None:
            cmd.extend(["--cold-nets-dir", str(cold_nets_dir)])
        if via_config:
            cmd.append("--via-config")
        if mesa_dir:
            cmd.extend(["--mesa-dir", mesa_dir])

        cap_kb = int(max_rss_gb * 1.0e6) if max_rss_gb is not None else None
        kill_status = ""
        worker_env = _build_worker_env(
            worker_tmp,
            eff_mode,
            rust_only=not _has_active_extras_handler(
                suite, case_dir, extras_factory
            ),
        )
        with (
            stderr_path.open("w", encoding="utf-8") as err_fh,
            stdout_path.open("w", encoding="utf-8") as out_fh,
            subprocess.Popen(
                cmd,
                stdout=out_fh,
                stderr=err_fh,
                env=worker_env,
                start_new_session=(os.name == "posix"),
            ) as proc,
        ):
            try:
                while proc.poll() is None:
                    rss_kb = runner_paths._proc_rss_kb(proc.pid)
                    elapsed = time.monotonic() - t0
                    if timeout_sec is not None and elapsed > timeout_sec:
                        kill_status = "timeout"
                    elif cap_kb is not None and rss_kb > cap_kb:
                        kill_status = "oom_killed"
                    if kill_status:
                        _kill_worker_group(proc)
                        break
                    try:
                        proc.wait(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                _kill_worker_group(proc)
            retcode = proc.returncode

        wall = time.monotonic() - t0
        if kill_status:
            return {}, wall, kill_status, ""
        if not meta_json.is_file():
            err_text = stderr_path.read_text(encoding="utf-8", errors="replace")
            detail = _summarize_worker_error(err_text) or f"exit={retcode}"
            return {}, wall, "", detail
        payload = json.loads(meta_json.read_text(encoding="utf-8"))
        return payload, wall, "", ""


def run_photo_restart_case(
    suite: str,
    case_dir: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    directive: photo_restart.RestartDirective | None,
    ref_roots: list[pathlib.Path],
    full_history_path: pathlib.Path | None,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    timeout_sec: float | None = None,
    max_rss_gb: float | None = None,
    reference_status: str = "",
    required_termination: str = "",
    expected_stage_final_model: int | None = None,
    artifacts_comparison: declared_artifacts.CaseArtifactsComparison | None = (
        None
    ),
    base_dir: pathlib.Path | None = None,
    cold_nets_dir: pathlib.Path | None = None,
    via_config: bool = False,
    mesa_dir: str | None = None,
) -> photo_restart.RestartCheck:
    """Resolve the MESA photo, run a guarded restart, and compare outputs."""

    def _finish(chk: photo_restart.RestartCheck) -> photo_restart.RestartCheck:
        level = logging.INFO if chk.status == "pass" else logging.WARNING
        _LOGGER.log(
            level,
            "%s",
            photo_restart.format_photo_restart_log_line(
                suite, case_dir.name, chk
            ),
        )
        return chk

    if reference_status == "no_reference_yet":
        return _finish(
            photo_restart.RestartCheck(
                "no reference yet",
                photo=directive.photo if directive else "",
                reason="case has no MESA 26.4.1 reference yet",
            )
        )
    if directive is None:
        return _finish(
            photo_restart.RestartCheck(
                "unknown", reason="case not in do1_test_source"
            )
        )

    ref_map = declared_artifacts.discover_reference_artifacts(
        suite, case_dir.name, ref_roots
    )
    has_mf_dir = declared_artifacts.has_reference_manifest(
        suite, case_dir.name, ref_roots
    )
    has_ref_entry = bool(ref_map) or has_mf_dir
    bundle_active = any(_dir_has_artifacts(r) for r in ref_roots)
    no_art_ref = (
        artifacts_comparison is not None
        and artifacts_comparison.status == "no_reference"
    )

    if not has_ref_entry and (bundle_active or no_art_ref):
        return _finish(
            photo_restart.RestartCheck(
                "no reference yet",
                photo=directive.photo,
                reason=(
                    f"no reference artifacts found for {suite}/{case_dir.name}"
                ),
            )
        )
    if not directive.restarts:
        return _finish(
            photo_restart.RestartCheck(
                "not restarted upstream", photo=directive.photo
            )
        )
    if suite not in ("star", "binary"):
        return _finish(
            photo_restart.RestartCheck(
                "unsupported",
                photo=directive.photo,
                reason=f"photo restart runner does not support suite {suite!r}",
            )
        )

    photo_dir, full_model, ref_err = photo_restart.resolve_restart_references(
        suite, case_dir.name, directive, ref_roots, full_history_path
    )
    if ref_err or photo_dir is None or full_model is None:
        if not has_ref_entry:
            return _finish(
                photo_restart.RestartCheck(
                    "no reference yet",
                    photo=directive.photo,
                    reason=ref_err or "no reference artifacts found",
                )
            )
        return _finish(
            photo_restart.RestartCheck(
                "fail",
                photo=directive.photo,
                reason=ref_err or "missing MESA reference artifacts",
            )
        )
    assert full_history_path is not None

    has_mf_photo, mf_photo = photo_restart.load_manifest_restart_photo(
        suite, case_dir.name, ref_roots
    )
    selection = photo_restart.select_restart_photo(
        directive,
        photo_dir,
        binary=(suite == "binary"),
        full_history_path=full_history_path,
        full_model_path=full_model,
        manifest_photo=mf_photo,
        has_manifest_photo=has_mf_photo,
        case_label=f"{suite}/{case_dir.name}",
    )
    sel_meta = selection.to_metadata_dict()
    if selection.is_fallback or selection.photo is None:
        return _finish(
            photo_restart.RestartCheck(
                "fail",
                photo="",
                photo_source=selection.selection_rule,
                photo_selection_meta=sel_meta,
                reason=selection.failure_reason,
                required_termination=required_termination,
            )
        )

    photo_name = selection.photo
    hdr_mnum = selection.model_number
    photo_source = selection.selection_rule

    cold_net_err = photo_restart.verify_cold_run_nets(
        ref_map,
        cold_nets_dir,
        has_ref_manifest=has_mf_dir,
        artifacts_comparison=artifacts_comparison,
    )
    if cold_net_err:
        return _finish(
            photo_restart.RestartCheck(
                "fail",
                photo=photo_name,
                photo_source=photo_source,
                photo_selection_meta=sel_meta,
                reason=cold_net_err,
                photo_model_number=hdr_mnum,
                required_termination=required_termination,
                artifact_verified=False,
            )
        )

    is_binary = suite == "binary"
    photo_path = (
        photo_dir / f"b_{photo_name}" if is_binary else photo_dir / photo_name
    )
    photo_dir_rel = photo_dir.name
    if is_binary:
        photo_relpaths = [f"{photo_dir_rel}/b_{photo_name}"]
        for idx in ("1", "2"):
            if (photo_dir / f"{idx}_{photo_name}").is_file():
                photo_relpaths.append(f"{photo_dir_rel}/{idx}_{photo_name}")
    else:
        photo_relpaths = [f"{photo_dir_rel}/{photo_name}"]
    art_err = photo_restart.verify_restart_photo_artifact(
        photo_relpaths,
        artifacts_comparison,
        ref_map=ref_map,
        cold_nets_dir=cold_nets_dir,
        check_cold_nets=True,
        has_ref_manifest=has_mf_dir,
    )

    eff_mode = runner_paths.resolve_effective_numerics_mode(numerics_mode)
    target_final_model = (
        directive.final_model
        if directive.final_model not in ("", "skip")
        else None
    )
    controls_ignored = bool(allow_unsupported_controls)
    n_controls_ignored = 0
    strict_rejection = ""

    payload, total_wall, kill_status, worker_err = _invoke_photo_restart_worker(
        suite,
        case_dir,
        photo_path,
        out_dir,
        max_steps=max_steps,
        respect_intervals=respect_intervals,
        eff_mode=eff_mode,
        allow_unsupported_controls=controls_ignored,
        extras_factory=extras_factory,
        timeout_sec=timeout_sec,
        max_rss_gb=max_rss_gb,
        final_model=target_final_model,
        cold_nets_dir=cold_nets_dir,
        via_config=via_config,
        mesa_dir=mesa_dir,
    )
    strict_err = str(payload.get("error") or worker_err or "")
    if (
        not controls_ignored
        and not kill_status
        and strict_err
        and _trace_types.is_unsupported_controls_rejection(strict_err)
    ):
        strict_rejection = strict_err
        n_controls_ignored = _trace_types.count_unsupported_controls(strict_err)
        controls_ignored = True
        payload, diag_wall, kill_status, worker_err = (
            _invoke_photo_restart_worker(
                suite,
                case_dir,
                photo_path,
                out_dir,
                max_steps=max_steps,
                respect_intervals=respect_intervals,
                eff_mode=eff_mode,
                allow_unsupported_controls=True,
                extras_factory=extras_factory,
                timeout_sec=timeout_sec,
                max_rss_gb=max_rss_gb,
                final_model=target_final_model,
                cold_nets_dir=cold_nets_dir,
                via_config=via_config,
                mesa_dir=mesa_dir,
            )
        )
        total_wall += diag_wall

    diag_status = (
        f"diagnostic ({n_controls_ignored} controls ignored)"
        if n_controls_ignored > 0
        else "diagnostic (controls ignored)"
    )

    def _fail_status() -> str:
        return diag_status if controls_ignored else "fail"

    if kill_status:
        return _finish(
            photo_restart.RestartCheck(
                _fail_status(),
                photo=photo_name,
                photo_source=photo_source,
                photo_selection_meta=sel_meta,
                reason=f"restart worker {kill_status} after {total_wall:.1f}s",
                elapsed_sec=total_wall,
                photo_model_number=hdr_mnum,
                controls_ignored=controls_ignored,
                n_controls_ignored=n_controls_ignored,
                strict_rejection=strict_rejection,
                required_termination=required_termination,
                artifact_verified=(art_err == ""),
            )
        )
    if worker_err or payload.get("error"):
        err_detail = str(payload.get("error") or worker_err)
        return _finish(
            photo_restart.RestartCheck(
                _fail_status(),
                photo=photo_name,
                photo_source=photo_source,
                photo_selection_meta=sel_meta,
                reason=err_detail,
                elapsed_sec=total_wall,
                photo_model_number=hdr_mnum,
                controls_ignored=controls_ignored,
                n_controls_ignored=n_controls_ignored,
                strict_rejection=strict_rejection,
                required_termination=required_termination,
                artifact_verified=(art_err == ""),
            )
        )

    obs_term = str(payload.get("termination_code") or "")
    steps_taken = (
        int(payload["total_steps"])
        if payload.get("total_steps") is not None
        else None
    )
    photo_mnum = int(payload.get("photo_model_number") or hdr_mnum or 0)
    expected_steps = (
        expected_stage_final_model - photo_mnum
        if expected_stage_final_model is not None and max_steps is None
        else None
    )
    from spyres.testing.harness import case_manifest

    term_ok = (
        case_manifest.termination_matches(required_termination, obs_term)
        if required_termination and max_steps is None
        else True
    )
    steps_ok = (
        steps_taken == expected_steps
        if expected_steps is not None and steps_taken is not None
        else True
    )

    if not payload.get("passed", False):
        return _finish(
            photo_restart.RestartCheck(
                _fail_status(),
                photo=photo_name,
                photo_source=photo_source,
                photo_selection_meta=sel_meta,
                reason=(
                    f"restarted run did not terminate cleanly "
                    f"({obs_term or 'failed'})"
                ),
                elapsed_sec=total_wall,
                photo_model_number=photo_mnum,
                controls_ignored=controls_ignored,
                n_controls_ignored=n_controls_ignored,
                strict_rejection=strict_rejection,
                observed_termination=obs_term,
                required_termination=required_termination,
                termination_matches=False if required_termination else None,
                steps_taken=steps_taken,
                expected_steps=expected_steps,
                artifact_verified=(art_err == ""),
            )
        )

    raw_mod = payload.get("saved_model_path")
    raw_hist = payload.get("history_path")
    if not raw_mod or not raw_hist:
        return _finish(
            photo_restart.RestartCheck(
                _fail_status(),
                photo=photo_name,
                photo_source=photo_source,
                photo_selection_meta=sel_meta,
                reason="restarted run missing saved_model_path or history_path",
                elapsed_sec=total_wall,
                photo_model_number=photo_mnum,
                controls_ignored=controls_ignored,
                n_controls_ignored=n_controls_ignored,
                strict_rejection=strict_rejection,
                observed_termination=obs_term,
                required_termination=required_termination,
                termination_matches=(term_ok if required_termination else None),
                steps_taken=steps_taken,
                expected_steps=expected_steps,
                artifact_verified=(art_err == ""),
            )
        )
    restart_mod = pathlib.Path(str(raw_mod))
    restart_hist = pathlib.Path(str(raw_hist))
    if not restart_hist.is_file():
        return _finish(
            photo_restart.RestartCheck(
                _fail_status(),
                photo=photo_name,
                photo_source=photo_source,
                photo_selection_meta=sel_meta,
                reason=f"restarted history {restart_hist} was not written",
                elapsed_sec=total_wall,
                photo_model_number=photo_mnum,
                controls_ignored=controls_ignored,
                n_controls_ignored=n_controls_ignored,
                strict_rejection=strict_rejection,
                observed_termination=obs_term,
                required_termination=required_termination,
                termination_matches=(term_ok if required_termination else None),
                steps_taken=steps_taken,
                expected_steps=expected_steps,
                artifact_verified=(art_err == ""),
            )
        )

    component_histories: list[
        tuple[str, pathlib.Path, pathlib.Path | None, int | None]
    ] = []
    missing_comp_notes: list[str] = []
    if is_binary:
        from spyres.testing.harness import _reference_paths

        comp_refs = _reference_paths.resolve_binary_component_reference_paths(
            case_dir.name, root_dir=base_dir
        )
        if not comp_refs:
            missing_comp_notes.append(
                "no binary component LOGS1/LOGS2 reference histories found "
                f"for binary/{case_dir.name}"
            )
        else:
            for cname, key_prefix in (("LOGS1", "star1"), ("LOGS2", "star2")):
                raw_ch = payload.get(f"{key_prefix}_history_path")
                if raw_ch and pathlib.Path(str(raw_ch)).is_file():
                    if cname not in comp_refs:
                        missing_comp_notes.append(
                            f"missing binary component {cname} reference "
                            f"history for binary/{case_dir.name}"
                        )
        for cname, ref_cpath in sorted(comp_refs.items()):
            key_prefix = "star1" if cname == "LOGS1" else "star2"
            raw_ch = payload.get(f"{key_prefix}_history_path")
            raw_cm = payload.get(f"{key_prefix}_photo_model_number")
            run_cpath = pathlib.Path(str(raw_ch)) if raw_ch else None
            c_mnum = int(raw_cm) if raw_cm is not None else photo_mnum
            component_histories.append((cname, ref_cpath, run_cpath, c_mnum))

    cmp = photo_restart.compare_restart(
        full_model,
        restart_mod,
        full_history_path,
        restart_hist,
        photo_mnum,
        component_histories=component_histories,
    )
    notes: list[str] = []
    if not term_ok:
        notes.append(
            f"restarted termination {obs_term!r} != {required_termination!r}"
        )
    if not steps_ok:
        end_mnum = photo_mnum + (steps_taken or 0)
        notes.append(
            f"restarted stage took {steps_taken} steps (final model "
            f"{end_mnum}), expected {expected_steps} "
            f"(MESA final model {expected_stage_final_model})"
        )
    if cmp.status != "pass" and cmp.reason:
        notes.append(cmp.reason)
    if art_err:
        notes.append(art_err)
    notes.extend(missing_comp_notes)

    if controls_ignored:
        final_status = diag_status
        reason = (
            "; ".join(notes)
            if notes
            else f"strict controls rejected ({n_controls_ignored} ignored)"
        )
    elif notes:
        final_status = "fail"
        reason = "; ".join(notes)
    else:
        final_status = "pass"
        reason = ""

    return _finish(
        photo_restart.RestartCheck(
            status=final_status,
            photo=photo_name,
            photo_source=photo_source,
            photo_selection_meta=sel_meta,
            reason=reason,
            elapsed_sec=total_wall,
            photo_model_number=photo_mnum,
            remaining_rows=cmp.remaining_rows,
            controls_ignored=controls_ignored,
            n_controls_ignored=n_controls_ignored,
            strict_rejection=strict_rejection,
            observed_termination=obs_term,
            required_termination=required_termination,
            termination_matches=(term_ok if required_termination else None),
            steps_taken=steps_taken,
            expected_steps=expected_steps,
            artifact_verified=(art_err == ""),
            component_rows=cmp.component_rows,
        )
    )


def run_traced_photo_restart(
    suite: str,
    case_dir: pathlib.Path,
    photo_path: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = True,
    write_profiles: bool = False,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    timeout_sec: float | None = None,
    max_rss_gb: float | None = None,
    final_model: str | None = None,
    rates_cache: str = "warm",
    cold_nets_dir: pathlib.Path | None = None,
) -> _trace_types.TraceRunOutcome:
    """Execute one traced photo restart with optional runtime guards.

    Args:
        suite: Suite name (``"star"`` or ``"binary"``).
        case_dir: Path to the user or test-suite case directory.
        photo_path: Path to the MESA/SPYRES photo file to restart from.
        out_dir: Output root directory for restarted logs and saved model.
        max_steps: Optional non-negative step cap.
        skip_optional: Skip optional earlier ``./rn`` setup stages when True.
        respect_intervals: Honor ``history_interval`` instead of every step.
        write_profiles: Enable radial ``profileN.data`` output (``star``).
        numerics_mode: Arithmetic mode (``"strict"`` or ``"fast"``).
        allow_unsupported_controls: Opt out of strict unsupported controls.
        extras_factory: Optional ``'module:callable'`` case extras hook spec.
        timeout_sec: Optional wall-clock timeout in seconds (``s``).
        max_rss_gb: Optional resident-memory ceiling in gigabytes (``GB``).
        final_model: Optional saved model filename overriding ``output_mod``.
        rates_cache: Rate-table cache state (``"warm"`` or ``"cold"``).
        cold_nets_dir: Optional cold-generated ``nets/`` directory.

    Returns:
        :class:`~spyres.testing.harness._trace_types.TraceRunOutcome` with
        the restarted execution and emitted logs.

    Raises:
        ValueError: If ``suite`` is invalid, ``max_steps < 0``, or
            ``rates_cache`` is neither ``"warm"`` nor ``"cold"``.
    """
    if suite not in ("star", "binary"):
        raise ValueError(f"photo restart is not supported for suite {suite!r}")
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")
    if rates_cache not in ("warm", "cold"):
        raise ValueError(f"rates_cache must be warm or cold, got {rates_cache}")
    eff_mode = runner_paths.resolve_effective_numerics_mode(numerics_mode)

    def once(
        cache_dir: pathlib.Path, report: pathlib.Path
    ) -> _trace_types.TraceRunOutcome:
        case_name = case_dir.name
        t0 = time.monotonic()
        with _rates_cache_env(cache_dir, report):
            if timeout_sec is not None or max_rss_gb is not None:
                payload, wall, kill_status, worker_err = (
                    _invoke_photo_restart_worker(
                        suite,
                        case_dir,
                        photo_path,
                        out_dir,
                        max_steps=max_steps,
                        respect_intervals=respect_intervals,
                        eff_mode=eff_mode,
                        allow_unsupported_controls=allow_unsupported_controls,
                        extras_factory=extras_factory,
                        timeout_sec=timeout_sec,
                        max_rss_gb=max_rss_gb,
                        final_model=final_model,
                        cold_nets_dir=cold_nets_dir,
                        skip_optional=skip_optional,
                        write_profiles=write_profiles,
                    )
                )
                hist = (
                    pathlib.Path(str(payload["history_path"]))
                    if payload.get("history_path")
                    else runner_paths.locate_written_history(
                        suite, out_dir, True
                    )
                )
                hist_rows, hist_retries, hist_iters, hist_mean_iters = (
                    runner_paths._extract_run_history_telemetry(hist, suite)
                )
                if kill_status:
                    return _trace_types.TraceRunOutcome(
                        suite=suite,
                        case=case_name,
                        status=kill_status,
                        termination_code=kill_status,
                        steps=hist_rows,
                        retries=hist_retries or 0,
                        wall_time_sec=wall,
                        peak_rss_gb=runner_paths.proc_rss_gb(os.getpid()),
                        history_path=hist,
                        error_message=kill_status,
                        iters=hist_iters,
                        mean_iters=hist_mean_iters,
                        numerics_mode=eff_mode,
                    )
                err_msg = str(payload.get("error") or worker_err or "")
                passed = bool(payload.get("passed", False))
                status = (
                    str(payload.get("status") or ("ok" if passed else "error"))
                    if not err_msg
                    else "error"
                )
                if not passed and status == "ok":
                    status = "error"
                rep_retries = int(payload.get("total_retries", 0))
                if (
                    suite == "binary"
                    and rep_retries == 0
                    and hist_retries is not None
                ):
                    rep_retries = hist_retries
                return _trace_types.TraceRunOutcome(
                    suite=suite,
                    case=case_name,
                    status=status,
                    termination_code=str(payload.get("termination_code", "")),
                    steps=int(payload.get("total_steps", hist_rows)),
                    retries=rep_retries,
                    wall_time_sec=wall,
                    peak_rss_gb=max(
                        runner_paths.proc_rss_gb(os.getpid()),
                        float(payload.get("rss_gb", 0.0)),
                    ),
                    history_path=hist,
                    error_message=err_msg,
                    n_controls_ignored=(
                        _trace_types.count_unsupported_controls(err_msg)
                        if _trace_types.is_unsupported_controls_rejection(
                            err_msg
                        )
                        else 0
                    ),
                    iters=hist_iters,
                    mean_iters=hist_mean_iters,
                    numerics_mode=eff_mode,
                )

            try:
                rep = run_photo_restart_inprocess(
                    suite,
                    case_dir,
                    photo_path,
                    out_dir,
                    max_steps=max_steps,
                    skip_optional=skip_optional,
                    respect_intervals=respect_intervals,
                    write_profiles=write_profiles,
                    numerics_mode=eff_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    extras_factory=extras_factory,
                    final_model=final_model,
                    cold_nets_dir=cold_nets_dir,
                )
                wall = time.monotonic() - t0
                hist = (
                    pathlib.Path(str(rep["history_path"]))
                    if rep.get("history_path")
                    else runner_paths.locate_written_history(
                        suite, out_dir, True
                    )
                )
                _, hist_retries, hist_iters, hist_mean_iters = (
                    runner_paths._extract_run_history_telemetry(hist, suite)
                )
                passed = bool(rep.get("passed", False))
                rep_retries = int(
                    rep.get("total_retries", rep.get("binary_retries", 0))
                )
                if (
                    suite == "binary"
                    and rep_retries == 0
                    and hist_retries is not None
                ):
                    rep_retries = hist_retries
                err_msg = str(
                    rep.get("error_message") or rep.get("error") or ""
                )
                status = (
                    str(rep.get("status") or ("ok" if passed else "error"))
                    if not err_msg
                    else "error"
                )
                if not passed and status == "ok":
                    status = "error"
                return _trace_types.TraceRunOutcome(
                    suite=suite,
                    case=case_name,
                    status=status,
                    termination_code=str(rep.get("termination_code", "")),
                    steps=int(rep.get("total_steps", 0)),
                    retries=rep_retries,
                    wall_time_sec=wall,
                    peak_rss_gb=runner_paths.proc_rss_gb(os.getpid()),
                    history_path=hist,
                    error_message=err_msg,
                    iters=hist_iters,
                    mean_iters=hist_mean_iters,
                    numerics_mode=eff_mode,
                )
            except BaseException as err:
                if isinstance(
                    err, (KeyboardInterrupt, SystemExit, GeneratorExit)
                ):
                    raise
                wall = time.monotonic() - t0
                hist = runner_paths.locate_written_history(suite, out_dir, True)
                hist_rows, hist_retries, hist_iters, hist_mean_iters = (
                    runner_paths._extract_run_history_telemetry(hist, suite)
                )
                return _trace_types.TraceRunOutcome(
                    suite=suite,
                    case=case_name,
                    status="error",
                    termination_code="",
                    steps=hist_rows,
                    retries=hist_retries or 0,
                    wall_time_sec=wall,
                    peak_rss_gb=runner_paths.proc_rss_gb(os.getpid()),
                    history_path=hist,
                    error_message=str(err),
                    n_controls_ignored=(
                        _trace_types.count_unsupported_controls(str(err))
                        if _trace_types.is_unsupported_controls_rejection(
                            str(err)
                        )
                        else 0
                    ),
                    iters=hist_iters,
                    mean_iters=hist_mean_iters,
                    numerics_mode=eff_mode,
                )

    seed_dir = _resolve_warm_seed_dir() if rates_cache == "warm" else None
    with tempfile.TemporaryDirectory(prefix="spyres_rates_cache_") as tmp:
        root = pathlib.Path(tmp)
        scoped_cache = root / "cache"
        scoped_cache.mkdir()
        if rates_cache == "warm":
            state = _prewarm_rates_cache(
                case_dir,
                root / "prewarm.jsonl",
                scoped_cache,
                seed_dir=seed_dir,
            )
        else:
            state = "cold"
        outcome = once(scoped_cache, root / "trace.jsonl")
        created = _created_cacheable_tables(root / "trace.jsonl")
        if created > 0:
            state += f"; {created} created at runtime"
    return dataclasses.replace(outcome, rates_cache_state=state)


def run_restart_inprocess(
    suite: str,
    case_dir: pathlib.Path,
    photo_path: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    restart_stage: str | None = None,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = True,
    write_profiles: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    extras: Any = None,
) -> dict[str, Any]:
    """Invoke ``trace_{star,binary}_restart`` preserving existing ``LOGS/``."""
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")
    eff_mode = runner_paths.resolve_effective_numerics_mode(numerics_mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_extras = extras
    if resolved_extras is None and extras_factory:
        factory = runner_paths.load_extras_factory(extras_factory)
        if factory is not None:
            resolved_extras = factory(suite, case_dir)
    if suite == "star":
        return dict(
            _rust.trace_star_restart(
                str(case_dir),
                str(photo_path),
                str(out_dir),
                max_steps=max_steps,
                skip_optional=skip_optional,
                respect_intervals=respect_intervals,
                write_profiles=write_profiles,
                numerics_mode=eff_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=resolved_extras,
                restart_stage=restart_stage,
            )
        )
    if suite == "binary":
        return dict(
            _rust.trace_binary_restart(
                str(case_dir),
                str(photo_path),
                str(out_dir),
                max_steps=max_steps,
                respect_intervals=respect_intervals,
                numerics_mode=eff_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=resolved_extras,
            )
        )
    raise ValueError(f"./re restart is not supported for suite {suite!r}")


def run_traced_restart(
    suite: str,
    case_dir: pathlib.Path,
    photo_path: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    restart_stage: str | None = None,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = True,
    write_profiles: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    rates_cache: str = "warm",
) -> _trace_types.TraceRunOutcome:
    """Execute one ``./re`` restart preserving and appending to ``LOGS/``."""
    if suite not in ("star", "binary"):
        raise ValueError(f"./re restart is not supported for suite {suite!r}")
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}")
    if rates_cache not in ("warm", "cold"):
        raise ValueError(f"rates_cache must be warm or cold, got {rates_cache}")
    eff_mode = runner_paths.resolve_effective_numerics_mode(numerics_mode)
    case_name = case_dir.name
    seed_dir = _resolve_warm_seed_dir() if rates_cache == "warm" else None
    with tempfile.TemporaryDirectory(prefix="spyres_rates_cache_") as tmp:
        root = pathlib.Path(tmp)
        scoped_cache = root / "cache"
        scoped_cache.mkdir()
        if rates_cache == "warm":
            state = _prewarm_rates_cache(
                case_dir,
                root / "prewarm.jsonl",
                scoped_cache,
                seed_dir=seed_dir,
            )
        else:
            state = "cold"
        t0 = time.monotonic()
        with _rates_cache_env(scoped_cache, root / "trace.jsonl"):
            try:
                rep = run_restart_inprocess(
                    suite,
                    case_dir,
                    photo_path,
                    out_dir,
                    restart_stage=restart_stage,
                    max_steps=max_steps,
                    skip_optional=skip_optional,
                    respect_intervals=respect_intervals,
                    write_profiles=write_profiles,
                    numerics_mode=eff_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    extras_factory=extras_factory,
                )
                wall = time.monotonic() - t0
                hist = (
                    pathlib.Path(str(rep["history_path"]))
                    if rep.get("history_path")
                    else runner_paths.locate_written_history(
                        suite, out_dir, True
                    )
                )
                _, hist_retries, hist_iters, hist_mean_iters = (
                    runner_paths._extract_run_history_telemetry(hist, suite)
                )
                passed = bool(rep.get("passed", False))
                term = str(rep.get("termination_code", ""))
                capped_ok = max_steps is not None and term in (
                    "max_steps_cap",
                    "MaxStepsCap",
                )
                rep_retries = int(
                    rep.get("total_retries", rep.get("binary_retries", 0))
                )
                if (
                    suite == "binary"
                    and rep_retries == 0
                    and hist_retries is not None
                ):
                    rep_retries = hist_retries
                err_msg = str(
                    rep.get("error_message") or rep.get("error") or ""
                )
                status = (
                    str(
                        rep.get("status")
                        or ("ok" if (passed or capped_ok) else "error")
                    )
                    if not err_msg
                    else "error"
                )
                if not (passed or capped_ok) and status == "ok":
                    status = "error"
                outcome = _trace_types.TraceRunOutcome(
                    suite=suite,
                    case=case_name,
                    status=status,
                    termination_code=term,
                    steps=int(rep.get("total_steps", 0)),
                    retries=rep_retries,
                    wall_time_sec=wall,
                    peak_rss_gb=runner_paths.proc_rss_gb(os.getpid()),
                    history_path=hist,
                    error_message=err_msg,
                    iters=hist_iters,
                    mean_iters=hist_mean_iters,
                    numerics_mode=eff_mode,
                )
            except BaseException as err:
                if isinstance(
                    err, (KeyboardInterrupt, SystemExit, GeneratorExit)
                ):
                    raise
                wall = time.monotonic() - t0
                hist = runner_paths.locate_written_history(suite, out_dir, True)
                hist_rows, hist_retries, hist_iters, hist_mean_iters = (
                    runner_paths._extract_run_history_telemetry(hist, suite)
                )
                outcome = _trace_types.TraceRunOutcome(
                    suite=suite,
                    case=case_name,
                    status="error",
                    termination_code="",
                    steps=hist_rows,
                    retries=hist_retries or 0,
                    wall_time_sec=wall,
                    peak_rss_gb=runner_paths.proc_rss_gb(os.getpid()),
                    history_path=hist,
                    error_message=str(err),
                    n_controls_ignored=(
                        _trace_types.count_unsupported_controls(str(err))
                        if _trace_types.is_unsupported_controls_rejection(
                            str(err)
                        )
                        else 0
                    ),
                    iters=hist_iters,
                    mean_iters=hist_mean_iters,
                    numerics_mode=eff_mode,
                )
        created = _created_cacheable_tables(root / "trace.jsonl")
        if created > 0:
            state += f"; {created} created at runtime"
    return dataclasses.replace(outcome, rates_cache_state=state)


def _photo_restart_worker_main(argv: list[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="spyres-photo-restart-worker")
    p.add_argument("--photo-restart-worker", action="store_true")
    p.add_argument("suite", choices=("star", "binary"))
    p.add_argument("case_dir")
    p.add_argument("photo_path")
    p.add_argument("out_dir")
    p.add_argument("meta_json")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--full-stages", action="store_true")
    p.add_argument("--respect-intervals", action="store_true")
    p.add_argument("--write-profiles", action="store_true")
    p.add_argument("--numerics-mode", default="strict")
    p.add_argument("--allow-unsupported-controls", action="store_true")
    p.add_argument("--extras-factory", default=None)
    p.add_argument("--final-model", default=None)
    p.add_argument("--cold-nets-dir", default=None)
    p.add_argument("--via-config", action="store_true")
    p.add_argument("--mesa-dir", default=None)
    ns = p.parse_args(argv)
    try:
        rep = run_photo_restart_inprocess(
            ns.suite,
            pathlib.Path(ns.case_dir),
            pathlib.Path(ns.photo_path),
            pathlib.Path(ns.out_dir),
            max_steps=ns.max_steps,
            skip_optional=not ns.full_stages,
            respect_intervals=ns.respect_intervals,
            write_profiles=ns.write_profiles,
            numerics_mode=ns.numerics_mode,
            allow_unsupported_controls=bool(ns.allow_unsupported_controls),
            extras_factory=ns.extras_factory,
            final_model=ns.final_model,
            cold_nets_dir=(
                pathlib.Path(ns.cold_nets_dir) if ns.cold_nets_dir else None
            ),
            via_config=bool(ns.via_config),
            mesa_dir=ns.mesa_dir,
        )
        payload: dict[str, Any] = {
            "passed": bool(rep.get("passed", False)),
            "status": str(rep.get("status") or "ok"),
            "termination_code": str(rep.get("termination_code", "")),
            "total_steps": int(rep.get("total_steps", 0)),
            "total_retries": int(
                rep.get("total_retries", rep.get("binary_retries", 0))
            ),
            "rss_gb": runner_paths.proc_rss_gb(os.getpid()),
            "photo_model_number": rep.get("photo_model_number"),
            "saved_model_path": rep.get("saved_model_path"),
            "history_path": rep.get("history_path"),
            "star1_photo_model_number": rep.get("star1_photo_model_number"),
            "star2_photo_model_number": rep.get("star2_photo_model_number"),
            "star1_history_path": rep.get("star1_history_path"),
            "star2_history_path": rep.get("star2_history_path"),
        }
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
            raise
        payload = {"passed": False, "error": str(exc)}
    pathlib.Path(ns.meta_json).write_text(
        json.dumps(payload, allow_nan=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_photo_restart_worker_main(sys.argv[1:]))
