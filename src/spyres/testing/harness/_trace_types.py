# SPDX-License-Identifier: GPL-3.0-or-later
"""Runtime trace outcome and stage counter types for ``spyres trace``."""

from __future__ import annotations

import dataclasses
import pathlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.testing.compare import history_types

VALID_SUITES: tuple[str, ...] = ("star", "binary", "astero")

SHARED_COUNTERS: tuple[str, ...] = (
    "model_number",
    "num_retries",
    "solver_calls_made",
    "solver_iterations",
)

MASS_LOSS_AUGMENT_COLUMNS: tuple[str, ...] = (
    "log_abs_mdot",
    "star_mdot",
    "lg_wind_mdot_1",
    "lg_wind_mdot_2",
)

AUGMENT_REFERENCE_COLUMNS: tuple[str, ...] = (
    MASS_LOSS_AUGMENT_COLUMNS + history_types.ENERGY_ERROR_COLUMNS
)

_UNSUPPORTED_COUNT_RE = re.compile(
    r"unsupported control\(s\) \((\d+)(?: total)?"
)
_UNSUPPORTED_SECTIONS_RE = re.compile(
    r"unsupported upstream namelist section\(s\): ([^;()]+)"
)


@dataclasses.dataclass(frozen=True)
class StageCounters:
    """SPYRES's counters at the end of one stage.

    Attributes:
        inlist: Inlist file the stage ran (the ``do_one`` argument).
        model_number: Model number at the end of the stage.
        num_retries: ``num_retries`` at the end of the stage.
        solver_iterations: Newton iterations of the stage.
        solver_calls_made: Structure-solver calls of the stage, or ``None``
            for an ``RSP`` stage.
    """

    inlist: str
    model_number: int
    num_retries: int
    solver_iterations: int
    solver_calls_made: int | None

    def as_dict(self) -> dict[str, int | None]:
        """Return the counters keyed by their ``testhub.yml`` names."""
        return {name: getattr(self, name) for name in SHARED_COUNTERS}


def counters_from_report(rep: Mapping[str, Any]) -> tuple[StageCounters, ...]:
    """Read the per-stage counters of a ``star`` trace report.

    Args:
        rep: Report of ``trace_star_case`` (``stages[*]``).

    Returns:
        One entry per stage that ran its evolve loop (a stage stopped in
        its setup reports no counters and is skipped).
    """
    out = []
    for st in rep.get("stages", ()):
        if "num_retries" not in st or "model_number" not in st:
            continue
        calls = st.get("total_num_solver_calls")
        out.append(
            StageCounters(
                inlist=str(st.get("inlist_name", "")),
                model_number=int(st["model_number"]),
                num_retries=int(st["num_retries"]),
                solver_iterations=int(st["total_num_solver_iterations"]),
                solver_calls_made=None if calls is None else int(calls),
            )
        )
    return tuple(out)


def counters_to_report(
    counters: Sequence[StageCounters],
) -> list[dict[str, Any]]:
    """Return ``counters`` as the ``stages`` entries of a trace report.

    The trace worker writes them to its result file, which the harness
    reads back with ``counters_from_report({"stages": ...})``.
    """
    return [
        {
            "inlist_name": c.inlist,
            "model_number": c.model_number,
            "num_retries": c.num_retries,
            "total_num_solver_iterations": c.solver_iterations,
            "total_num_solver_calls": c.solver_calls_made,
        }
        for c in counters
    ]


@dataclasses.dataclass(frozen=True)
class TraceRunOutcome:
    """Execution telemetry from a ``star``, ``binary``, or ``astero`` run.

    Attributes:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case: Case directory name.
        status: Execution status (``"ok"``, ``"error"``, ``"timeout"``,
            ``"oom_killed"``, ``"diverged"`` for a case stopped by
            ``--early-stop-on-divergence``, ``#554``, or
            ``"step_overrun"`` for a case stopped by the step cap,
            ``#640``).
        termination_code: Observed termination code (or empty string on crash).
        steps: Total evolutionary steps completed before exit.
        retries: Total step retries recorded.
        wall_time_sec: Elapsed wall-clock time in seconds (``s``).
        peak_rss_gb: Peak resident memory of the worker in gigabytes (``GB``).
        history_path: Path to the emitted ``history.data`` or
            ``binary_history.data`` file if present on disk, else ``None``.
        error_message: Diagnostic error string when ``status != "ok"``.
        controls_ignored: True when the run used the ``#147`` opt-out and
            continued past unsupported controls. Such a run is diagnostic
            only and can never produce a ``pass`` verdict.
        n_controls_ignored: Number of unsupported controls and sections the
            strict run named before stopping (``0`` when unknown).
        strict_rejection: Message of the strict run that stopped on
            unsupported controls, when this outcome is its diagnostic rerun.
        iters: Cumulative Newton solver iterations across logged final-stage
            steps, or ``None`` when ``num_iters`` is unavailable.
        mean_iters: Mean Newton solver iterations per logged final-stage step,
            or ``None`` when ``num_iters`` is unavailable.
        track_history_paths: Per-track ``astero`` search histories
            (``sample_NNNN_history.data``) ordered by track number, the last
            one possibly cut short when the run did not finish (``#430``).
        stage_steps: Model number at the end of each ``star`` stage the run
            completed (empty when not reported), compared with MESA's stage
            by stage (``#554``).
        stages_total: Number of ``do_one`` stages the ``rn`` script runs under
            the harness (``0`` when not a multi-stage ``star`` run).
        stage_reached: 1-based stage the run ended in, or ``None`` when the
            run does not establish it (``stages_total > 1`` only).
        star1_final_model_number: Final model number of star 1 of a binary
            run, when the run report provides it.
        star1_retries: Retry count of star 1 of a binary run, when the run
            report provides it.
        stage_counters: Run counters at the end of each ``star`` stage the
            run completed, for comparison with MESA's ``testhub.yml``
            counters (:mod:`spyres.testing.harness.testhub_counters`).
        stdout_text: The worker's standard output, compared with a declared
            artifact ``stdout_reference`` (``#925``); ``None`` when the run
            did not capture it.
        numerics_mode: Arithmetic mode used for the run (``"strict"`` or
            ``"fast"``). Only ``"strict"`` runs can qualify as ``pass``.
        rates_cache_state: The rate-table cache state the judged run
            started from in its scoped ``SPYRES_RATES_CACHE`` directory
            (``#1656``): ``"warm"`` or ``"warm after pre-warm, N created"``
            (with ``"; M created at runtime"`` when evolution added tables), or
            ``"cold"`` (with ``"; M created at runtime"``); empty when unknown.
        extras_language: Extras runtime language recorded for the run
            (``"rust"``, ``"python"``, ``"none"``, or ``""`` when unknown).
        extras_handler: Handler key executed (for example
            ``"examples_extras::star::rsp_BEP"``), or ``None`` when
            ``extras_language == "none"`` or unknown.
    """

    suite: str
    case: str
    status: str
    termination_code: str
    steps: int
    retries: int
    wall_time_sec: float
    peak_rss_gb: float
    history_path: pathlib.Path | None
    error_message: str = ""
    controls_ignored: bool = False
    n_controls_ignored: int = 0
    strict_rejection: str = ""
    iters: int | None = None
    mean_iters: float | None = None
    track_history_paths: tuple[pathlib.Path, ...] = ()
    stage_steps: tuple[int, ...] = ()
    stages_total: int = 0
    stage_reached: int | None = None
    star1_final_model_number: int | None = None
    star1_retries: int | None = None
    stage_counters: tuple[StageCounters, ...] = ()
    stdout_text: str | None = None
    numerics_mode: str = "unknown"
    rates_cache_state: str = ""
    extras_language: str = ""
    extras_handler: str | None = None

    @property
    def final_stage_reached(self) -> bool:
        """Return whether the history is that of the final stage.

        A multi-stage run that ended earlier, or that does not establish the
        stage it ended in, holds the partial history of another stage, which
        must not be scored against the reference of the final stage.
        """
        return self.stages_total <= 1 or self.stage_reached == self.stages_total


def is_unsupported_controls_rejection(message: str) -> bool:
    """Return whether ``message`` is a strict ``#147`` control rejection.

    Only rejections that the opt-out can continue past qualify. Unknown or
    misspelled controls and sections fail with or without the opt-out.

    Args:
        message: Error text of a failed run.

    Returns:
        True when the run stopped only on unsupported upstream controls or
        namelist sections.
    """
    if "unknown" in message:
        return False
    return bool(
        _UNSUPPORTED_COUNT_RE.search(message)
        or _UNSUPPORTED_SECTIONS_RE.search(message)
    )


def count_unsupported_controls(message: str) -> int:
    """Count the unsupported controls and sections named in ``message``.

    Args:
        message: Error text of a strict ``#147`` control rejection.

    Returns:
        Number of unsupported controls plus unsupported namelist sections in
        the stage inlist that stopped the run (later stages are not scanned).
    """
    total = 0
    m_ctrl = _UNSUPPORTED_COUNT_RE.search(message)
    if m_ctrl is not None:
        total += int(m_ctrl.group(1))
    m_sec = _UNSUPPORTED_SECTIONS_RE.search(message)
    if m_sec is not None:
        total += sum(1 for tok in m_sec.group(1).split(",") if tok.strip())
    return total


def numbered_track_files(
    directory: pathlib.Path,
    pattern: re.Pattern[str],
) -> tuple[pathlib.Path, ...]:
    """List the files of ``directory`` whose names number tracks ``1..N``.

    Args:
        directory: Directory to scan.
        pattern: Regular expression whose first group is the track number.

    Returns:
        Matching files ordered by track number.

    Raises:
        ValueError: If the track numbers are not exactly ``1..N``.
    """
    found: dict[int, pathlib.Path] = {}
    for path in directory.iterdir():
        match = pattern.match(path.name)
        if match is not None and path.is_file():
            found[int(match.group(1))] = path
    numbers = sorted(found)
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError(
            f"{directory.name}: track files are not numbered 1..N: {numbers}"
        )
    return tuple(found[n] for n in numbers)


def format_trace_summary_line(
    *,
    suite: str,
    case: str,
    status: str,
    termination_code: str,
    steps: int,
    retries: int,
    wall_time_sec: float,
    peak_rss_gb: float,
    history_path: pathlib.Path | None,
    mesa_total_steps: int | None = None,
    mesa_total_retries: int | None = None,
) -> str:
    """Format the single-line summary printed by ``spyres trace``.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case: Case label.
        status: Execution status string.
        termination_code: Termination code string (or empty).
        steps: Completed evolutionary steps.
        retries: Completed step retries.
        wall_time_sec: Elapsed wall-clock time in seconds.
        peak_rss_gb: Peak resident memory in gigabytes.
        history_path: Emitted history file path or ``None``.
        mesa_total_steps: Optional MESA total steps across stages.
        mesa_total_retries: Optional MESA total retries across stages.

    Returns:
        Formatted summary line for stdout.
    """
    hist_str = str(history_path) if history_path else "none"
    steps_txt = (
        f"{steps}/{mesa_total_steps}"
        if mesa_total_steps is not None
        else str(steps)
    )
    retries_txt = (
        f"{retries}/{mesa_total_retries}"
        if mesa_total_retries is not None
        else str(retries)
    )
    return (
        f"suite={suite} case={case} status={status} "
        f"term={termination_code or 'none'} steps={steps_txt} "
        f"retries={retries_txt} wall_s={wall_time_sec:.2f} "
        f"peak_rss_gb={peak_rss_gb:.2f} history={hist_str}"
    )
