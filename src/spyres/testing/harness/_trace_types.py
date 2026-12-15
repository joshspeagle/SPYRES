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
        rep: Report dictionary containing a ``stages`` sequence.

    Returns:
        One :class:`StageCounters` entry per stage that ran its evolve loop.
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
    """Return ``counters`` serialized as trace report ``stages`` entries."""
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
            ``"oom_killed"``, ``"diverged"``, or ``"step_overrun"``).
        termination_code: Observed termination code (or empty string on crash).
        steps: Total evolutionary steps completed before exit.
        retries: Total step retries recorded.
        wall_time_sec: Elapsed wall-clock time in seconds (``s``).
        peak_rss_gb: Peak resident memory of the worker in gigabytes (``GB``).
        history_path: Path to the emitted ``history.data`` or
            ``binary_history.data`` file if present on disk, else ``None``.
        error_message: Diagnostic error string when ``status != "ok"``.
        controls_ignored: True when diagnostic bypass continued past
            unsupported controls.
        n_controls_ignored: Number of unsupported controls/sections ignored.
        strict_rejection: Strict error message before a diagnostic rerun.
        iters: Cumulative Newton solver iterations across logged rows.
        mean_iters: Mean Newton solver iterations per logged row.
        track_history_paths: Per-track ``astero`` search histories ordered by
            track number.
        stage_steps: Model number at the end of each completed ``star`` stage.
        stages_total: Total number of ``do_one`` stages in ``rn``.
        stage_reached: 1-based stage index reached, or ``None``.
        star1_final_model_number: Final model number of star 1 in binary runs.
        star1_retries: Retry count of star 1 in binary runs.
        stage_counters: Per-stage counters for ``star`` runs.
        stdout_text: Captured worker standard output, or ``None``.
        numerics_mode: Arithmetic mode (``"strict"`` or ``"fast"``).
        rates_cache_state: Rate-table cache state summary string.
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

    @property
    def final_stage_reached(self) -> bool:
        """Return whether the history reflects the final stage."""
        return self.stages_total <= 1 or self.stage_reached == self.stages_total


def is_unsupported_controls_rejection(message: str) -> bool:
    """Return whether ``message`` is a strict ``#147`` control rejection.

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
        Number of unsupported controls plus unsupported namelist sections.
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
