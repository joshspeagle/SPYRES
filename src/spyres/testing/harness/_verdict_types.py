# SPDX-License-Identifier: GPL-3.0-or-later
"""Run outcome and case verdict record types for the history harness."""

from __future__ import annotations

import dataclasses
import pathlib
import re

from spyres.testing.compare import (
    artifact_compare,
    declared_artifacts,
    history_types,
)
from spyres.testing.compare.history import types as _hist_types
from spyres.testing.harness import _step_gate, photo_restart, testhub_counters
from spyres.testing.harness import stage_steps as stage_steps_mod

MASS_LOSS_AUGMENT_COLUMNS: tuple[str, ...] = (
    "log_abs_mdot",
    "star_mdot",
    "lg_wind_mdot_1",
    "lg_wind_mdot_2",
)


AUGMENT_REFERENCE_COLUMNS: tuple[str, ...] = (
    MASS_LOSS_AUGMENT_COLUMNS + history_types.ENERGY_ERROR_COLUMNS
)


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
    stage_counters: tuple[testhub_counters.StageCounters, ...] = ()
    stdout_text: str | None = None
    numerics_mode: str = "unknown"
    rates_cache_state: str = ""

    @property
    def final_stage_reached(self) -> bool:
        """Return whether the history is that of the final stage.

        A multi-stage run that ended earlier, or that does not establish the
        stage it ended in, holds the partial history of another stage, which
        must not be scored against the reference of the final stage.
        """
        return self.stages_total <= 1 or self.stage_reached == self.stages_total


_UNSUPPORTED_COUNT_RE = re.compile(
    r"unsupported control\(s\) \((\d+)(?: total)?"
)


_UNSUPPORTED_SECTIONS_RE = re.compile(
    r"unsupported upstream namelist section\(s\): ([^;()]+)"
)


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


@dataclasses.dataclass(frozen=True)
class CaseHarnessRecord:
    """Manifest, execution, and trajectory-comparison record for one case."""

    suite: str
    case: str
    reference_status: str
    reference_path: str
    required_termination: str
    verdict: str
    executed: bool
    run_status: str
    observed_termination: str
    termination_matches: bool
    steps: int
    retries: int
    wall_time_sec: float
    peak_rss_gb: float
    known_gap_issue: str
    known_gap_reason: str
    comparison: history_types.HistoryComparison | None
    error_message: str = ""
    is_undeclared_failure: bool = False
    is_stale_known_gap: bool = False
    controls_ignored: bool = False
    n_controls_ignored: int = 0
    strict_rejection: str = ""
    extras_unported_issue: str = ""
    component_comparisons: dict[str, history_types.HistoryComparison] = (
        dataclasses.field(default_factory=dict)
    )
    has_component_error: bool = False
    iters: int | None = None
    mean_iters: float | None = None
    mesa_steps: int | None = None
    final_stage_steps: int | None = None
    mesa_retries: int | None = None
    mesa_total_steps: int | None = None
    mesa_total_retries: int | None = None
    mesa_iters: int | None = None
    mesa_mean_iters: float | None = None
    mesa_iters_rows: int = 0
    stage_steps: tuple[int, ...] = ()
    mesa_stage_steps: tuple[int, ...] = ()
    stages_total: int = 0
    stage_reached: int | None = None
    star1_final_model_number: int | None = None
    artifact_comparison: artifact_compare.ArtifactComparison | None = None
    stage_counters: tuple[testhub_counters.StageCounters, ...] = ()
    photo_restart: photo_restart.RestartCheck | None = None
    # Effective resident-memory ceiling (GB) the case ran with; None when
    # unknown (a record rebuilt from a report or a normalized baseline).
    max_rss_gb: float | None = None
    full_comparison: _hist_types.FullHistoryComparison | None = None
    artifacts_comparison: declared_artifacts.CaseArtifactsComparison | None = (
        None
    )
    numerics_mode: str = "unknown"
    rates_cache_state: str = ""

    @property
    def artifacts_byte_identical(self) -> bool | None:
        """Return declared artifact byte-identity verdict when measured."""
        if self.artifacts_comparison is None:
            return None
        if self.artifacts_comparison.status == "no_reference":
            return (
                False if self.artifacts_comparison.total_run_files > 0 else None
            )
        return bool(
            self.artifacts_comparison.status == "ok"
            and self.artifacts_comparison.byte_identical
        )

    @property
    def bit_identical(self) -> bool | None:
        """Return bit-identity verdict when measured, else ``None``."""
        if (
            not self.executed
            or self.numerics_mode != "strict"
            or self.reference_status == "no_reference_yet"
            or self.verdict == "unmeasured (pre-strict)"
        ):
            return None
        if self.reference_status == "mesa_26_4_1_artifact":
            if self.artifact_comparison is None:
                return None
            return bool(
                self.artifact_comparison.ok
                and self.artifact_comparison.byte_identical
            )
        if self.full_comparison is None:
            return None
        return bool(
            self.full_comparison.bit_identical
            and all(
                p.reference_kind != "thinned_track"
                for p in self.full_comparison.parts
            )
        )

    @property
    def first_diff(self) -> _hist_types.FirstDiff | None:
        """Return the earliest full-history mismatch, if measured."""
        if self.full_comparison is None:
            return None
        return self.full_comparison.first_diff

    @property
    def is_tolerance_pass(self) -> bool:
        """Return whether the record is a non-identical tolerance pass."""
        return self.verdict.startswith("tolerance pass")

    @property
    def stage_counter_pairs(
        self,
    ) -> tuple[testhub_counters.StageCounterPair, ...]:
        """Return each stage's counters with MESA's ``testhub.yml`` block."""
        if not self.stage_counters:
            return ()
        lines = _step_gate._mesa_testhub_table().get(
            (self.suite, self.case), ()
        )
        return testhub_counters.pair_stages(self.stage_counters, lines)

    @property
    def stage_step_deltas(self) -> tuple[stage_steps_mod.StageDelta, ...]:
        """Return the aligned per-stage step counts of the run and MESA."""
        return stage_steps_mod.stage_deltas(
            self.stage_steps, self.mesa_stage_steps
        )

    @property
    def step_count_differs(self) -> bool:
        """Return whether any aligned stage ends at another model than MESA.

        A run that reports fewer stages than MESA, or that was cut short
        (status other than ``ok``), is not compared.
        """
        return self.run_status == "ok" and bool(
            _step_gate.first_step_difference(
                self.stage_steps, self.mesa_stage_steps
            )
        )

    @property
    def is_within_tolerances(self) -> bool:
        """Return whether primary and component comparisons meet tolerances."""
        return (
            self.comparison is not None
            and self.comparison.within_final_tolerances
            and self.comparison.within_track_tolerances
            and not self.has_component_error
            and all(
                comp.within_final_tolerances and comp.within_track_tolerances
                for comp in self.component_comparisons.values()
            )
        )

    @property
    def is_diagnostic(self) -> bool:
        """Return whether the run did not do what upstream's case does.

        A run is diagnostic when it continued past unsupported controls
        (``#147``), ran without its upstream extras logic
        (``extras_status = "unported"``, ``#148``), or ran outside
        ``strict`` numerics mode (``#143``). A diagnostic run is
        never counted as strict and never passes.
        """
        return (
            self.controls_ignored
            or bool(self.extras_unported_issue)
            or (self.executed and self.numerics_mode != "strict")
        )

    @property
    def run_mode(self) -> str:
        """Label of how the reported run was made.

        Returns:
            ``"-"`` when the case was not run, ``"strict"`` for a run that
            passed strict control validation and executed its upstream
            extras logic, and otherwise ``"diagnostic (...)"`` naming each
            reason: ``"N controls ignored"`` for a rerun that continued past
            unsupported controls and ``"extras unported: #NNN"`` for a case
            whose upstream extras logic SPYRES does not execute.
        """
        if not self.executed:
            return "-"
        reasons: list[str] = []
        if self.numerics_mode != "strict":
            reasons.append(f"numerics_mode={self.numerics_mode}")
        if self.controls_ignored:
            reasons.append(
                f"{self.n_controls_ignored} controls ignored"
                if self.n_controls_ignored > 0
                else "controls ignored"
            )
        if self.extras_unported_issue:
            reasons.append(f"extras unported: {self.extras_unported_issue}")
        if not reasons:
            return "strict"
        return f"diagnostic ({'; '.join(reasons)})"
