# SPDX-License-Identifier: GPL-3.0-or-later
"""Run outcome and case verdict record types for the history harness."""

from __future__ import annotations

import dataclasses

from spyres.testing.compare import (
    artifact_compare,
    declared_artifacts,
    history_types,
)
from spyres.testing.compare.history import types as _hist_types
from spyres.testing.harness import (
    _step_gate,
    _trace_types,
    photo_restart,
    testhub_counters,
)
from spyres.testing.harness import stage_steps as stage_steps_mod

MASS_LOSS_AUGMENT_COLUMNS = _trace_types.MASS_LOSS_AUGMENT_COLUMNS
AUGMENT_REFERENCE_COLUMNS = _trace_types.AUGMENT_REFERENCE_COLUMNS
TraceRunOutcome = _trace_types.TraceRunOutcome
is_unsupported_controls_rejection = (
    _trace_types.is_unsupported_controls_rejection
)
count_unsupported_controls = _trace_types.count_unsupported_controls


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
    extras_language: str = ""
    extras_handler: str | None = None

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
