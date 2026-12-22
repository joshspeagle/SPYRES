# SPDX-License-Identifier: GPL-3.0-or-later
"""Public ``AsteroExtras`` base class for asteroseismic search Python hooks.

Each method corresponds to one user-facing MESA ``26.4.1`` ``astero`` hook
row in ``benchmarks/migration_map/hooks.toml`` (11 methods covering 13 rows).

Aligned with the frozen ``AsteroCaseHooks`` / ``AsteroExtras`` Rust trait
(``#1833``, ``c197de63c``) and ``spyres-config/1`` intake (``#1827``,
``ca227656d``). Runtime wiring in ``spyres run`` follows in ``#1828``.
"""

from __future__ import annotations

from spyres.extras.types import (
    AfterEvolveResult,
    ControlUpdates,
    FieldReadable,
    HistoryColumn,
    ProfileColumn,
    StarDirective,
)


class AsteroExtras:
    """Base class for user-defined Python asteroseismic search callbacks.

    Subclasses must override :meth:`set_param` and
    :meth:`set_constraint_value` (matching ``PyAsteroCaseHooksAdapter``).
    """

    def set_param(
        self, model: FieldReadable, name: str, val: float
    ) -> ControlUpdates:
        """Map one named search parameter onto control updates.

        Args:
            model: Read-only search/star field view.
            name: Parameter name from ``astero_search_controls``.
            val: Proposed parameter value (parameter-specific units).

        Returns:
            Optional mapping of control updates, or ``None``.

        Raises:
            NotImplementedError: Always, until overridden by a subclass.
        """
        del model
        raise NotImplementedError(
            f"AsteroExtras.set_param must be overridden (got {name}={val!r})"
        )

    def set_constraint_value(
        self, model: FieldReadable, name: str
    ) -> float | str:
        """Evaluate one named spectroscopic or custom search constraint.

        Args:
            model: Read-only star field view.
            name: Constraint name from ``astero_search_controls``.

        Returns:
            Numeric constraint value, or ``"star_get_history_output"`` to
            delegate to standard history-column lookup.

        Raises:
            NotImplementedError: Always, until overridden by a subclass.
        """
        del model
        raise NotImplementedError(
            "AsteroExtras.set_constraint_value must be overridden "
            f"(got {name!r})"
        )

    def extras_controls(self, model: FieldReadable) -> ControlUpdates:
        """Apply control setup before each track in an asteroseismic search."""
        del model
        return None

    def extras_startup(
        self, model: FieldReadable, restart: bool
    ) -> ControlUpdates:
        """Run once at the start of each search track."""
        del model, restart
        return None

    def extras_check_model(self, model: FieldReadable) -> StarDirective:
        """Inspect a trial converged model during a search track."""
        del model
        return None

    def extras_finish_step(self, model: FieldReadable) -> StarDirective:
        """Inspect an accepted step during a search track."""
        del model
        return None

    def extras_after_evolve(self, model: FieldReadable) -> AfterEvolveResult:
        """Run after a search track ends and optionally return termination."""
        del model
        return None

    def extra_history_columns(
        self, model: FieldReadable
    ) -> list[HistoryColumn]:
        """Return custom scalar history columns for each track.

        Combines MESA ``how_many_extra_history_columns`` and
        ``data_for_extra_history_columns``.
        """
        del model
        return []

    def extra_profile_columns(
        self, model: FieldReadable
    ) -> list[ProfileColumn] | None:
        """Return custom per-zone profile columns for each track.

        Combines MESA ``how_many_extra_profile_columns`` and
        ``data_for_extra_profile_columns``.
        """
        del model
        return None

    def other_adipls_mode_info(self, model: FieldReadable) -> object | None:
        """Customize ADIPLS mode information handling (partial, ``#2010``)."""
        del model
        return None

    def other_after_get_chi2(self, model: FieldReadable) -> object | None:
        """Run after total ``chi^2`` evaluation for a search track."""
        del model
        return None
