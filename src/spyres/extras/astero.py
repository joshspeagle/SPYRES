# SPDX-License-Identifier: GPL-3.0-or-later
"""Public ``AsteroExtras`` base class for asteroseismic search Python hooks.

Inherits :class:`~spyres.extras.star.StarExtras` so star lifecycle hooks
(``extras_controls``, ``extras_startup``, ``extras_check_model``,
``extras_finish_step``, ``extras_after_evolve``, ``extra_history_columns``,
``extra_profile_columns``) come from one base class, and defines only the
four astero-specific callbacks (11 mapped methods covering 13 ``astero`` rows
in ``benchmarks/migration_map/hooks.toml``).

Aligned with the frozen ``AsteroCaseHooks`` / ``AsteroExtras`` Rust trait
(``#1833``, ``c197de63c``) and ``spyres-config/1`` intake (``#1827``,
``ca227656d``). Runtime wiring in ``spyres run`` follows in ``#1828``.
"""

from __future__ import annotations

from spyres.extras.star import StarExtras
from spyres.extras.types import ControlUpdates, FieldReadable


class AsteroExtras(StarExtras):
    """Base class for user-defined Python asteroseismic callbacks.

    Inherits all :class:`~spyres.extras.star.StarExtras` hooks for
    single-star runs launched by astero
    (``astero_just_call_my_extras_check_model = .true.``) and adds the
    astero-specific callbacks. Search-mode subclasses must override
    :meth:`set_param` and :meth:`set_constraint_value` (matching
    ``PyAsteroCaseHooksAdapter``).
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

    def other_adipls_mode_info(self, model: FieldReadable) -> object | None:
        """Customize ADIPLS mode information handling (partial, ``#2010``)."""
        del model
        return None

    def other_after_get_chi2(self, model: FieldReadable) -> object | None:
        """Run after total ``chi^2`` evaluation for a search track."""
        del model
        return None
