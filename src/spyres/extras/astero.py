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

import math
from typing import Any

from spyres.extras.star import StarExtras
from spyres.extras.types import ControlUpdates, FieldReadable

STAR_GET_HISTORY_OUTPUT = "star_get_history_output"
_CONVECTIVE_MIXING = 1


def _require(model: FieldReadable, key: str) -> Any:
    """Return ``model.get(key)`` or raise ``KeyError`` when missing."""
    val = model.get(key)
    if val is None:
        raise KeyError(f"missing required astero snapshot field {key!r}")
    return val


def _exp10(val: float) -> float:
    """Evaluate ``10**val`` via ``spyres._rust.exp10`` when built."""
    try:
        from spyres import _rust
    except ImportError:
        return math.pow(10.0, val)
    return float(_rust.exp10(val))


def _log10(val: float) -> float:
    """Evaluate ``log10(val)`` via ``spyres._rust.log10`` when built."""
    try:
        from spyres import _rust
    except ImportError:
        return math.log10(val)
    return float(_rust.log10(val))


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


class DefaultAsteroWorkExtras(AsteroExtras):
    """Default ``set_param`` and ``set_constraint_value`` for stock
    ``astero/work`` runs (``#2088``).

    Ports MESA ``26.4.1`` ``astero/work/src/run_star_extras.f90:58-182`` so
    ``spyres run`` executes stock ``astero/work`` configurations without
    requiring a user-supplied Python handler. Uses ``spyres._rust.exp10`` and
    ``spyres._rust.log10`` when the compiled extension is available, falling
    back to Python's ``math.pow`` and ``math.log10`` in pure-Python unit
    tests.
    """

    def set_param(
        self, model: FieldReadable, name: str, val: float
    ) -> ControlUpdates:
        """Map one stock ``astero/work`` search parameter to control updates.

        Args:
            model: Read-only snapshot holding ``astero_def`` controls and
                current ``job.initial_*`` values.
            name: Parameter name from ``astero_search_controls``.
            val: Proposed parameter value (parameter-specific units).

        Returns:
            Dictionary of control assignments to apply before evolving.

        Raises:
            KeyError: If a snapshot field needed for ``name`` is absent.
            ValueError: If ``name`` is not handled by stock ``astero/work``.
        """
        upd: dict[str, Any] = {}
        if name == "initial_mass":
            upd["new_mass"] = val
            upd["relax_initial_mass"] = True
            upd["initial_mass"] = val
        elif name == "initial_Y":
            he3 = float(_require(model, "Y_frac_he3")) * val
            upd["initial_he3"] = he3
            upd["initial_he4"] = val - he3
            upd["set_uniform_initial_composition"] = True
        elif name == "initial_FeH":
            z_div_x = float(_require(model, "Z_div_X_solar")) * _exp10(val)
            if bool(_require(model, "Y_depends_on_Z")):
                dydz = float(_require(model, "dYdZ"))
                y0 = float(_require(model, "Y0"))
                c_val = 1.0 + z_div_x * (1.0 + dydz)
                x_val = (1.0 - y0) / c_val
                y_val = (y0 + z_div_x * (dydz + y0)) / c_val
                he3 = float(_require(model, "Y_frac_he3")) * y_val
                upd["initial_he3"] = he3
                upd["initial_he4"] = y_val - he3
            else:
                y_val = float(_require(model, "initial_he3")) / float(
                    _require(model, "Y_frac_he3")
                )
                x_val = (1.0 - y_val) / (1.0 + z_div_x)
            upd["initial_h1"] = x_val
            upd["initial_h2"] = 0.0
            upd["set_uniform_initial_composition"] = True
        elif name == "alpha":
            upd["mixing_length_alpha"] = val
        elif name == "f_ov":
            if val > 0.0:
                upd["overshoot_scheme(1)"] = "exponential"
                upd["overshoot_zone_type(1)"] = "any"
                upd["overshoot_zone_loc(1)"] = "any"
                upd["overshoot_bdy_loc(1)"] = "any"
                upd["overshoot_f(1)"] = val
                upd["overshoot_f0(1)"] = (
                    float(_require(model, "f0_ov_div_f_ov")) * val
                )
            else:
                upd["overshoot_scheme(1)"] = ""
                upd["overshoot_zone_type(1)"] = ""
                upd["overshoot_zone_loc(1)"] = ""
                upd["overshoot_bdy_loc(1)"] = ""
                upd["overshoot_f(1)"] = 0.0
                upd["overshoot_f0(1)"] = 0.0
        else:
            raise ValueError(f"invalid name in set_param {name}")
        return upd

    def set_constraint_value(
        self, model: FieldReadable, name: str
    ) -> float | str:
        """Evaluate one stock ``astero/work`` search constraint.

        Args:
            model: Read-only snapshot holding surface composition,
                ``mixing_type``, ``r``, ``Rsun``, and ``Z_div_X_solar``.
            name: Constraint name from ``astero_search_controls``.

        Returns:
            Computed constraint value, or ``"star_get_history_output"`` for
            standard history-column fallback.

        Raises:
            KeyError: If a required snapshot field is absent.
            ValueError: For ``"Rcz"`` when no convective-zone base lies between
                ``0.25`` and ``0.9`` solar radii (``#169``).
        """
        x_surf = max(float(_require(model, "surface_h1")), 1.0e-10)
        y_surf = float(_require(model, "surface_he3")) + float(
            _require(model, "surface_he4")
        )
        z_surf = max(1.0e-99, min(1.0, 1.0 - x_surf - y_surf))
        if name == "M_H":
            return _log10(
                z_surf / x_surf / float(_require(model, "Z_div_X_solar"))
            )
        if name == "surface_Z_div_X":
            return z_surf / x_surf
        if name == "surface_He":
            return y_surf
        if name == "Rcz":
            mixing_type = _require(model, "mixing_type")
            radii = _require(model, "r")
            rsun = float(_require(model, "Rsun"))
            for i in range(len(radii) - 1):
                if (
                    int(mixing_type[i + 1]) != _CONVECTIVE_MIXING
                    and int(mixing_type[i]) == _CONVECTIVE_MIXING
                    and float(radii[i + 1]) > 0.25 * rsun
                    and float(radii[i]) < 0.9 * rsun
                ):
                    return float(radii[i]) / rsun
            raise ValueError(
                "set_constraint_value('Rcz'): no convective-zone base between "
                "0.25 and 0.9 Rsun, so upstream leaves val unset "
                "(astero/work/src/run_star_extras.f90:96-105; #169)"
            )
        return STAR_GET_HISTORY_OUTPUT
