# SPDX-License-Identifier: GPL-3.0-or-later
r"""Upstream massive-star `alpha_mlt_routine`, core-collapse infall, split-burn,
and pre-CCSN envelope-stripping `StarExtras` ports (`#231`).

Covers:
- `star/test_suite/12M_pre_ms_to_core_collapse/src/run_star_extras.f90:44-221`
- `star/test_suite/20M_pre_ms_to_core_collapse/src/run_star_extras.f90:44-221`
- `star/test_suite/zams_to_cc_80/src/run_star_extras.f90:44-221`
- `star/test_suite/split_burn_big_net/src/run_star_extras.f90:47-217`
- `star/test_suite/make_pre_ccsn_13bvn/src/run_star_extras.f90:37-280`
"""

from __future__ import annotations

from typing import Any, ClassVar

from spyres import _rust
from spyres.extras import FieldReadable, StarExtras
from tests.case_extras import _helpers
from tests.case_extras._helpers import require_field


def compute_alpha_mlt_vector(state: FieldReadable) -> list[float] | None:
    """Evaluate per-cell `s% alpha_mlt(1:nz)` from `x_ctrl(21:23)` and `xa_h1`
    (`star/test_suite/12M_pre_ms_to_core_collapse/src/run_star_extras.f90:63-93`).

    Args:
        state: Star snapshot mapping with `x_ctrl` `(>=23,)`, `net_iso_h1`,
            `nz`, and `xa_h1` `(nz,)` mass fractions (dimensionless).

    Returns:
        Per-cell `alpha_mlt` list of length `nz` (dimensionless), or `None`
        when `alpha_H <= 0`, `alpha_other <= 0`, or `h1 <= 0`.
    """
    x_ctrl = require_field(state, "x_ctrl")
    alpha_h = float(x_ctrl[20])
    alpha_other = float(x_ctrl[21])
    h_limit = float(x_ctrl[22])
    # Index directly so a missing snapshot key raises `KeyError`, while an
    # explicit `0` (`s% net_iso(ih1) == 0` when `h1` is absent) returns `None`.
    h1 = int(require_field(state, "net_iso_h1"))
    if alpha_h <= 0.0 or alpha_other <= 0.0 or h1 <= 0:
        return None
    nz = int(require_field(state, "nz"))
    xa_h1 = require_field(state, "xa_h1")
    return [
        alpha_h if float(xa_h1[k]) >= h_limit else alpha_other
        for k in range(nz)
    ]


class _CoreCollapseFeInfallBase(StarExtras):
    """Shared `alpha_mlt_routine`, `zbar_div_abar` profile column, and iron-core
    infall post-check for core-collapse test cases (`#231`).
    """

    _CASE_LABEL: str = ""
    _CC_PART: int = 0

    def __init__(self) -> None:
        self.testhub_extras: dict[str, float] = {}
        self.within_tolerance: bool | None = None

    def other_alpha_mlt(self, state: FieldReadable) -> list[float] | None:
        """Set per-cell `alpha_mlt(1:nz)` via H1 mass fraction (`:63-93`)."""
        return compute_alpha_mlt_vector(state)

    def extras_startup(self, state: FieldReadable, _restart: bool) -> None:
        """Read `x_logical_ctrl(37)` (`:96-108`)."""
        _ = bool(require_field(state, "x_logical_ctrl")[36])

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:145-153`)."""
        return "keep_going"

    def extra_profile_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, list[float]]]:
        """Return `zbar_div_abar` `(nz,)` profile column (`:179-207`)."""
        return _helpers.zbar_div_abar_profile_column(state)

    def extras_finish_step(self, state: FieldReadable) -> str:
        """Read `x_logical_ctrl(37)` and return `keep_going` (`:210-221`)."""
        _ = bool(require_field(state, "x_logical_ctrl")[36])
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        r"""Check `fe_core_mass >= 1 M_\odot` and `fe_core_infall` at final
        stage (`:111-141`).
        """
        _ = int(require_field(state, "nz"))
        if int(require_field(state, "x_integer_ctrl")[4]) == self._CC_PART:
            fe_core_mass = float(require_field(state, "fe_core_mass"))
            self.testhub_extras = {"fe_core_mass": fe_core_mass}
            if fe_core_mass < 1.0:
                self.within_tolerance = False
            else:
                self.within_tolerance = float(
                    require_field(state, "fe_core_infall")
                ) > float(require_field(state, "fe_core_infall_limit"))
        _ = bool(require_field(state, "x_logical_ctrl")[36])


class PreMs12MCoreCollapseStarExtras(_CoreCollapseFeInfallBase):
    """Part-6 iron-core infall check and `alpha_mlt_routine` from
    `star/test_suite/12M_pre_ms_to_core_collapse/src/run_star_extras.f90:44-221`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "alpha_mlt_routine": "other_alpha_mlt",
        "data_for_extra_profile_columns": "extra_profile_columns",
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "other_alpha_mlt",
        "extras_finish_step": "extras_finish_step",
        "extras_startup": "extras_startup",
        "how_many_extra_profile_columns": "extra_profile_columns",
    }

    _CASE_LABEL = "12M_pre_ms_to_core_collapse"
    _CC_PART = 6


class PreMs20MCoreCollapseStarExtras(_CoreCollapseFeInfallBase):
    """Part-7 iron-core infall check and `alpha_mlt_routine` shared by
    `star/test_suite/20M_pre_ms_to_core_collapse/src/run_star_extras.f90:44-221`
    and `star/test_suite/zams_to_cc_80/src/run_star_extras.f90:44-221`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "alpha_mlt_routine": "other_alpha_mlt",
        "data_for_extra_profile_columns": "extra_profile_columns",
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "other_alpha_mlt",
        "extras_finish_step": "extras_finish_step",
        "extras_startup": "extras_startup",
        "how_many_extra_profile_columns": "extra_profile_columns",
    }

    _CASE_LABEL = "20M_pre_ms_to_core_collapse"
    _CC_PART = 7


class SplitBurnBigNetStarExtras(StarExtras):
    """Split-burn solver iteration sum and `alpha_mlt_routine` from
    `star/test_suite/split_burn_big_net/src/run_star_extras.f90:47-217`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "alpha_mlt_routine": "other_alpha_mlt",
        "data_for_extra_profile_columns": "extra_profile_columns",
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "other_alpha_mlt",
        "extras_finish_step": "extras_finish_step",
        "how_many_extra_profile_columns": "extra_profile_columns",
    }

    def __init__(self) -> None:
        self.testhub_extras: dict[str, float] = {}

    def other_alpha_mlt(self, state: FieldReadable) -> list[float] | None:
        """Set per-cell `alpha_mlt(1:nz)` via H1 mass fraction (`:66-96`)."""
        return compute_alpha_mlt_vector(state)

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:141-149`)."""
        return "keep_going"

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:206-217`)."""
        return "keep_going"

    def extra_profile_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, list[float]]]:
        """Return `zbar_div_abar` `(nz,)` profile column (`:175-203`)."""
        return _helpers.zbar_div_abar_profile_column(state)

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Record `total_burn_solver_steps = sum(burn_num_iters(1:nz))` in
        part 1 (`:112-137`).
        """
        if int(require_field(state, "x_integer_ctrl")[0]) == 1:
            nz = int(require_field(state, "nz"))
            burn_iters = require_field(state, "burn_num_iters")
            total = 0.0
            for k in range(nz):
                total += float(burn_iters[k])
            self.testhub_extras = {"total_burn_solver_steps": total}


class MakePreCcsn13bvnStarExtras(StarExtras):
    """Drag-energy history/profile diagnostics, `alpha_mlt_routine`, and
    envelope-removal `mass_change` schedule from
    `star/test_suite/make_pre_ccsn_13bvn/src/run_star_extras.f90:37-280`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "alpha_mlt_routine": "other_alpha_mlt",
        "data_for_extra_history_columns": "extra_history_columns",
        "data_for_extra_profile_columns": "extra_profile_columns",
        "extras_controls": "other_alpha_mlt",
        "extras_finish_step": "extras_finish_step",
        # `extras_controls` (`:45-54`) assigns neither `extras_start_step`
        # (`:211-222`, which only returns `keep_going`) nor the photo hooks
        # (`:249-280`), so none of them is ever called.
        "extras_photo_read": "inert",
        "extras_photo_write": "inert",
        "extras_start_step": "inert",
        "how_many_extra_history_columns": "extra_history_columns",
        "how_many_extra_profile_columns": "extra_profile_columns",
    }

    def other_alpha_mlt(self, state: FieldReadable) -> list[float] | None:
        """Set per-cell `alpha_mlt(1:nz)` via H1 mass fraction (`:58-88`)."""
        return compute_alpha_mlt_vector(state)

    def extras_startup(self, _state: FieldReadable, _restart: bool) -> None:
        """No-op (`:92-101`; `:45-54` leaves `s% other_photo_read` unassigned,
        so `:249-267` is unreachable on both fresh starts and restarts).
        """
        return None

    def extras_start_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:212-223`)."""
        return "keep_going"

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:117-125`)."""
        return "keep_going"

    def extra_history_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, float]]:
        r"""Evaluate `log_total_drag_energy` ($\log_{10}(\mathrm{erg\,s^{-1}})$)
        (`:128-164`).
        """
        val = 0.0
        if (
            bool(require_field(state, "v_flag"))
            and float(require_field(state, "drag_coefficient")) > 0.0
        ):
            nz = int(require_field(state, "nz"))
            q_arr = require_field(state, "q")
            min_q = float(require_field(state, "min_q_for_drag"))
            fdotv = require_field(state, "fdotv_drag_energy")
            dm_arr = require_field(state, "dm")
            for k in range(nz):
                if float(q_arr[k]) >= min_q:
                    val = float(fdotv[k]) * float(dm_arr[k]) + val
            val = _rust.log10(max(1.0e-40, abs(val)))
        return [("log_total_drag_energy", val)]

    def extra_profile_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, list[float]]]:
        """Return `zbar_div_abar`, `dvdt_drag`, and `FdotV_drag_energy` `(nz,)`
        columns (`:167-209`).
        """
        nz = int(require_field(state, "nz"))
        zbar = require_field(state, "zbar")
        abar = require_field(state, "abar")
        z_div_a = [
            _helpers.fdiv(float(zbar[k]), float(abar[k])) for k in range(nz)
        ]
        if (
            bool(require_field(state, "v_flag"))
            and float(require_field(state, "drag_coefficient")) > 0.0
        ):
            dvdt = [
                float(require_field(state, "dvdt_drag")[k]) for k in range(nz)
            ]
            fdotv = [
                float(require_field(state, "fdotv_drag_energy")[k])
                for k in range(nz)
            ]
        else:
            dvdt = [0.0] * nz
            fdotv = [0.0] * nz
        return [
            ("zbar_div_abar", z_div_a),
            ("dvdt_drag", dvdt),
            ("FdotV_drag_energy", fdotv),
        ]

    def compute_target_mass_change(self, state: FieldReadable) -> float | None:
        r"""Evaluate target `s% mass_change` in $M_\odot\,\mathrm{yr^{-1}}$
        (`:237-246`), or `None` when upstream leaves `s% mass_change` unchanged.
        """
        env_mass_check = float(require_field(state, "star_mass")) - float(
            require_field(state, "he_core_mass")
        )
        if bool(require_field(state, "x_logical_ctrl")[0]):
            if env_mass_check >= 1.0e-1:
                return -1.0e-3
            if env_mass_check <= 1.0e-1 and env_mass_check >= float(
                require_field(state, "star_species_mass_min_limit")
            ):
                return -1.0e-4
            return None
        return 0.0

    def extras_finish_step(self, state: FieldReadable) -> str | dict[str, Any]:
        r"""Set `s% mass_change` from the envelope-removal schedule
        (`:227-247`) and keep going.

        Returns:
            `"keep_going"` when upstream leaves `s% mass_change` unchanged,
            else `{"action": "keep_going", "updates": {"mass_change": x}}`
            with `x` in $M_\odot\,\mathrm{yr^{-1}}$, applied after the
            hook as upstream's assignment is.
        """
        target = self.compute_target_mass_change(state)
        if target is None:
            return "keep_going"
        return {"action": "keep_going", "updates": {"mass_change": target}}
