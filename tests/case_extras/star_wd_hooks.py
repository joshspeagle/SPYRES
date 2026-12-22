# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream white-dwarf accretion, AIC electron-capture, and CO/ONe WD
`StarExtras` ports (`#231`).

Covers:
- `star/test_suite/wd_acc_small_dm/src/run_star_extras.f90`
- `star/test_suite/wd_aic/src/run_star_extras.f90`
- `star/test_suite/make_o_ne_wd/src/run_star_extras.f90`
- `star/test_suite/make_co_wd/src/run_star_extras.f90`
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from spyres import _rust, constants
from spyres.extras import FieldReadable, StarExtras
from tests.case_extras import _helpers
from tests.case_extras._helpers import get_field, require_field


class WdAccSmallDmStarExtras(StarExtras):
    """Small-`dm` hydrogen accretion mass-buildup and profile checks from
    `star/test_suite/wd_acc_small_dm/src/run_star_extras.f90:39-322`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "check_accretion_profile_ok": "check_accretion_profile_ok",
        "check_initial_accretion_ok": "check_initial_accretion_ok",
        "data_for_extra_history_columns": "extra_history_columns",
        "data_for_extra_profile_columns": "extra_profile_columns",
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "other_photo_read",
        "extras_finish_step": "extras_finish_step",
        "extras_photo_read": "other_photo_read",
        "extras_photo_write": "other_photo_write",
        "extras_startup": "extras_startup",
        "how_many_extra_history_columns": "extra_history_columns",
        "how_many_extra_profile_columns": "extra_profile_columns",
    }

    def __init__(self) -> None:
        self._initial_h1_mass = 0.0
        self._h1_acc_abund = 0.0
        self._h1_init_surf_abund = 0.0
        self.all_ok = True

    def other_photo_read(
        self, _state: FieldReadable, records: list[bytes]
    ) -> None:
        """Restore `initial_h1_mass` and `h1_init_surf_abund` (`:62-67`)."""
        (
            self._initial_h1_mass,
            self._h1_init_surf_abund,
        ) = _helpers.unpack_photo_records("wd_acc_small_dm", records, "<2d")

    def other_photo_write(self, _state: FieldReadable) -> list[bytes]:
        """`extras_photo_write` (`:70-73`)."""
        return [
            _helpers.unformatted_record(
                [self._initial_h1_mass, self._h1_init_surf_abund]
            )
        ]

    def extras_startup(self, state: FieldReadable, restart: bool) -> None:
        """Record initial `H1` mass and surface abundance (`:62-67, 76-109`)."""
        self._h1_acc_abund = float(require_field(state, "accretion_h1"))
        if restart:
            return
        nz = int(require_field(state, "nz"))
        dm = require_field(state, "dm")
        xa_h1 = require_field(state, "xa_h1")
        total_h1 = 0.0
        for k in range(nz):
            total_h1 += float(xa_h1[k]) * float(dm[k])
        self._initial_h1_mass = total_h1
        self._h1_init_surf_abund = float(xa_h1[0])

    def _compute_h1_mass_added(
        self, dm: Sequence[float], xa_h1: Sequence[float]
    ) -> float:
        """Compute `h1_mass_added` in $M_\\odot$ (`:173-179, 245-250`)."""
        h1_mass = 0.0
        for k in range(len(dm)):
            h1_mass += float(dm[k]) * float(xa_h1[k])
        h1_mass /= constants.MSUN
        return h1_mass - self._initial_h1_mass / constants.MSUN

    def extra_history_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, float]]:
        """Return `h1_mass_added` in $M_\\odot$ (`:148-183`)."""
        nz = int(require_field(state, "nz"))
        added = self._compute_h1_mass_added(
            require_field(state, "dm")[:nz], require_field(state, "xa_h1")[:nz]
        )
        return [("h1_mass_added", added)]

    def extra_profile_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, list[float]]]:
        """Return `zbar_div_abar` profile column (`:186-214`)."""
        return _helpers.zbar_div_abar_profile_column(state)

    def check_initial_accretion_ok(
        self, dm: Sequence[float], xa_h1: Sequence[float], accreted_mass: float
    ) -> bool:
        """Verify `h1_mass_added` matches `accreted_mass * h1_acc_abund` within
        0.5% (`:238-271`).
        """
        added = self._compute_h1_mass_added(dm, xa_h1)
        expected = accreted_mass * self._h1_acc_abund
        if _helpers.fdiv(abs(added - expected), expected) > 0.005:
            raise RuntimeError("check_initial_accretion_ok")
        return True

    def extras_finish_step(self, state: FieldReadable) -> str:
        """Check accreted `H1` mass at end of each step (`:218-235`)."""
        nz = int(require_field(state, "nz"))
        accreted_mass = float(require_field(state, "star_age")) * float(
            require_field(state, "star_mdot")
        )
        ok = self.check_initial_accretion_ok(
            require_field(state, "dm")[:nz],
            require_field(state, "xa_h1")[:nz],
            accreted_mass,
        )
        self.all_ok = self.all_ok and ok
        return "keep_going"

    def check_accretion_profile_ok(
        self, dm: Sequence[float], xa_h1: Sequence[float], accreted_mass: float
    ) -> bool:
        """Verify accreted and underlying `H1` abundance layers (`:273-321`)."""
        accreted_mass_g = accreted_mass * constants.MSUN
        prof_all_ok = True
        k = 0
        xm = 0.0
        while xm < 0.8 * accreted_mass_g:
            if abs(float(xa_h1[k]) - self._h1_acc_abund) > 0.005:
                prof_all_ok = False
            xm += float(dm[k])
            k += 1
        while xm < 1.2 * accreted_mass_g:
            xm += float(dm[k])
            k += 1
        while xm < 2.0 * accreted_mass_g:
            if abs(float(xa_h1[k]) - self._h1_init_surf_abund) > 0.001:
                prof_all_ok = False
            xm += float(dm[k])
            k += 1
        return prof_all_ok

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Run end-of-evolution abundance profile verification (`:112-133`)."""
        nz = int(require_field(state, "nz"))
        accreted_mass = float(require_field(state, "star_age")) * float(
            require_field(state, "star_mdot")
        )
        ok = self.check_accretion_profile_ok(
            require_field(state, "dm")[:nz],
            require_field(state, "xa_h1")[:nz],
            accreted_mass,
        )
        self.all_ok = self.all_ok and ok


def center_avg_x(
    dq_arr: Sequence[float],
    xa_iso: Sequence[float],
    center_avg_value_dq: float,
) -> float:
    """Compute central `dq`-weighted isotope average
    (`star/test_suite/wd_aic/src/run_star_extras.f90:38-57`).
    """
    sum_x = 0.0
    sum_dq = 0.0
    for k in range(len(dq_arr) - 1, -1, -1):
        dq = float(dq_arr[k])
        dx = float(xa_iso[k]) * dq
        if sum_dq + dq >= center_avg_value_dq:
            sum_x += dx * (center_avg_value_dq - sum_dq) / dq
            sum_dq = center_avg_value_dq
            break
        sum_x += dx
        sum_dq += dq
    return _helpers.fdiv(sum_x, sum_dq)


def _xtra_terminate(slot: str, code_str: str) -> dict[str, str]:
    """Return a `terminate` directive with a custom `t_xtraN` code.

    Args:
        slot: Upstream termination slot, `"t_xtra1"`..`"t_xtra9"`.
        code_str: Value of `termination_code_str(slot)`.

    Returns:
        The `#579` dict directive.
    """
    return {
        "action": "terminate",
        "termination_code_slot": slot,
        "termination_code_str": code_str,
    }


class WdAicStarExtras(StarExtras):
    """Accretion-induced collapse $A=24$ and $A=20$ electron-capture checks from
    `star/test_suite/wd_aic/src/run_star_extras.f90:38-243`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "center_avg_x": "extras_check_model",
        "data_for_extra_profile_columns": "extra_profile_columns",
        "extras_check_model": "extras_check_model",
        "how_many_extra_profile_columns": "extra_profile_columns",
    }

    def extras_check_model(self, state: FieldReadable) -> str | dict[str, str]:
        """Evaluate $A=24$ and $A=20$ capture thresholds (`:104-176`).

        Each terminate path sets `termination_code_str(t_xtraN)` and
        `s% termination_code = t_xtraN` (`#579`).
        """
        if int(require_field(state, "x_integer_ctrl")[0]) <= 0:
            return "keep_going"
        nz = int(require_field(state, "nz"))
        dq_arr = require_field(state, "dq")[:nz]
        c_dq = float(require_field(state, "center_avg_value_dq"))
        center_mg24 = center_avg_x(
            dq_arr, require_field(state, "xa_mg24")[:nz], c_dq
        )
        center_na24 = center_avg_x(
            dq_arr, require_field(state, "xa_na24")[:nz], c_dq
        )
        center_ne20 = center_avg_x(
            dq_arr, require_field(state, "xa_ne20")[:nz], c_dq
        )
        log_rho_c = float(require_field(state, "log_center_density"))
        log_t_c = float(require_field(state, "log_center_temperature"))

        if log_rho_c >= 9.7 and (center_mg24 + center_na24) > 0.01:
            # `:147-151`.
            return _xtra_terminate(
                "t_xtra1",
                "FAIL: A=24 electron captures should have occurred by now",
            )
        if log_t_c > 8.8:
            if (0.45 - center_ne20) < 0.02:
                # `:157-159`.
                return _xtra_terminate(
                    "t_xtra2",
                    "FAIL: A=20 electron captures should have occurred by now",
                )
            # `:160-162`.
            return _xtra_terminate(
                "t_xtra3",
                "PASS: A=20 electron captures have started a thermal runaway "
                "in the core",
            )
        if log_rho_c >= 10.0:
            # `:167-171`.
            return _xtra_terminate(
                "t_xtra4",
                "FAIL: electron captures should have occurred by now",
            )
        return "keep_going"

    def extra_profile_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, list[float]]]:
        """Return `zbar_div_abar` profile column (`:202-230`)."""
        return _helpers.zbar_div_abar_profile_column(state)


class MakeONeWdStarExtras(StarExtras):
    """Part-2 ONe white-dwarf cooling/burning stop condition from
    `star/test_suite/make_o_ne_wd/src/run_star_extras.f90:36-181`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_check_model": "inert",
        "extras_finish_step": "extras_finish_step",
    }

    def extras_finish_step(self, state: FieldReadable) -> str:
        """Terminate when `L/Lsun`, `Teff`, and `safe_log10(power_he_burn)` pass
        `x_ctrl(1:3)` (`:160-180`).
        """
        if int(require_field(state, "x_integer_ctrl")[0]) == 2:
            x_ctrl = require_field(state, "x_ctrl")
            if (
                float(require_field(state, "surface_l_lsun")) < float(x_ctrl[0])
                and float(require_field(state, "teff")) > float(x_ctrl[1])
                and _rust.safe_log10(
                    float(require_field(state, "power_he_burn"))
                )
                < float(x_ctrl[2])
            ):
                return "terminate"
        return "keep_going"


class MakeCoWdStarExtras(StarExtras):
    """Carbon-ignition check, post-TP diffusion toggle, and envelope cut from
    `star/test_suite/make_co_wd/src/run_star_extras.f90:37-225`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_check_model": "extras_check_model",
        "extras_finish_step": "extras_finish_step",
        "extras_startup": "extras_startup",
    }

    def __init__(self) -> None:
        self._lxtra1 = False
        self._lxtra2 = False

    def extras_startup(
        self, state: FieldReadable, restart: bool
    ) -> dict[str, Any]:
        """Set `lxtra(1:2)` and toggle part-3 diffusion (`:56-78`)."""
        self._lxtra1 = False
        self._lxtra2 = bool(restart)
        lxtra = [bool(v) for v in get_field(state, "lxtra", [False] * 30)]
        lxtra[0] = False
        lxtra[1] = bool(restart)
        updates: dict[str, Any] = {"lxtra": lxtra}
        if int(require_field(state, "x_integer_ctrl")[0]) == 3:
            updates["do_element_diffusion"] = not (
                float(require_field(state, "power_he_burn")) > 1.0e3
            )
        return updates

    def extras_check_model(
        self, state: FieldReadable
    ) -> str | tuple[str, Any] | dict[str, Any]:
        """Check `L_by_category(icc) > 1d4` and toggle part-3 diffusion
        (`:94-128`).
        """
        ignited = float(require_field(state, "l_by_category_icc")) > 1.0e4
        updates: dict[str, bool] | None = None
        if int(require_field(state, "x_integer_ctrl")[0]) == 3:
            updates = {
                "do_element_diffusion": not (
                    float(require_field(state, "power_he_burn")) > 1.0e3
                )
            }
        if ignited:
            msg = (
                "Carbon has ignited in the interior and will produce an ONe WD."
            )
            # `s% termination_code = t_extras_check_model` (`:115-116`).
            result: dict[str, Any] = {
                "action": "terminate",
                "message": msg,
                "termination_code_slot": "t_extras_check_model",
            }
            if updates is not None:
                result["updates"] = updates
            return result
        if updates is not None:
            return ("keep_going", updates)
        return "keep_going"

    def extras_finish_step(self, state: FieldReadable) -> str | dict[str, Any]:
        """Find the part-2 envelope cut and request
        `star_remove_surface_at_cell_k` (`:181-224`).

        The cut is the first cell, scanning outward from the outermost cell
        with `X > he_core_boundary_h1_fraction`, whose mass coordinate
        exceeds that cell's by `x_ctrl(1)` $M_\\odot$. The adapter runs the
        removal when the hook returns, before the step's history is written.

        Args:
            state: Star snapshot with `x_integer_ctrl`, `x_ctrl`, `nz`, `x`
                (`s% X`, shape `(nz,)`), `m` (shape `(nz,)`, g), and
                `he_core_boundary_h1_fraction`.

        Returns:
            `"keep_going"`, or a dict whose `remove_surface_at_cell_k` is the
            1-based cell passed to `star_remove_surface_at_cell_k` (`:207`).
        """
        if int(require_field(state, "x_integer_ctrl")[0]) == 2:
            h_env_limit = float(require_field(state, "x_ctrl")[0])
            lx_raw = get_field(state, "lxtra")
            if lx_raw is not None:
                lxtra = [bool(v) for v in lx_raw]
                lx1, lx2 = lxtra[0], lxtra[1]
            else:
                lxtra = [False] * 30
                lxtra[0] = self._lxtra1
                lxtra[1] = self._lxtra2
                lx1, lx2 = self._lxtra1, self._lxtra2
            if not (lx1 or lx2):
                k_cut = make_co_wd_envelope_cut_cell(
                    require_field(state, "x"),
                    require_field(state, "m"),
                    int(require_field(state, "nz")),
                    float(require_field(state, "he_core_boundary_h1_fraction")),
                    h_env_limit,
                )
                if k_cut is not None:
                    # `write(*,2) 'call star_remove_surface_at_cell_k', k,
                    # s% m(k)/Msun` (`:205`).
                    m_k = (
                        float(require_field(state, "m")[k_cut - 1])
                        / constants.MSUN
                    )
                    print(f"call star_remove_surface_at_cell_k {k_cut} {m_k}")
                    self._lxtra1 = True
                    lxtra[0] = True
                    return {
                        "action": "keep_going",
                        "remove_surface_at_cell_k": k_cut,
                        "updates": {"lxtra": lxtra},
                    }
        return "keep_going"


def make_co_wd_envelope_cut_cell(
    x_h: Sequence[float],
    m: Sequence[float],
    nz: int,
    he_core_boundary_h1_fraction: float,
    h_env_limit: float,
) -> int | None:
    """Locate the envelope cut of
    `star/test_suite/make_co_wd/src/run_star_extras.f90:191-218`.

    Scans inward-to-outward (`k = nz, ..., 1`) for the first cell with
    `X(k) > he_core_boundary_h1_fraction`, taking its mass as
    `bottom_mass` (`kbot = 1` and `bottom_mass` unset when none does, as
    upstream), then outward from `kbot` for the first cell with
    `m(k) > bottom_mass + h_env_limit*Msun`.

    Args:
        x_h: Hydrogen mass fraction `s% X`, shape `(nz,)`, surface first.
        m: Enclosed mass `s% m`, shape `(nz,)`, in g.
        nz: Number of cells.
        he_core_boundary_h1_fraction: Hydrogen fraction that bounds the He
            core.
        h_env_limit: Hydrogen envelope mass to keep, `x_ctrl(1)`, in
            $M_\\odot$.

    Returns:
        The 1-based cell `k` passed to `star_remove_surface_at_cell_k`, or
        `None` when no cell satisfies the mass condition.

    Raises:
        ValueError: When no cell has `X(k) > he_core_boundary_h1_fraction`:
            upstream then compares `m(k)` with `bottom_mass` (`:204`), which
            is declared at `:183` and set only inside the loop at
            `:196-202`, so it has no defined value (`#169`;
            deferred issue `#810`).
    """
    kbot = 1
    bottom_mass: float | None = None
    for k in range(nz, 0, -1):
        if float(x_h[k - 1]) > he_core_boundary_h1_fraction:
            bottom_mass = float(m[k - 1])
            kbot = k
            break
    if bottom_mass is None:
        raise ValueError(
            "make_co_wd: no cell has X > he_core_boundary_h1_fraction, so "
            "upstream's bottom_mass is unset "
            "(star/test_suite/make_co_wd/src/run_star_extras.f90:183, "
            "196-204; #169; deferred issue #810)"
        )
    for k in range(kbot, 0, -1):
        if float(m[k - 1]) > bottom_mass + h_env_limit * constants.MSUN:
            return k
    return None
