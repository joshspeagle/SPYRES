# SPDX-License-Identifier: GPL-3.0-or-later
r"""Upstream AGB $^{13}\mathrm{C}$-pocket, horizontal-branch, low-$Z$ header,
and R CrB envelope-cut `StarExtras` ports (`#231`).

Covers:
- `star/test_suite/c13_pocket/src/run_star_extras.f90:30-583`
- `star/test_suite/hb_2M/src/run_star_extras.f90:30-240`
- `star/test_suite/low_z/src/run_star_extras.f90:38-204`
- `star/test_suite/R_CrB_star/src/run_star_extras.f90:37-182`
"""

from __future__ import annotations

import pathlib
from typing import Any, ClassVar

from spyres import constants
from spyres.extras import FieldReadable, StarExtras
from tests.case_extras import _helpers
from tests.case_extras._helpers import require_field


class C13PocketStarExtras(StarExtras):
    r"""Multi-stage MS/CHeB, thermal-pulse 3DUP, and $^{13}\mathrm{C}$-pocket
    tracker from `star/test_suite/c13_pocket/src/run_star_extras.f90:30-583`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "other_photo_read",
        "extras_finish_step": "extras_finish_step",
        "extras_photo_read": "other_photo_read",
        "extras_photo_write": "other_photo_write",
        "extras_startup": "extras_startup",
    }

    def other_photo_read(
        self, state: FieldReadable, records: list[bytes]
    ) -> dict[str, Any] | None:
        """Restore stage trackers from `extras_photo_read` (`:44-65`)."""
        part = int(require_field(state, "x_integer_ctrl")[0])
        if part == 1:
            (
                self.ms_t0,
                self.cheb_t0,
                self.ms_t1,
                self.cheb_t1,
                self.m_1dup,
                self.mcore_tacheb,
            ) = _helpers.unpack_photo_records(
                "c13_pocket part 1", records, "<6d"
            )
        elif part == 2:
            (
                self.mcore_at_tp,
                self.age_at_tp,
                self.mcore_min_after_tp,
                self.mcore_1tp,
                self.age_1tp,
                tp_count,
                in_lhe_peak_raw,
                self.mcore_2tp_with_3dup,
                self.age_2tp_with_3dup,
                tp_with_3dup,
            ) = _helpers.unpack_photo_records(
                "c13_pocket part 2", records, "<5d2i2di"
            )
            self.tp_count = int(tp_count)
            self.in_lhe_peak = in_lhe_peak_raw != 0
            self.tp_with_3dup = int(tp_with_3dup)
        elif part == 4:
            (
                tp_count,
                in_lhe_peak_raw,
                self.initial_surface_c12,
            ) = _helpers.unpack_photo_records(
                "c13_pocket part 4", records, "<2id"
            )
            self.tp_count = int(tp_count)
            self.in_lhe_peak = in_lhe_peak_raw != 0
        else:
            _helpers.unpack_photo_records(
                f"c13_pocket part {part}", records, None
            )
        return None

    def other_photo_write(self, state: FieldReadable) -> list[bytes]:
        """`extras_photo_write` (`run_star_extras.f90`): one record chosen
        by `x_integer_ctrl(1)`; part 3 writes none."""
        part = int(require_field(state, "x_integer_ctrl")[0])
        if part == 1:
            values: list[float | int | bool] = [
                float(self.ms_t0),
                float(self.cheb_t0),
                float(self.ms_t1),
                float(self.cheb_t1),
                float(self.m_1dup),
                float(self.mcore_tacheb),
            ]
        elif part == 2:
            values = [
                float(self.mcore_at_tp),
                float(self.age_at_tp),
                float(self.mcore_min_after_tp),
                float(self.mcore_1tp),
                float(self.age_1tp),
                int(self.tp_count),
                bool(self.in_lhe_peak),
                float(self.mcore_2tp_with_3dup),
                float(self.age_2tp_with_3dup),
                int(self.tp_with_3dup),
            ]
        elif part == 4:
            values = [
                int(self.tp_count),
                bool(self.in_lhe_peak),
                float(self.initial_surface_c12),
            ]
        else:
            return []
        return [_helpers.unformatted_record(values)]

    def __init__(self) -> None:
        self.ms_t0 = 0.0
        self.cheb_t0 = 0.0
        self.ms_t1 = 0.0
        self.cheb_t1 = 0.0
        self.m_1dup = 0.0
        self.mcore_tacheb = 0.0
        self.mcore_1tp = 0.0
        self.age_1tp = 0.0
        self.mcore_at_tp = 0.0
        self.age_at_tp = 0.0
        self.mcore_min_after_tp = 0.0
        self.mcore_2tp_with_3dup = 0.0
        self.age_2tp_with_3dup = 0.0
        self.tp_count = 0
        self.tp_with_3dup = 0
        self.in_lhe_peak = False
        self.initial_surface_c12 = 0.0
        self.pg_abundance_xrange: tuple[float, float] | None = None
        self.testhub_extras: dict[str, float] = {}
        self.within_tolerance: bool | None = None

    def extras_startup(self, state: FieldReadable, restart: bool) -> None:
        """Initialize stage trackers when not restarting (`:125-163`)."""
        if restart:
            return
        part = int(require_field(state, "x_integer_ctrl")[0])
        if part == 1:
            self.ms_t0 = 0.0
            self.ms_t1 = 0.0
            self.cheb_t0 = 0.0
            self.cheb_t1 = 0.0
            self.m_1dup = 1.0e99
            self.mcore_tacheb = 0.0
        elif part == 2:
            self.mcore_1tp = 0.0
            self.age_1tp = 0.0
            self.mcore_at_tp = 0.0
            self.mcore_min_after_tp = 0.0
            self.tp_count = 0
            self.mcore_2tp_with_3dup = 0.0
            self.age_2tp_with_3dup = 0.0
            self.tp_with_3dup = 0
            self.in_lhe_peak = False
        elif part == 4:
            self.tp_count = 0
            self.in_lhe_peak = False
            self.initial_surface_c12 = float(
                require_field(state, "surface_c12")
            )

    def extras_start_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:166-174`)."""
        return "keep_going"

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:178-189`)."""
        return "keep_going"

    def _finish_part1(self, state: FieldReadable) -> None:
        """Track MS/CHeB lifetimes and first dredge-up (`:335-374`)."""
        age = float(require_field(state, "star_age"))
        l_surf = float(require_field(state, "surface_l_lsun"))
        if self.ms_t0 == 0.0:
            if float(require_field(state, "power_h_burn")) > 0.99 * l_surf:
                self.ms_t0 = age
        elif (
            self.ms_t1 == 0.0
            and float(require_field(state, "center_h1")) < 1.0e-4
        ):
            self.ms_t1 = age

        if self.ms_t1 != 0.0 and self.cheb_t0 == 0.0:
            if float(require_field(state, "power_he_burn")) > 0.01 * l_surf:
                self.cheb_t0 = age
        elif (
            self.cheb_t1 == 0.0
            and float(require_field(state, "center_he4")) < 1.0e-4
        ):
            self.cheb_t1 = age
            self.mcore_tacheb = float(require_field(state, "he_core_mass"))

        if self.ms_t1 > 0.0 and self.cheb_t0 == 0.0:
            conv_bot = float(require_field(state, "conv_mx1_bot"))
            if float(require_field(state, "conv_mx1_top")) - conv_bot > 0.1:
                self.m_1dup = min(
                    conv_bot * float(require_field(state, "star_mass")),
                    self.m_1dup,
                )

    def _finish_part2(self, state: FieldReadable) -> str | dict[str, str]:
        """Track thermal pulses and stop after 3rd 3DUP pulse (`:375-421`)."""
        he_core = float(require_field(state, "he_core_mass"))
        age = float(require_field(state, "star_age"))
        p_he = float(require_field(state, "power_he_burn"))
        if not self.in_lhe_peak:
            if p_he > 1.0e4:
                self.in_lhe_peak = True
                self.tp_count += 1
                self.mcore_at_tp = he_core
                self.age_at_tp = age
                self.mcore_min_after_tp = self.mcore_at_tp
                if self.tp_count == 1:
                    self.mcore_1tp = he_core
                    self.age_1tp = age
                if (
                    self.tp_with_3dup > 0
                    and (self.tp_count - self.tp_with_3dup) == 1
                ):
                    self.mcore_2tp_with_3dup = he_core
                    self.age_2tp_with_3dup = age
        elif (
            _helpers.fdiv(float(require_field(state, "power_h_burn")), p_he)
            > 10.0
        ):
            self.in_lhe_peak = False

        if self.tp_count > 0:
            self.mcore_min_after_tp = min(self.mcore_min_after_tp, he_core)
        if (
            self.tp_with_3dup == 0
            and (self.mcore_min_after_tp - self.mcore_at_tp) < -1.0e-4
        ):
            self.tp_with_3dup = self.tp_count

        if (
            not self.in_lhe_peak
            and self.tp_with_3dup > 0
            and (self.tp_count - self.tp_with_3dup) == 2
        ):
            # `termination_code_str(t_xtra1)`, `s% termination_code = t_xtra1`
            # (`:416-417`).
            return {
                "action": "terminate",
                "termination_code_slot": "t_xtra1",
                "termination_code_str": "third pulse with 3DUP has occurred",
            }
        return "keep_going"

    def _finish_part4(self, state: FieldReadable) -> str | dict[str, str]:
        """Stop after one TP cycle and update `pgstar` `c13` window
        (`:424-461`).
        """
        result: str | dict[str, str] = "keep_going"
        p_he = float(require_field(state, "power_he_burn"))
        if not self.in_lhe_peak:
            if p_he > 1.0e4:
                self.in_lhe_peak = True
                self.tp_count += 1
                self.mcore_min_after_tp = self.mcore_at_tp
        elif (
            _helpers.fdiv(float(require_field(state, "power_h_burn")), p_he)
            > 10.0
        ):
            self.in_lhe_peak = False

        if not self.in_lhe_peak and self.tp_count == 1:
            # `termination_code_str(t_xtra1)`, `s% termination_code = t_xtra1`
            # (`:442-443`).
            result = {
                "action": "terminate",
                "termination_code_slot": "t_xtra1",
                "termination_code_str": "one thermal pulse cycle complete",
            }

        nz = int(require_field(state, "nz"))
        xa_c13 = require_field(state, "xa_c13")
        k_max = max(range(nz), key=lambda idx: float(xa_c13[idx]))
        if float(xa_c13[k_max]) > 0.01:
            m_msun = float(require_field(state, "m")[k_max]) / constants.MSUN
            self.pg_abundance_xrange = (m_msun - 0.0001, m_msun + 0.0001)
        else:
            he_core = float(require_field(state, "he_core_mass"))
            self.pg_abundance_xrange = (he_core - 0.0125, he_core + 0.0025)
        return result

    def extras_finish_step(self, state: FieldReadable) -> str | dict[str, str]:
        """Dispatch per-stage step-end tracking (`:317-463`)."""
        part = int(require_field(state, "x_integer_ctrl")[0])
        if part == 1:
            self._finish_part1(state)
            return "keep_going"
        if part == 2:
            return self._finish_part2(state)
        if part == 4:
            return self._finish_part4(state)
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        r"""Populate `testhub_extras` and check part-4 $^{13}\mathrm{C}$ pocket
        tolerances (`:466-582`).
        """
        part = int(require_field(state, "x_integer_ctrl")[0])
        if part == 1:
            self.testhub_extras = {
                "MS_lifetime": (self.ms_t1 - self.ms_t0) / 1.0e9,
                "m_1DUP": self.m_1dup,
                "mcore_TACHeB": self.mcore_tacheb,
            }
        elif part == 2:
            self.testhub_extras = {
                "mcore_1TP": self.mcore_1tp,
                "age_1TP": self.age_1tp / 1.0e9,
                "mcore_2TP_with_3DUP": self.mcore_2tp_with_3dup,
                "interpulse_time": (self.age_at_tp - self.age_2tp_with_3dup)
                / 1.0e3,
                "delta_mcore_TP": (self.mcore_at_tp - self.mcore_2tp_with_3dup)
                / 1.0e-3,
                "mass_DUP": (self.mcore_at_tp - self.mcore_min_after_tp)
                / 1.0e-3,
            }
        elif part == 4:
            self._after_evolve_part4(state)

    def _after_evolve_part4(self, state: FieldReadable) -> None:
        r"""Evaluate $^{13}\mathrm{C}$ pocket metrics and tolerances
        (`:515-576`).
        """
        nz = int(require_field(state, "nz"))
        xa_c13 = require_field(state, "xa_c13")
        q = require_field(state, "q")
        dq = require_field(state, "dq")
        k_max = max(range(nz), key=lambda idx: float(xa_c13[idx]))
        max_c13 = float(xa_c13[k_max])
        mass_max_c13 = (
            float(require_field(state, "mstar"))
            * (float(q[k_max]) + float(dq[k_max]) / 2.0)
            / constants.MSUN
        )
        pocket_dq = 0.0
        for k in range(nz):
            if float(xa_c13[k]) > 5.0e-3:
                pocket_dq += float(dq[k])
        pocket_mass_c13 = pocket_dq * float(require_field(state, "star_mass"))
        delta_surface_c12 = (
            float(require_field(state, "surface_c12"))
            - self.initial_surface_c12
        )
        self.testhub_extras = {
            "max_c13": max_c13,
            "mass_max_c13": mass_max_c13,
            "pocket_mass_c13": pocket_mass_c13,
            "delta_surface_c12": delta_surface_c12,
        }
        x_ctrl = require_field(state, "x_ctrl")
        self.within_tolerance = not (
            abs(max_c13 - float(x_ctrl[0])) > 1.0e-2
            or abs(mass_max_c13 - float(x_ctrl[1])) > 1.0e-2
            or abs(pocket_mass_c13 - float(x_ctrl[2])) > 1.0e-5
            or abs(delta_surface_c12 - float(x_ctrl[3])) > 6.0e-4
        )


class Hb2MStarExtras(StarExtras):
    r"""Core-He-burning convective core mass at $Y_c = 0.5$ tracker from
    `star/test_suite/hb_2M/src/run_star_extras.f90:30-240`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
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

    def other_photo_read(
        self, state: FieldReadable, records: list[bytes]
    ) -> dict[str, Any] | None:
        """Restore `mass_conv_core_y050` in part 3 (`:39-53`)."""
        part = int(require_field(state, "x_integer_ctrl")[0])
        if part == 3:
            (self._mass_conv_core_y050,) = _helpers.unpack_photo_records(
                "hb_2M part 3", records, "<d"
            )
        else:
            _helpers.unpack_photo_records(f"hb_2M part {part}", records, None)
        return None

    def other_photo_write(self, state: FieldReadable) -> list[bytes]:
        """`extras_photo_write`: `mass_conv_core_y050` in part 3 only."""
        if int(require_field(state, "x_integer_ctrl")[0]) != 3:
            return []
        return [_helpers.unformatted_record([float(self._mass_conv_core_y050)])]

    def __init__(self) -> None:
        self._mass_conv_core_y050 = -1.0
        self.testhub_extras: dict[str, float] = {}
        self.within_tolerance: bool | None = None

    def extras_startup(self, _state: FieldReadable, restart: bool) -> None:
        """Initialize `mass_conv_core_y050` when not restarting (`:94-109`)."""
        if not restart:
            self._mass_conv_core_y050 = -1.0

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:154-162`)."""
        return "keep_going"

    def extra_history_columns(
        self, _state: FieldReadable
    ) -> list[tuple[str, float]]:
        """Return `mass_conv_core_y050` history column (`:165-187`)."""
        return [("mass_conv_core_y050", self._mass_conv_core_y050)]

    def extra_profile_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, list[float]]]:
        """Return `zbar_div_abar` profile column (`:202-218`)."""
        return _helpers.zbar_div_abar_profile_column(state)

    def extras_finish_step(self, state: FieldReadable) -> str:
        """Record `mass_conv_core` on first drop below `center_he4 = 0.5` in
        part 3 (`:222-239`).
        """
        if int(require_field(state, "x_integer_ctrl")[0]) == 3:
            if (
                float(require_field(state, "center_he4")) < 0.5
                and self._mass_conv_core_y050 < 0.0
            ):
                self._mass_conv_core_y050 = float(
                    require_field(state, "mass_conv_core")
                )
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Record `testhub_extras` and check `x_ctrl(1:2)` bounds in part 3
        (`:112-150`).
        """
        if int(require_field(state, "x_integer_ctrl")[0]) == 3:
            self.testhub_extras = {
                "mass_conv_core_y050": self._mass_conv_core_y050
            }
            x_ctrl = require_field(state, "x_ctrl")
            min_m = float(x_ctrl[0])
            max_m = float(x_ctrl[1])
            self.within_tolerance = not (
                self._mass_conv_core_y050 < min_m
                or self._mass_conv_core_y050 > max_m
            )


class LowZStarExtras(StarExtras):
    """Extra history and profile `mixing_length_alpha` header items from
    `star/test_suite/low_z/src/run_star_extras.f90:38-204`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "data_for_extra_history_header_items": "extra_history_header_items",
        "data_for_extra_profile_header_items": "extra_profile_header_items",
        "how_many_extra_history_header_items": "extra_history_header_items",
        "how_many_extra_profile_header_items": "extra_profile_header_items",
    }

    def extras_controls(self, _state: FieldReadable) -> None:
        """Header-item hooks (`:38-60`) are now auto-discovered by
        `PyStarExtrasAdapter`.
        """
        return None

    def extra_history_header_items(
        self, state: FieldReadable
    ) -> list[tuple[str, float]]:
        """Return `mixing_length_alpha` history header item (`:109-129`)."""
        return [
            (
                "mixing_length_alpha",
                float(require_field(state, "mixing_length_alpha")),
            )
        ]

    def extra_profile_header_items(
        self, state: FieldReadable
    ) -> list[tuple[str, float]]:
        """Return `mixing_length_alpha` profile header item (`:132-152`)."""
        return [
            (
                "mixing_length_alpha",
                float(require_field(state, "mixing_length_alpha")),
            )
        ]

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:88-96`)."""
        return "keep_going"

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:195-203`)."""
        return "keep_going"


class RCrBStarExtras(StarExtras):
    """Post-evolution `T > 1e8 K` cell locator writing `inlist_nzhi` from
    `star/test_suite/R_CrB_star/src/run_star_extras.f90:37-182`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_after_evolve": "extras_after_evolve",
    }

    def __init__(self) -> None:
        self.saved_nzhi: int | None = None

    def extras_start_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:99-107`)."""
        return "keep_going"

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:111-119`)."""
        return "keep_going"

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:173-181`)."""
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Write `&star_job set_nzhi = k /` to `inlist_nzhi` when
        `x_logical_ctrl(1)` is true (`:68-96`).
        """
        if not bool(require_field(state, "x_logical_ctrl")[0]):
            return
        nz = int(require_field(state, "nz"))
        t_arr = require_field(state, "t")
        # Matches Fortran `do k = 1, s% nz; if (s% T(k) > 1d8) exit; end do`,
        # which leaves `k == nz + 1` when no cell exceeds `1d8 K` (:84-86).
        k_1based = nz + 1
        for k in range(nz):
            if float(t_arr[k]) > 1.0e8:
                k_1based = k + 1
                break
        self.saved_nzhi = k_1based
        out_path = (
            pathlib.Path(str(require_field(state, "case_dir"))) / "inlist_nzhi"
        )
        out_path.write_text(
            f" &star_job\n  set_nzhi = {k_1based:4d}\n /\n",
            encoding="utf-8",
        )
