# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream Cepheid-crossing, carbon-flame, EOS-residual, PISN, and network
`StarExtras` ports (`#231`).

Covers:
- `star/test_suite/5M_cepheid_blue_loop/src/run_star_extras.f90`
- `star/test_suite/cburn_inward/src/run_star_extras.f90`
- `star/test_suite/conductive_flame/src/run_star_extras.f90`
- `star/test_suite/carbon_kh/src/run_star_extras.f90`
- `star/test_suite/pisn/src/run_star_extras.f90`
- `star/test_suite/adjust_net/src/run_star_extras.f90`
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import Any, ClassVar

from spyres import _rust, constants
from spyres.extras import FieldReadable, StarExtras
from tests.case_extras import _helpers
from tests.case_extras._helpers import require_field

_DBL_HUGE = sys.float_info.max


class CepheidBlueLoopStarExtras(StarExtras):
    """Instability-strip 3rd-crossing detector from
    `star/test_suite/5M_cepheid_blue_loop/src/run_star_extras.f90:38-318`.
    """

    supports_photo_xtra: ClassVar[bool] = True

    upstream_routines: ClassVar[dict[str, str]] = {
        "alloc_extra_info": "extra_iwork",
        "extras_check_model": "extras_check_model",
        "extras_finish_step": "extras_finish_step",
        "extras_startup": "extras_startup",
        "move_extra_info": "extras_finish_step",
        "store_extra_info": "extras_finish_step",
        "unpack_extra_info": "extras_startup",
    }

    def __init__(self) -> None:
        self._have_crossed_red_edge = False
        self._have_crossed_blue_edge = False
        # `s% extra_iwork(1:2)` as `store_extra_info` last left it; `None`
        # before the first store (the allocated integers are unset).
        self._stored_iwork: list[int] | None = None

    def extra_iwork(self, _state: dict[str, Any]) -> list[int]:
        """`s% extra_iwork`, which `alloc_extra_info` sizes to the two
        flags (`:226-230, 247-277`) and `output_star_photo` writes
        (`star/private/photo_out.f90:127-130`).

        Raises:
            RuntimeError: If a photo is written before the first
                `store_extra_info`, when upstream's integers are unset.
        """
        if self._stored_iwork is None:
            # star/test_suite/5M_cepheid_blue_loop/src/run_star_extras.f90:214
            raise RuntimeError(
                "5M_cepheid_blue_loop: s% extra_iwork read before "
                "store_extra_info set it"
            )
        return list(self._stored_iwork)

    def extras_startup(self, state: FieldReadable, restart: bool) -> None:
        """Reset crossing flags or unpack `s% extra_iwork` on restart
        (`:57-73, 233-318`).
        """
        if not restart:
            self._have_crossed_red_edge = False
            self._have_crossed_blue_edge = False
            self._stored_iwork = None
            return
        raw_iwork = require_field(state, "extra_iwork")
        if len(raw_iwork) < 2:
            raise ValueError(
                "5M_cepheid_blue_loop: extras_startup(restart=True) requires "
                f"at least 2 extra_iwork entries, got {len(raw_iwork)}"
            )
        iwork = [int(raw_iwork[0]), int(raw_iwork[1])]
        self._have_crossed_red_edge = iwork[0] != 0
        self._have_crossed_blue_edge = iwork[1] != 0
        self._stored_iwork = list(iwork)

    def extras_check_model(self, state: FieldReadable) -> str:
        """Terminate on entering the 3rd blue-edge crossing (`:89-152`)."""
        x_ctrl = require_field(state, "x_ctrl")
        log_t1, log_l1 = float(x_ctrl[1]), float(x_ctrl[2])
        log_t2, log_l2 = float(x_ctrl[3]), float(x_ctrl[4])
        log_t3, log_l3 = float(x_ctrl[5]), float(x_ctrl[6])
        log_t4, log_l4 = float(x_ctrl[7]), float(x_ctrl[8])
        log_t = _rust.log10(float(require_field(state, "teff")))
        log_l = _rust.log10(float(require_field(state, "surface_l_lsun")))
        _ = int(require_field(state, "model_number"))

        if log_l3 - log_l4 > 0.0:
            red_log_t = log_t4 + (log_l - log_l4) * (log_t3 - log_t4) / (
                log_l3 - log_l4
            )
        else:
            red_log_t = -1.0e99

        if abs(log_l1 - log_l2) > 1.0e-10:
            blue_log_t = log_t2 + (log_l - log_l2) * (log_t1 - log_t2) / (
                log_l1 - log_l2
            )
        else:
            # Exact upstream else-branch constant at :138 (`1d-99`).
            blue_log_t = 1.0e-99

        if log_t > red_log_t and not self._have_crossed_red_edge:
            self._have_crossed_red_edge = True
        if log_t > blue_log_t and not self._have_crossed_blue_edge:
            self._have_crossed_blue_edge = True
        if log_t < blue_log_t and self._have_crossed_blue_edge:
            return "terminate"
        return "keep_going"

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """`store_extra_info` (`:214`): `move_flg` stores each flag as 1 or
        0 (`:258-259, 305-316`); then keep going."""
        self._stored_iwork = [
            1 if self._have_crossed_red_edge else 0,
            1 if self._have_crossed_blue_edge else 0,
        ]
        return "keep_going"


def has_ignited(state: FieldReadable, k: int) -> bool:
    """Test carbon-flame ignition at 0-based cell `k`
    (`star/test_suite/cburn_inward/src/run_star_extras.f90:229-255`).
    """
    co_core_mass = float(require_field(state, "co_core_mass"))
    if co_core_mass <= 0.0:
        return False
    if float(require_field(state, "m")[k]) / constants.MSUN >= co_core_mass:
        return False
    if float(require_field(state, "net_nuclear_energy")[k]) < 0.0:
        return False
    ne_abun = float(require_field(state, "xa_ne20")[k])
    na_abun = float(require_field(state, "xa_na23")[k])
    mg_abun = float(require_field(state, "xa_mg24")[k])
    he_abun = float(require_field(state, "xa_he4")[k])
    return bool(ne_abun > na_abun and na_abun > mg_abun and he_abun < 1.0e-8)


class CburnInwardStarExtras(StarExtras):
    """Inward carbon-flame tracker from
    `star/test_suite/cburn_inward/src/run_star_extras.f90:39-288`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "data_for_extra_history_columns": "extra_history_columns",
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "other_photo_read",
        "extras_finish_step": "extras_finish_step",
        "extras_photo_read": "other_photo_read",
        "extras_photo_write": "other_photo_write",
        "extras_startup": "extras_startup",
        "has_ignited": "extras_finish_step",
        "how_many_extra_history_columns": "extra_history_columns",
    }

    def other_photo_read(
        self, state: FieldReadable, records: list[bytes]
    ) -> dict[str, Any] | None:
        """Restore ignition and flame trackers in part 2 (`:257-271`)."""
        part = int(require_field(state, "x_integer_ctrl")[0])
        if part == 2:
            (
                self._ign_mass,
                self._ign_density,
                self._ign_co_core_mass,
                self._flame_mass,
            ) = _helpers.unpack_photo_records(
                "cburn_inward part 2", records, "<4d"
            )
        else:
            _helpers.unpack_photo_records(
                f"cburn_inward part {part}", records, None
            )
        return None

    def other_photo_write(self, state: FieldReadable) -> list[bytes]:
        """`extras_photo_write`: the ignition and flame values in part 2."""
        if int(require_field(state, "x_integer_ctrl")[0]) != 2:
            return []
        return [
            _helpers.unformatted_record(
                [
                    float(self._ign_mass),
                    float(self._ign_density),
                    float(self._ign_co_core_mass),
                    float(self._flame_mass),
                ]
            )
        ]

    def __init__(self) -> None:
        self._ign_mass = -1.0
        self._ign_density = -1.0
        self._ign_co_core_mass = -1.0
        self._flame_mass = -1.0
        self.testhub_extras: dict[str, float] = {}

    def extras_startup(self, _state: FieldReadable, restart: bool) -> None:
        """Reset ignition trackers when not restarting (`:62-77`)."""
        if not restart:
            self._ign_mass = -1.0
            self._ign_density = -1.0
            self._ign_co_core_mass = -1.0
            self._flame_mass = -1.0

    def extras_finish_step(self, state: FieldReadable) -> str | dict[str, str]:
        """Track inward flame mass and stop at half `ign_mass` (`:181-226`)."""
        if int(require_field(state, "x_integer_ctrl")[0]) == 2:
            nz = int(require_field(state, "nz"))
            flame_cell = -1
            for k in range(nz - 1, -1, -1):
                if has_ignited(state, k):
                    flame_cell = k
                    break
            if flame_cell >= 0:
                m_flame = float(require_field(state, "m")[flame_cell])
                if self._ign_mass < 0.0:
                    self._ign_mass = m_flame
                    self._ign_density = float(
                        require_field(state, "rho")[flame_cell]
                    )
                    self._ign_co_core_mass = float(
                        require_field(state, "co_core_mass")
                    )
                self._flame_mass = m_flame
                if self._ign_mass > 0.0 and m_flame < 0.5 * self._ign_mass:
                    # `s% termination_code = t_extras_finish_step`
                    # (`:218-220`).
                    return {
                        "action": "terminate",
                        "message": "Terminate as flame reached half way",
                        "termination_code_slot": "t_extras_finish_step",
                    }
        return "keep_going"

    def extra_history_columns(
        self, _state: FieldReadable
    ) -> list[tuple[str, float]]:
        """Return the 4 flame-ignition history columns (`:122-150`)."""
        return [
            ("ign_mass", self._ign_mass / constants.MSUN),
            ("log(ign_den)", _rust.safe_log10(self._ign_density)),
            ("ign_co_core_mass", self._ign_co_core_mass),
            ("flame_mass", self._flame_mass / constants.MSUN),
        ]

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Populate `testhub_extras` in part 2 (`:80-107`)."""
        if int(require_field(state, "x_integer_ctrl")[0]) == 2:
            self.testhub_extras = {
                "ign_mass": self._ign_mass / constants.MSUN,
                "ign_log_density": _rust.safe_log10(self._ign_density),
                "ign_co_core_mass": self._ign_co_core_mass,
            }


def flame_properties(
    eps_nuc: Sequence[float], r_arr: Sequence[float]
) -> tuple[float, float]:
    """Compute `(position, width)` in $\\mathrm{cm}$
    (`star/test_suite/conductive_flame/src/run_star_extras.f90:260-287`).
    """
    nz = len(eps_nuc)
    kmax = max(range(nz), key=lambda idx: float(eps_nuc[idx]))
    eps_max = float(eps_nuc[kmax])
    thresh = 0.1 * eps_max
    rtop = 0.0
    for k in range(kmax, -1, -1):
        if float(eps_nuc[k]) < thresh:
            rtop = float(r_arr[k])
            break
    rbot = 0.0
    for k in range(kmax, nz):
        if float(eps_nuc[k]) < thresh:
            rbot = float(r_arr[k])
            break
    return float(r_arr[kmax]), max(0.0, rtop - rbot)


class ConductiveFlameStarExtras(StarExtras):
    """Conductive deflagration-wave tracker from
    `star/test_suite/conductive_flame/src/run_star_extras.f90:39-542`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "build_isothermal_ball": "other_build_initial_model",
        "constant_surface_pt": "other_surface_pt",
        "data_for_extra_history_columns": "extra_history_columns",
        "data_for_extra_history_header_items": "extra_history_header_items",
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "extras_controls",
        "extras_finish_step": "extras_finish_step",
        "extras_photo_read": "other_photo_read",
        "extras_photo_write": "other_photo_write",
        "extras_startup": "extras_startup",
        "flame_properties": "extras_finish_step",
        "how_many_extra_history_columns": "extra_history_columns",
        "how_many_extra_history_header_items": "extra_history_header_items",
    }

    def __init__(self) -> None:
        self.constant_ln_p = 0.0
        self.constant_ln_t = 0.0
        self._flame_r0 = -1.0
        self._flame_t0 = -1.0
        self.testhub_extras: dict[str, float] = {}
        self.within_tolerance: bool | None = None

    def other_photo_write(self, _state: FieldReadable) -> list[bytes]:
        """`extras_photo_write` (`:194-198`): the pinned surface and the
        flame's reference position and time."""
        return [
            _helpers.unformatted_record(
                [
                    self.constant_ln_p,
                    self.constant_ln_t,
                    self._flame_r0,
                    self._flame_t0,
                ]
            )
        ]

    def other_photo_read(
        self, _state: FieldReadable, records: list[bytes]
    ) -> dict[str, Any] | None:
        """Restore pinned surface state and flame anchors (`:185-191`)."""
        (
            self.constant_ln_p,
            self.constant_ln_t,
            self._flame_r0,
            self._flame_t0,
        ) = _helpers.unpack_photo_records("conductive_flame", records, "<4d")
        return None

    def extras_controls(self, _state: FieldReadable) -> None:
        """Register the hooks (`:201-238`). Upstream only sets procedure
        pointers here; `use_other_surface_PT` and
        `use_other_build_initial_model` come from the inlist
        (`inlist_conductive_flame:63, 77`). `other_photo_write` (`:215`) and
        `other_photo_read` (`:214`) handle photo state below.
        """
        return None

    def other_build_initial_model(self, ctx: Any) -> Any:
        """Build the heated isothermal carbon-oxygen ball
        (`build_isothermal_ball`,
        `star/test_suite/conductive_flame/src/run_star_extras.f90:39-149`).
        """
        x_ctrl = ctx.x_ctrl
        nz = int(ctx.x_integer_ctrl[0])
        mstar = float(x_ctrl[0])
        rho_c = float(x_ctrl[1])
        t_c = float(x_ctrl[2])
        if nz < 2 or mstar <= 0.0 or rho_c <= 0.0 or t_c <= 0.0:
            raise ValueError(
                "build_isothermal_ball requires nz >= 2 and positive mstar, "
                "rho_c, t_c"
            )

        chem_id, _iso_names, net_iso = ctx.net_info()
        xa_uni = [0.0] * len(chem_id)
        for iso_name, idx_1 in (("c12", 5), ("o16", 6), ("ne20", 7)):
            pos = net_iso.get(iso_name)
            if pos is None:
                raise ValueError(
                    f"build_isothermal_ball: isotope {iso_name!r} missing from "
                    "initial network"
                )
            xa_uni[int(pos)] = float(x_ctrl[idx_1])

        eos = ctx.eos_dt_get(rho_c, t_c, xa_uni)
        ln_t_bg = float(_rust.safe_log(t_c))
        self.constant_ln_t = ln_t_bg
        self.constant_ln_p = float(eos["ln_pgas"])

        lnd_val = float(_rust.safe_log(rho_c))
        lnd = [lnd_val] * nz
        ln_t = [ln_t_bg] * nz

        r0 = _rust.pow(3.0 / (4.0 * math.pi) * mstar / rho_c, 1.0 / 3.0)
        dr = r0 / float(nz)
        ln_r = [float(_rust.safe_log(float(nz - k) * dr)) for k in range(nz)]

        # Upstream's left-to-right order (`:126, 131`):
        # `4d0*pi*pow(dr,3d0)/3d0*rho_c/s% mstar`.
        dq = [0.0] * nz
        q = [0.0] * nz
        dq[nz - 1] = 4.0 * math.pi * _rust.pow(dr, 3.0) / 3.0 * rho_c / mstar
        q[nz - 1] = dq[nz - 1]
        for k in range(nz - 2, -1, -1):
            rp = _rust.crmath_exp(ln_r[k])
            rm = _rust.crmath_exp(ln_r[k + 1])
            dq[k] = (
                4.0
                * math.pi
                * (_rust.pow(rp, 3.0) - _rust.pow(rm, 3.0))
                / 3.0
                * rho_c
                / mstar
            )
            q[k] = q[k + 1] + dq[k]

        lum = [0.0] * nz
        q_bump = float(x_ctrl[3])
        ln_t_bump = float(_rust.safe_log(float(x_ctrl[4])))
        for k in range(nz - 1, -1, -1):
            if q[k] < q_bump:
                ln_t[k] = ln_t_bump

        xa_grid = [xa_uni[:] for _ in range(nz)]
        return ctx.build_star_model(
            lnd,
            ln_t,
            ln_r,
            lum,
            dq,
            xa_grid,
            m_center=0.0,
            r_center=0.0,
            l_center=0.0,
            v_center=0.0,
            mstar=mstar,
            xmstar=mstar,
        )

    def other_surface_pt(
        self, _state: FieldReadable, _skip_partials: bool
    ) -> dict[str, float]:
        """`constant_surface_PT`: fixed surface `(lnT, lnP)` from
        `build_isothermal_ball` and zero partials (`:152-182`).
        """
        return {
            "lnT_surf": self.constant_ln_t,
            "dlnT_dL": 0.0,
            "dlnT_dlnR": 0.0,
            "dlnT_dlnM": 0.0,
            "dlnT_dlnkap": 0.0,
            "lnP_surf": self.constant_ln_p,
            "dlnP_dL": 0.0,
            "dlnP_dlnR": 0.0,
            "dlnP_dlnM": 0.0,
            "dlnP_dlnkap": 0.0,
        }

    def extras_startup(self, _state: FieldReadable, restart: bool) -> None:
        """Reset flame anchors when not restarting (`:244-257`)."""
        if not restart:
            self._flame_r0 = -1.0
            self._flame_t0 = -1.0

    def extra_history_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, float]]:
        """Return `r_flame` and `l_flame` history columns (`:313-347`)."""
        nz = int(require_field(state, "nz"))
        pos, width = flame_properties(
            require_field(state, "eps_nuc")[:nz], require_field(state, "r")[:nz]
        )
        return [("r_flame", pos), ("l_flame", width)]

    def extra_history_header_items(
        self, state: FieldReadable
    ) -> list[tuple[str, float]]:
        """Return `x_ctrl(1)..x_ctrl(5)` history header items (`:389-425`)."""
        x_ctrl = require_field(state, "x_ctrl")
        return [(f"x_ctrl({i + 1})", float(x_ctrl[i])) for i in range(5)]

    def extras_finish_step(self, state: FieldReadable) -> str | dict[str, str]:
        """Record 30% anchor and stop at 50% domain radius (`:459-496`)."""
        nz = int(require_field(state, "nz"))
        r_arr = require_field(state, "r")[:nz]
        pos, _ = flame_properties(require_field(state, "eps_nuc")[:nz], r_arr)
        r_surf = float(r_arr[0])
        if self._flame_r0 < 0.0 and pos > 0.3 * r_surf:
            self._flame_r0 = pos
            self._flame_t0 = float(require_field(state, "star_age"))
        if pos > 0.5 * r_surf:
            # `s% termination_code = t_xtra1`, `termination_code_str(t_xtra1)`
            # (`:488-489`).
            return {
                "action": "terminate",
                "termination_code_slot": "t_xtra1",
                "termination_code_str": "flame reached halfway point",
            }
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Evaluate flame speed and 10% target tolerances (`:499-542`)."""
        nz = int(require_field(state, "nz"))
        pos, width = flame_properties(
            require_field(state, "eps_nuc")[:nz], require_field(state, "r")[:nz]
        )
        dt_sec = (
            float(require_field(state, "star_age")) - self._flame_t0
        ) * constants.SECYER
        speed = _helpers.fdiv(pos - self._flame_r0, dt_sec)
        self.testhub_extras = {"flame_speed": speed, "flame_width": width}
        x_ctrl = require_field(state, "x_ctrl")
        exp_speed = float(x_ctrl[8])
        exp_width = float(x_ctrl[9])
        self.within_tolerance = not (
            abs(speed - exp_speed) > 0.1 * exp_speed
            or abs(width - exp_width) > 0.1 * exp_width
        )


def _cell_eos_energy_diff(state: FieldReadable, k: int) -> tuple[float, float]:
    """Compute `(dedt_minus_rse, rse_term)` in $\\mathrm{erg\\,g^{-1}}$
    (`star/test_suite/carbon_kh/src/run_star_extras.f90:215-220, 246-249`).
    """
    de = float(require_field(state, "energy")[k]) - float(
        require_field(state, "energy_start")[k]
    )
    term_t = (
        0.5
        * (
            float(require_field(state, "t_start")[k])
            * float(require_field(state, "cv_start")[k])
            + float(require_field(state, "t")[k])
            * float(require_field(state, "cv")[k])
        )
        * float(require_field(state, "dxh_lnt")[k])
    )
    term_rho = (
        0.5
        * (
            float(require_field(state, "rho_start")[k])
            * float(require_field(state, "de_drho_start")[k])
            + float(require_field(state, "rho")[k])
            * float(require_field(state, "de_drho")[k])
        )
        * float(require_field(state, "dxh_lnd")[k])
    )
    return (de - term_t) - term_rho, -term_t - term_rho


def in_eos_blend(state: FieldReadable, k: int) -> bool:
    """Test whether 0-based cell `k` lies in an EOS blend
    (`star/test_suite/carbon_kh/src/run_star_extras.f90:262-274`).
    """
    fracs = (
        float(require_field(state, "eos_frac_opal_scvh")[k]),
        float(require_field(state, "eos_frac_helm")[k]),
        float(require_field(state, "eos_frac_skye")[k]),
        float(require_field(state, "eos_frac_pc")[k]),
        float(require_field(state, "eos_frac_cms")[k]),
        float(require_field(state, "eos_frac_free_eos")[k]),
    )
    return any(0.0 < val < 1.0 for val in fracs)


class CarbonKhStarExtras(StarExtras):
    """Kelvin-Helmholtz EOS-blend energy residual tracker from
    `star/test_suite/carbon_kh/src/run_star_extras.f90:40-275`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "data_for_extra_history_columns": "extra_history_columns",
        "data_for_extra_profile_columns": "extra_profile_columns",
        "extras_controls": "other_photo_read",
        "extras_finish_step": "extras_finish_step",
        "extras_photo_read": "other_photo_read",
        "extras_photo_write": "other_photo_write",
        "extras_startup": "extras_startup",
        "how_many_extra_history_columns": "extra_history_columns",
        "how_many_extra_profile_columns": "extra_profile_columns",
        "in_eos_blend": "extras_finish_step",
    }

    def __init__(self) -> None:
        self._e_res_err_step = 0.0
        self._e_res_err_run = 0.0
        self._e_eos_err_step = 0.0
        self._e_eos_err_run = 0.0
        self._e_eos_err_step_blend = 0.0
        self._e_eos_err_run_blend = 0.0

    def other_photo_write(self, _state: FieldReadable) -> list[bytes]:
        """`extras_photo_write` (`:50-55`): the six energy-error sums."""
        return [
            _helpers.unformatted_record(
                [
                    self._e_res_err_step,
                    self._e_res_err_run,
                    self._e_eos_err_step,
                    self._e_eos_err_run,
                    self._e_eos_err_step_blend,
                    self._e_eos_err_run_blend,
                ]
            )
        ]

    def other_photo_read(
        self, _state: FieldReadable, records: list[bytes]
    ) -> dict[str, Any] | None:
        """Restore the six energy-error sums (`:40-47`)."""
        (
            self._e_res_err_step,
            self._e_res_err_run,
            self._e_eos_err_step,
            self._e_eos_err_run,
            self._e_eos_err_step_blend,
            self._e_eos_err_run_blend,
        ) = _helpers.unpack_photo_records("carbon_kh", records, "<6d")
        return None

    def extras_startup(self, _state: FieldReadable, restart: bool) -> None:
        """Zero accumulators when not restarting (`:82-102`)."""
        if not restart:
            self._e_res_err_step = 0.0
            self._e_res_err_run = 0.0
            self._e_eos_err_step = 0.0
            self._e_eos_err_run = 0.0
            self._e_eos_err_step_blend = 0.0
            self._e_eos_err_run_blend = 0.0

    def extras_start_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`extras_start_step = 0`, `:117-126`)."""
        return "keep_going"

    def extras_finish_step(self, state: FieldReadable) -> str:
        """Accumulate step and cumulative EOS energy errors (`:227-259`)."""
        nz = int(require_field(state, "nz"))
        ergs_error = require_field(state, "ergs_error")
        dm = require_field(state, "dm")
        e_res = 0.0
        e_eos = 0.0
        e_eos_blend = 0.0
        for k in range(nz):
            e_res += float(ergs_error[k])
            diff_k, _ = _cell_eos_energy_diff(state, k)
            cell_err = float(dm[k]) * diff_k
            e_eos += cell_err
            if in_eos_blend(state, k):
                e_eos_blend += cell_err
        self._e_res_err_step = e_res
        self._e_eos_err_step = e_eos
        self._e_eos_err_step_blend = e_eos_blend
        self._e_res_err_run += e_res
        self._e_eos_err_run += e_eos
        self._e_eos_err_run_blend += e_eos_blend
        return "keep_going"

    def extra_history_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, float]]:
        """Return the 6 relative EOS/residual history columns (`:141-181`)."""
        e_end = float(require_field(state, "total_energy_end"))
        return [
            ("rel_e_res_err_step", _helpers.fdiv(self._e_res_err_step, e_end)),
            ("rel_e_res_err_run", _helpers.fdiv(self._e_res_err_run, e_end)),
            ("rel_e_eos_err_step", _helpers.fdiv(self._e_eos_err_step, e_end)),
            ("rel_e_eos_err_run", _helpers.fdiv(self._e_eos_err_run, e_end)),
            (
                "rel_e_eos_err_step_blend",
                _helpers.fdiv(self._e_eos_err_step_blend, e_end),
            ),
            (
                "rel_e_eos_err_run_blend",
                _helpers.fdiv(self._e_eos_err_run_blend, e_end),
            ),
        ]

    def extra_profile_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, list[float]]]:
        """Return the 4 EOS-fraction and energy profile columns (`:184-223`)."""
        nz = int(require_field(state, "nz"))
        dt = float(require_field(state, "dt"))
        helm = [
            float(require_field(state, "eos_frac_helm")[k]) for k in range(nz)
        ]
        free_eos = [
            float(require_field(state, "eos_frac_free_eos")[k])
            for k in range(nz)
        ]
        eps_eos: list[float] = []
        rse_grav: list[float] = []
        for k in range(nz):
            diff_k, rse_k = _cell_eos_energy_diff(state, k)
            eps_eos.append(diff_k * dt)
            rse_grav.append(rse_k * dt)
        return [
            ("eos_frac_HELM", helm),
            ("eos_frac_FreeEOS", free_eos),
            ("eps_eos", eps_eos),
            ("rse_eps_grav", rse_grav),
        ]


def gamma1_integral(state: FieldReadable) -> float:
    """Compute pressure-weighted $\\Gamma_1 - 4/3$ integral
    (`star/test_suite/pisn/src/run_star_extras.f90:161-177`).
    """
    nz = int(require_field(state, "nz"))
    peos = require_field(state, "peos")
    dm = require_field(state, "dm")
    rho = require_field(state, "rho")
    gamma1 = require_field(state, "gamma1")
    integral_norm = 0.0
    gamma1_int = 0.0
    four_thirds = 4.0 / 3.0
    for k in range(nz):
        # `integral_norm + Peos(k)*dm(k)/rho(k)` and
        # `gamma1_integral + (gamma1(k)-4/3)*Peos(k)*dm(k)/rho(k)`, each
        # product and quotient left to right as in Fortran (`:171-173`).
        integral_norm += float(peos[k]) * float(dm[k]) / float(rho[k])
        gamma1_int += (
            (float(gamma1[k]) - four_thirds)
            * float(peos[k])
            * float(dm[k])
            / float(rho[k])
        )
    # Exact upstream denominator guard `max(1d-99, integral_norm)` (:175).
    return gamma1_int / max(1.0e-99, integral_norm)


class PisnStarExtras(StarExtras):
    """Pair-instability pressure-weighted $\\langle\\Gamma_1 - 4/3\\rangle$ and
    unbinding hooks from `star/test_suite/pisn/src/run_star_extras.f90:30-272`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "data_for_extra_history_columns": "extra_history_columns",
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "extras_controls",
        "extras_finish_step": "extras_finish_step",
        "extras_photo_read": "other_photo_read",
        "extras_photo_write": "other_photo_write",
        "extras_start_step": "extras_start_step",
        "extras_startup": "extras_startup",
        "gamma1_integral": "extra_history_columns",
        "how_many_extra_history_columns": "extra_history_columns",
        # Installed as `other_remove_surface` (`:56`) but never called:
        # `use_other_remove_surface` defaults to `.false.`
        # (`star/defaults/controls.defaults`), `:57` is commented out, and
        # no `pisn` inlist sets it.
        "remove_ejecta_one_cell_per_step": "inert",
    }

    def other_photo_read(
        self, state: FieldReadable, records: list[bytes]
    ) -> dict[str, Any] | None:
        """Restore `gamma1_cntr_pulse_start` in part 7 (`:241-255`)."""
        part = int(require_field(state, "x_integer_ctrl")[0])
        if part == 7:
            (self._gamma1_cntr_pulse_start,) = _helpers.unpack_photo_records(
                "pisn part 7", records, "<d"
            )
        else:
            _helpers.unpack_photo_records(f"pisn part {part}", records, None)
        return None

    def other_photo_write(self, state: FieldReadable) -> list[bytes]:
        """`extras_photo_write`: `gamma1_cntr_pulse_start` in part 7."""
        if int(require_field(state, "x_integer_ctrl")[0]) != 7:
            return []
        return [
            _helpers.unformatted_record([float(self._gamma1_cntr_pulse_start)])
        ]

    def __init__(self) -> None:
        self._gamma1_cntr_pulse_start = _DBL_HUGE
        self.testhub_extras: dict[str, float] = {}

    def extras_controls(self, state: FieldReadable) -> None:
        """Require `other_remove_surface` when enabled (`:40-62`)."""
        if bool(require_field(state, "use_other_remove_surface")):
            raise NotImplementedError(
                "pisn: extras_controls registers other_remove_surface (:56), "
                "which spyres-star StarExtras does not expose (#153)"
            )

    def other_remove_surface(self, state: FieldReadable) -> None:
        """Guard `remove_ejecta_one_cell_per_step` surface cut (`:65-77`)."""
        if (
            float(require_field(state, "star_ejecta_mass"))
            > 0.1 * constants.MSUN
        ):
            raise NotImplementedError(
                "pisn: remove_ejecta_one_cell_per_step (:65-77) calls "
                "star_remove_surface_at_cell_k, which spyres-star does not "
                "implement (#153)"
            )

    def extras_startup(self, _state: FieldReadable, restart: bool) -> None:
        """Reset `gamma1_cntr_pulse_start` when not restarting (`:80-94`)."""
        if not restart:
            self._gamma1_cntr_pulse_start = _DBL_HUGE

    def extra_history_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, float]]:
        """Return `integral_gamma1` history column (`:132-158`)."""
        return [("integral_gamma1", gamma1_integral(state))]

    def extras_start_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:207-210`)."""
        return "keep_going"

    def extras_finish_step(self, state: FieldReadable) -> str | dict[str, str]:
        """Stop when `total_energy > 0` and capture pulse onset (`:213-238`)."""
        result: str | dict[str, str] = "keep_going"
        if float(require_field(state, "total_energy")) > 0.0:
            # `termination_code_str(t_xtra1)`, `s% termination_code = t_xtra1`
            # (`:225-229`; `#579`).
            result = {
                "action": "terminate",
                "termination_code_slot": "t_xtra1",
                "termination_code_str": "Star is unbound",
            }
        if int(require_field(state, "x_integer_ctrl")[0]) == 7:
            if (
                self._gamma1_cntr_pulse_start > 1.0e50
                and gamma1_integral(state) < 0.0
            ):
                nz = int(require_field(state, "nz"))
                self._gamma1_cntr_pulse_start = float(
                    require_field(state, "gamma1")[nz - 1]
                ) - (4.0 / 3.0)
        return result

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Record `gamma1_cntr_pulse_start` in part 7 (`:97-117`)."""
        if int(require_field(state, "x_integer_ctrl")[0]) == 7:
            self.testhub_extras["gamma1_cntr_pulse_start"] = (
                self._gamma1_cntr_pulse_start
            )
            print(
                f"gamma1_cntr_pulse_start {self._gamma1_cntr_pulse_start:.16e}",
                flush=True,
            )


class AdjustNetStarExtras(StarExtras):
    """Post-evolution network species recorder from
    `star/test_suite/adjust_net/src/run_star_extras.f90:38-172`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_after_evolve": "extras_after_evolve",
    }

    def __init__(self) -> None:
        self.testhub_extras: dict[str, float] = {}

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Record `num_isos = s% species` when `x_integer_ctrl(1) == 2`
        (`:69-92`).
        """
        if int(require_field(state, "x_integer_ctrl")[0]) == 2:
            self.testhub_extras["num_isos"] = float(
                int(require_field(state, "species"))
            )
