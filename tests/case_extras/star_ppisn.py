# SPDX-License-Identifier: GPL-3.0-or-later
r"""Upstream pulsational pair-instability supernova (`ppisn`) Brott wind,
`mstar_dot` limiter, Fabry+2022 Roche distortion, escape-velocity opacity
override, and 22-column hydro/ejecta history `StarExtras` port (`#231`).

Covers:
- `star/test_suite/ppisn/src/run_star_extras.f90:38-1381`
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import Any, ClassVar

from spyres import _rust, constants
from spyres import math as fm_math
from spyres.extras import FieldReadable, StarExtras
from tests.case_extras import _helpers
from tests.case_extras._helpers import fortran_sum, get_field, require_field

_LOG_TERM_POWER: float = 5.626


def compute_gamma1_integral(
    pgas: Sequence[float],
    prad: Sequence[float],
    dm: Sequence[float],
    rho: Sequence[float],
    gamma1: Sequence[float],
) -> float:
    r"""Evaluate pressure-weighted $\langle\Gamma_1 - 4/3\rangle$
    (`star/test_suite/ppisn/src/run_star_extras.f90:934-941, 1104-1111`).
    """
    integral_norm = 0.0
    gamma1_int = 0.0
    four_thirds = 4.0 / 3.0
    for k in range(len(dm)):
        p_k = float(pgas[k]) + float(prad[k])
        integral_norm = integral_norm + p_k * float(dm[k]) / float(rho[k])
        # Fortran evaluates `(gamma1 - 4/3)*(Pgas + Prad)*dm/rho` left to
        # right.
        gamma1_int = gamma1_int + (
            float(gamma1[k]) - four_thirds
        ) * p_k * float(dm[k]) / float(rho[k])
    return gamma1_int / max(1.0e-99, integral_norm)


def eval_roche_fp_ft(
    aw: float,
    r: float,
    q_k: float,
    *,
    u_flag: bool,
    w_div_wc_flag: bool,
) -> dict[str, float]:
    r"""Evaluate Fabry et al. (2022) Roche geometry factors (`fp`, `ft`,
    `dfp_daw`, `dft_daw`, `r_polar`, `r_equatorial`)
    (`star/test_suite/ppisn/src/run_star_extras.f90:335-406`).
    """
    w = float(aw)
    w2 = w * w
    w4 = w2 * w2
    w6 = w4 * w2
    w_pow = _rust.pow(w, _LOG_TERM_POWER)
    dw_pow = (
        _LOG_TERM_POWER * _rust.pow(w, _LOG_TERM_POWER - 1.0)
        if w > 0.0
        else 0.0
    )
    one_minus_wpow = 1.0 - w_pow
    w_log_term = float(fm_math.log(one_minus_wpow))
    dw_log_term = _helpers.fdiv(-dw_pow, one_minus_wpow)

    a_omega = 1.0 + 0.3293 * w4 - 0.4926 * w6 - 0.5560 * w_log_term
    da_omega = (
        4.0 * 0.3293 * w * w2 - 6.0 * 0.4926 * w * w4 - 0.5560 * dw_log_term
    )

    two_thirds = constants.TWO_THIRDS
    fp_num = 1.0 - two_thirds * w2 - 0.2133 * w4 - 0.1068 * w6
    dfp_num = (
        -2.0 * two_thirds * w - 4.0 * 0.2133 * w * w2 - 6.0 * 0.1068 * w * w4
    )
    ft_num = 1.0 - 0.07955 * w4 - 0.2322 * w6
    dft_num = -4.0 * 0.07955 * w * w2 - 6.0 * 0.2322 * w * w4

    fp_val = fp_num / a_omega
    dfp_val = (dfp_num * a_omega - fp_num * da_omega) / (a_omega * a_omega)
    ft_val = ft_num / a_omega
    dft_val = (dft_num * a_omega - ft_num * da_omega) / (a_omega * a_omega)

    re_fac = 1.0 + constants.ONE_SIXTH * w2 - 0.005124 * w4 + 0.06562 * w6
    r_eq = r * re_fac
    r_pol = r_eq / (1.0 + 0.5 * w2)
    r_eq = max(r_eq, r)
    r_pol = min(r_pol, r)

    dfp_out = dfp_val if w_div_wc_flag else 0.0
    dft_out = dft_val if w_div_wc_flag else 0.0
    if u_flag:
        if q_k > 0.999:
            fp_val, ft_val = 1.0, 1.0
            dfp_out, dft_out = 0.0, 0.0
        elif q_k > 0.998:
            alpha = 1.0 - (q_k - 0.998) / 1.0e-3
            fp_val = fp_val * alpha + (1.0 - alpha)
            ft_val = ft_val * alpha + (1.0 - alpha)
            dfp_out *= alpha
            dft_out *= alpha

    return {
        "fp": fp_val,
        "ft": ft_val,
        "dfp_daw": dfp_out,
        "dft_daw": dft_out,
        "r_polar": r_pol,
        "r_equatorial": r_eq,
    }


_LX_HYDRO_ON = 0
_LX_HYDRO_HAS_BEEN_ON = 1
_LX_HAVE_SAVED_GAMMA_PROF = 2
_LX_HAVE_REACHED_GAMMA_LIMIT = 3
_LX_HE_ZAMS = 4

_X_TIME_START_PULSE = 0
_X_DYN_TIME = 1
_X_GAMMA_INT_BOUND = 2
_X_TIME_SINCE_FIRST_GAMMA_ZERO = 3
_X_STAR_AGE_AT_RELAX = 7

_IX_STEPS_MET_RELAX_COND = 0
_IX_NUM_RELAXATIONS = 1
_IX_STEPS_SINCE_RELAX = 2
_IX_STEPS_SINCE_HYDRO_ON = 3


class PpisnStarExtras(StarExtras):
    """Brott et al. (2011) wind (`Z_solar = 0.0142`), `mstar_dot` 5%-per-step
    damper, 22-column ejecta/core history, and pulse-relaxation hooks from
    `star/test_suite/ppisn/src/run_star_extras.f90:38-1381`.
    """

    supports_photo_xtra: ClassVar[bool] = True

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_controls": "extras_controls",
        "extras_startup": "extras_startup",
        "extras_start_step": "extras_start_step",
        "extras_finish_step": "extras_finish_step",
        "brott_wind": "other_wind",
        "my_adjust_mdot": "other_adjust_mdot",
        "my_before_struct_burn_mix": "other_before_struct_burn_mix",
        "my_other_kap_get": "other_kap_get",
        "how_many_extra_history_columns": "extra_history_columns",
        "data_for_extra_history_columns": "extra_history_columns",
        "how_many_extra_profile_columns": "extra_profile_columns",
        "data_for_extra_profile_columns": "extra_profile_columns",
        # `use_other_eval_fp_ft = .false.` in `inlist_ppisn`.
        "my_other_eval_fp_ft": "inert",
        "re_from_rpsi_factor": "inert",
        # A binary hook the single-star run never calls.
        "null_binary_controls": "inert",
    }

    def __init__(self) -> None:
        self.lx_hydro_on = False
        self.lx_hydro_has_been_on = False
        self.lx_have_saved_gamma_prof = False
        self.lx_have_reached_gamma_limit = False
        self.lx_he_zams = False
        self.x_time_start_pulse = -1.0
        self.x_dyn_time = -1.0
        self.x_gamma_int_bound = -1.0
        self.x_time_since_first_gamma_zero = 0.0
        self.x_star_age_at_relax = -1.0
        self.ix_steps_met_relax_cond = 0
        self.ix_num_relaxations = 0
        self.ix_steps_since_relax = 0
        self.ix_steps_since_hydro_on = 0
        self.stop_100d_after_pulse = False
        self.in_inlist_pulses = False
        self.num_steps_before_relax = 0
        self.ctrl_params: dict[str, float] = {}
        self._step: dict[str, Any] = {}

    def extras_controls(self, state: FieldReadable) -> None:
        """Cache `x_ctrl(1:17)` and guard `other_kap_get` / `other_eval_fp_ft`
        (`:108-168`).
        """
        x_ctrl = require_field(state, "x_ctrl")
        self.ctrl_params = {
            "min_gamma_sub_43_for_hydro": float(x_ctrl[0]),
            "max_v_for_pulse": float(x_ctrl[1]),
            "q_for_dyn_ts": float(x_ctrl[2]),
            "num_dyn_ts_for_relax": float(x_ctrl[3]),
            "q_for_relax_check": float(x_ctrl[4]),
            "max_v_for_relax": float(x_ctrl[5]),
            "max_machn_for_relax": float(x_ctrl[6]),
            "max_lneu_for_relax": float(x_ctrl[7]),
            "max_lnuc_for_relax": float(x_ctrl[8]),
            "max_dt_before_pulse": float(x_ctrl[9]),
            "max_lneu_for_mass_loss": float(x_ctrl[10]),
            "delta_lglnuc_limit": float(x_ctrl[11]),
            "max_lphoto_for_lglnuc_limit": float(x_ctrl[12]),
            "max_lphoto_for_lglnuc_limit2": float(x_ctrl[13]),
            "logt_for_v_flag": float(x_ctrl[14]),
            "loglneu_for_v_flag": float(x_ctrl[15]),
            "vsurf_for_fixed_bc": float(x_ctrl[16]),
            "delta_lgrho_cntr_hard_limit": float(
                require_field(state, "delta_lgrho_cntr_hard_limit")
            ),
            "dt_div_min_dr_div_cs_limit": float(
                require_field(state, "dt_div_min_dr_div_cs_limit")
            ),
        }
        self.num_steps_before_relax = int(
            require_field(state, "x_integer_ctrl")[0]
        )
        self.stop_100d_after_pulse = bool(
            require_field(state, "x_logical_ctrl")[0]
        )
        self.in_inlist_pulses = bool(require_field(state, "x_logical_ctrl")[1])
        if bool(require_field(state, "use_other_eval_fp_ft")):
            raise NotImplementedError(
                "ppisn: extras_controls registers s% other_eval_fp_ft => "
                "my_other_eval_fp_ft (:135, 335-406), which spyres-star "
                "StarExtras does not expose (#159)"
            )

    def other_wind(
        self,
        state: FieldReadable,
        l_surf: float,
        m_surf: float,
        r_surf: float,
        t_surf: float,
    ) -> float:
        r"""Evaluate `brott_wind` in $M_\odot\,\mathrm{yr^{-1}}$ using Asplund
        et al. (2009) $Z_\odot = 0.0142$ (`:170-314`).
        """
        lsun = constants.LSUN
        msun = constants.MSUN
        l1 = float(l_surf)
        m1 = float(m_surf)
        r1 = float(r_surf)
        t1 = float(t_surf)
        xs = float(require_field(state, "surface_h1"))
        _ = float(require_field(state, "surface_he4"))
        z_div_z_solar = float(require_field(state, "zbase")) / 0.0142
        log_z = _rust.log10(z_div_z_solar)
        teff_jump = 1.0e3 * (61.2 + 2.59 * (-13.636 + 0.889 * log_z))

        if t1 > 27500.0:
            alfa = 1.0
        elif t1 < 22500.0:
            alfa = 0.0
        else:
            dt_jump = 100.0
            if t1 > teff_jump + dt_jump:
                alfa = 1.0
            elif t1 < teff_jump - dt_jump:
                alfa = 0.0
            else:
                alfa = (t1 - (teff_jump - dt_jump)) / (2.0 * dt_jump)

        if alfa > 0.0:
            vinf_div_vesc = 2.6 * _rust.pow(z_div_z_solar, 0.13)
            log_t = _rust.log10(t1 / 4.0e4)
            log_mdot = (
                -6.697
                + 2.194 * _rust.log10(l1 / lsun / 1.0e5)
                - 1.313 * _rust.log10(m1 / msun / 30.0)
                - 1.226 * _rust.log10(vinf_div_vesc / 2.0)
                + 0.933 * log_t
                - 10.92 * (log_t * log_t)
                + 0.85 * log_z
            )
            w1 = _rust.exp10(log_mdot)
        else:
            w1 = 0.0

        if alfa < 1.0:
            vinf_div_vesc = 1.3 * _rust.pow(z_div_z_solar, 0.13)
            log_mdot = (
                -6.688
                + 2.210 * _rust.log10(l1 / lsun / 1.0e5)
                - 1.339 * _rust.log10(m1 / msun / 30.0)
                - 1.601 * _rust.log10(vinf_div_vesc / 2.0)
                + 1.07 * _rust.log10(t1 / 2.0e4)
                + 0.85 * log_z
            )
            w2 = _rust.exp10(log_mdot)
        else:
            w2 = 0.0

        vink_wind = alfa * w1 + (1.0 - alfa) * w2
        nieu_wind = _rust.exp10(
            -14.02
            + 1.24 * _rust.log10(l1 / lsun)
            + 0.16 * _rust.log10(m1 / msun)
            + 0.81 * _rust.log10(r1 / constants.RSUN)
            + 0.85 * log_z
        )
        hamann_wind = (
            _rust.exp10(
                -11.95 + 1.5 * _rust.log10(l1 / lsun) - 2.85 * xs + 0.85 * log_z
            )
            / 10.0
        )

        if t1 < teff_jump:
            return max(vink_wind, nieu_wind)
        alfa_hi = 0.0
        if xs > 0.7:
            alfa_hi = 1.0
        elif 0.4 < xs < 0.7:
            alfa_hi = (xs - 0.4) / 0.3
        return alfa_hi * vink_wind + (1.0 - alfa_hi) * hamann_wind

    def other_adjust_mdot(
        self, state: FieldReadable, current_mdot: float
    ) -> float:
        r"""Clamp `mstar_dot` within $\pm 5\%$ of `mstar_dot_old` when
        `generations > 2` (`:316-333`).
        """
        mdot = float(current_mdot)
        if int(require_field(state, "generations")) > 2:
            mdot_old = float(require_field(state, "mstar_dot_old"))
            if abs(mdot) > 1.05 * abs(mdot_old):
                return 1.05 * mdot_old
            if abs(mdot) < 0.95 * abs(mdot_old):
                return 0.95 * mdot_old
        return mdot

    def _sync_from_state(self, state: FieldReadable) -> None:
        ix = get_field(state, "ixtra")
        if ix is not None and len(ix) >= 4:
            self.ix_steps_met_relax_cond = int(ix[_IX_STEPS_MET_RELAX_COND])
            self.ix_num_relaxations = int(ix[_IX_NUM_RELAXATIONS])
            self.ix_steps_since_relax = int(ix[_IX_STEPS_SINCE_RELAX])
            self.ix_steps_since_hydro_on = int(ix[_IX_STEPS_SINCE_HYDRO_ON])
        x = get_field(state, "xtra")
        if x is not None and len(x) >= 8:
            self.x_time_start_pulse = float(x[_X_TIME_START_PULSE])
            self.x_dyn_time = float(x[_X_DYN_TIME])
            self.x_gamma_int_bound = float(x[_X_GAMMA_INT_BOUND])
            self.x_time_since_first_gamma_zero = float(
                x[_X_TIME_SINCE_FIRST_GAMMA_ZERO]
            )
            self.x_star_age_at_relax = float(x[_X_STAR_AGE_AT_RELAX])
        lx = get_field(state, "lxtra")
        if lx is not None and len(lx) >= 5:
            self.lx_hydro_on = bool(lx[_LX_HYDRO_ON])
            self.lx_hydro_has_been_on = bool(lx[_LX_HYDRO_HAS_BEEN_ON])
            self.lx_have_saved_gamma_prof = bool(lx[_LX_HAVE_SAVED_GAMMA_PROF])
            self.lx_have_reached_gamma_limit = bool(
                lx[_LX_HAVE_REACHED_GAMMA_LIMIT]
            )
            self.lx_he_zams = bool(lx[_LX_HE_ZAMS])

    def _xtra_payload(self, state: FieldReadable) -> dict[str, Any]:
        ixtra = [int(v) for v in get_field(state, "ixtra", [0] * 30)]
        xtra = [float(v) for v in get_field(state, "xtra", [0.0] * 30)]
        lxtra = [bool(v) for v in get_field(state, "lxtra", [False] * 30)]
        ixtra[_IX_STEPS_MET_RELAX_COND] = self.ix_steps_met_relax_cond
        ixtra[_IX_NUM_RELAXATIONS] = self.ix_num_relaxations
        ixtra[_IX_STEPS_SINCE_RELAX] = self.ix_steps_since_relax
        ixtra[_IX_STEPS_SINCE_HYDRO_ON] = self.ix_steps_since_hydro_on
        xtra[_X_TIME_START_PULSE] = self.x_time_start_pulse
        xtra[_X_DYN_TIME] = self.x_dyn_time
        xtra[_X_GAMMA_INT_BOUND] = self.x_gamma_int_bound
        xtra[_X_TIME_SINCE_FIRST_GAMMA_ZERO] = (
            self.x_time_since_first_gamma_zero
        )
        xtra[_X_STAR_AGE_AT_RELAX] = self.x_star_age_at_relax
        lxtra[_LX_HYDRO_ON] = self.lx_hydro_on
        lxtra[_LX_HYDRO_HAS_BEEN_ON] = self.lx_hydro_has_been_on
        lxtra[_LX_HAVE_SAVED_GAMMA_PROF] = self.lx_have_saved_gamma_prof
        lxtra[_LX_HAVE_REACHED_GAMMA_LIMIT] = self.lx_have_reached_gamma_limit
        lxtra[_LX_HE_ZAMS] = self.lx_he_zams
        return {"ixtra": ixtra, "xtra": xtra, "lxtra": lxtra}

    def _xtra_upd(self, state: FieldReadable) -> dict[str, Any]:
        return {"op": "updates", "updates": self._xtra_payload(state)}

    def extras_startup(
        self, state: FieldReadable, restart: bool
    ) -> dict[str, Any] | None:
        """Reset `lxtra`/`xtra`/`ixtra` on cold start or re-read hydro
        inlists on restart (`:495-542`).

        The `pg%` interval writes (`:521-522`) only throttle `pgstar`. On a
        photo restart, `read_star_photo` populates `ixtra`/`xtra`/`lxtra` on
        the model before calling this hook, which syncs them onto `self` and
        re-reads `inlist_hydro_on`, `inlist_hydro_off`, and
        `inlist_after_first_pulse` per `lx_hydro_on` / `lx_hydro_has_been_on`.
        """
        if restart:
            self._sync_from_state(state)
            ops: list[dict[str, Any]] = []
            if self.lx_hydro_on:
                ops.append(
                    {"op": "read_controls", "filename": "inlist_hydro_on"}
                )
                ops.append({"op": "set_u_flag", "value": True})
            elif self.lx_hydro_has_been_on:
                ops.append(
                    {"op": "read_controls", "filename": "inlist_hydro_off"}
                )
            if self.lx_hydro_has_been_on:
                ops.append(
                    {
                        "op": "read_controls",
                        "filename": "inlist_after_first_pulse",
                    }
                )
            return {"ops": ops} if ops else None
        self.lx_hydro_on = False
        self.lx_hydro_has_been_on = False
        self.lx_have_saved_gamma_prof = False
        self.lx_have_reached_gamma_limit = False
        self.lx_he_zams = False
        self.x_time_start_pulse = -1.0
        self.x_dyn_time = -1.0
        self.x_gamma_int_bound = -1.0
        self.x_time_since_first_gamma_zero = 0.0
        self.ix_steps_met_relax_cond = 0
        self.ix_num_relaxations = 0
        self.ix_steps_since_relax = 0
        self.ix_steps_since_hydro_on = 0
        self.x_star_age_at_relax = -1.0
        return self._xtra_payload(state)

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:559-570`)."""
        return "keep_going"

    def extra_history_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, float]]:
        """Evaluate all 22 extra history columns (`:573-738`)."""
        nz = int(require_field(state, "nz"))
        u_flag = bool(require_field(state, "u_flag"))
        rot_flag = bool(require_field(state, "rotation_flag"))
        r_arr = require_field(state, "r")
        q_arr = require_field(state, "q")
        m_arr = require_field(state, "m")
        x_arr = require_field(state, "x")
        y_arr = require_field(state, "y")
        cgrav = require_field(state, "cgrav")
        dm_arr = require_field(state, "dm")
        dm_bar = require_field(state, "dm_bar")
        energy = require_field(state, "energy")
        rsun = constants.RSUN
        msun = constants.MSUN

        u_arr = require_field(state, "u") if u_flag else ()
        max_vel = max(float(u_arr[k]) for k in range(nz)) if u_flag else 0.0
        min_vel = min(float(u_arr[k]) for k in range(nz)) if u_flag else 0.0
        ix_arr = get_field(state, "ixtra")
        x_arr_xtra = get_field(state, "xtra")
        relax_count = (
            int(ix_arr[_IX_NUM_RELAXATIONS])
            if ix_arr is not None and len(ix_arr) > _IX_NUM_RELAXATIONS
            else self.ix_num_relaxations
        )
        gamma_int_bound = (
            float(x_arr_xtra[_X_GAMMA_INT_BOUND])
            if x_arr_xtra is not None and len(x_arr_xtra) > _X_GAMMA_INT_BOUND
            else self.x_gamma_int_bound
        )
        time_since_gamma_zero = (
            float(x_arr_xtra[_X_TIME_SINCE_FIRST_GAMMA_ZERO])
            if x_arr_xtra is not None
            and len(x_arr_xtra) > _X_TIME_SINCE_FIRST_GAMMA_ZERO
            else self.x_time_since_first_gamma_zero
        )
        yr_since_coll = time_since_gamma_zero / constants.SECYER

        log_r_098 = -100.0
        log_r_095 = -100.0
        log_r_090 = -100.0
        he_core = -100.0
        co_core = 0.0
        log_r_100 = _rust.log10(float(r_arr[0]) / rsun)
        for k in range(nz):
            q_k = float(q_arr[k])
            if q_k < 0.98 and log_r_098 == -100.0:
                log_r_098 = _rust.log10(float(r_arr[k]) / rsun)
            elif q_k < 0.95 and log_r_095 == -100.0:
                log_r_095 = _rust.log10(float(r_arr[k]) / rsun)
            elif q_k < 0.9 and log_r_090 == -100.0:
                log_r_090 = _rust.log10(float(r_arr[k]) / rsun)
            if he_core < 0.0 and float(x_arr[k]) < 0.01:
                he_core = float(m_arr[k]) / msun
            if co_core <= 0.0 and float(y_arr[k]) < 0.01:
                co_core = float(m_arr[k]) / msun

        k_1 = 1
        if u_flag:
            k_scan = 0
            for idx_1 in range(nz, 0, -1):
                idx0 = idx_1 - 1
                v_esc = math.sqrt(
                    2.0
                    * float(cgrav[idx0])
                    * float(m_arr[idx0])
                    / float(r_arr[idx0])
                )
                if float(u_arr[idx0]) > v_esc:
                    k_scan = idx_1
                    break
            k_1 = 1 if k_scan == 0 else k_scan

        if not rot_flag:
            total_j = 0.0
            total_j_bel = 0.0
        else:
            j_rot = require_field(state, "j_rot")
            # `dot_product`
            # (`star/test_suite/ppisn/src/run_star_extras.f90:705-706`)
            # accumulates left to right; Python's builtin `sum` is
            # compensated since 3.12.
            total_j = fortran_sum(
                float(dm_bar[i]) * float(j_rot[i]) for i in range(nz)
            )
            total_j_bel = fortran_sum(
                float(dm_bar[i]) * float(j_rot[i]) for i in range(k_1 - 1, nz)
            )

        k0_idx = k_1 - 1
        log_r_vesc = _rust.log10(float(r_arr[k0_idx]) / rsun)
        m_below_vesc = float(m_arr[k0_idx]) / msun
        q_vesc = float(q_arr[k0_idx])
        log_r_vesc_098 = -100.0
        log_r_vesc_095 = -100.0
        log_r_vesc_090 = -100.0
        for i in range(k0_idx, nz):
            ratio = _helpers.fdiv(float(q_arr[i]), q_vesc)
            if ratio < 0.98 and log_r_vesc_098 == -100.0:
                log_r_vesc_098 = _rust.log10(float(r_arr[i]) / rsun)
            elif ratio < 0.95 and log_r_vesc_095 == -100.0:
                log_r_vesc_095 = _rust.log10(float(r_arr[i]) / rsun)
            elif ratio < 0.9 and log_r_vesc_090 == -100.0:
                log_r_vesc_090 = _rust.log10(float(r_arr[i]) / rsun)

        u_ejecta = 0.0
        t_ejecta = 0.0
        omega_ejecta = 0.0
        if k_1 > 1:
            for i in range(k_1):
                dm_i = float(dm_arr[i])
                u_ejecta += dm_i * float(energy[i])
                if u_flag:
                    u_i = float(u_arr[i])
                    t_ejecta += 0.5 * dm_i * u_i * u_i
                omega_ejecta -= (
                    float(dm_bar[i])
                    * float(cgrav[i])
                    * float(m_arr[i])
                    / float(r_arr[i])
                )

        return [
            ("relax_count", float(relax_count)),
            ("log_R_098", log_r_098),
            ("log_R_095", log_r_095),
            ("log_R_090", log_r_090),
            ("helium_core_mass", he_core),
            ("co_core_mass", co_core),
            ("log_R_100", log_r_100),
            ("log_R_vesc", log_r_vesc),
            ("log_R_vesc_098", log_r_vesc_098),
            ("log_R_vesc_095", log_r_vesc_095),
            ("log_R_vesc_090", log_r_vesc_090),
            ("M_below_vesc", m_below_vesc),
            ("u_flag", 1.0 if u_flag else 0.0),
            ("U_ejecta", u_ejecta),
            ("T_ejecta", t_ejecta),
            ("Omega_ejecta", omega_ejecta),
            ("gamma_integral", gamma_int_bound),
            ("max_velocity", max_vel),
            ("min_velocity", min_vel),
            ("yr_since_coll", yr_since_coll),
            ("total_J", total_j),
            ("total_J_bel_vesc", total_j_bel),
        ]

    def extra_profile_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, list[float]]]:
        """Evaluate 8 (`u_flag=True`) or 1 (`u_flag=False`) profile columns
        (`:741-811`).
        """
        nz = int(require_field(state, "nz"))
        u_flag = bool(require_field(state, "u_flag"))
        rot_flag = bool(require_field(state, "rotation_flag"))
        m_arr = require_field(state, "m")
        spin = [0.0] * nz
        j_inside = 0.0
        if rot_flag:
            j_rot = require_field(state, "j_rot")
            dm_bar = require_field(state, "dm_bar")
            for k in range(nz - 1, -1, -1):
                j_inside += float(j_rot[k]) * float(dm_bar[k])
                m_k = float(m_arr[k])
                spin[k] = _helpers.fdiv(
                    j_inside * constants.CLIGHT,
                    (m_k * m_k) * constants.STANDARD_CGRAV,
                )
        if not u_flag:
            return [("spin_parameter", spin)]

        cgrav = require_field(state, "cgrav")
        r_arr = require_field(state, "r")
        u_arr = require_field(state, "u")
        t_arr = require_field(state, "t")
        mu_arr = require_field(state, "mu")
        rho_arr = require_field(state, "rho")
        mlt_vc = require_field(state, "mlt_vc")
        vesc = [0.0] * nz
        v_div_vesc = [0.0] * nz
        grav_e = [0.0] * nz
        kin_e = [0.0] * nz
        therm_e = [0.0] * nz
        tot_e = [0.0] * nz
        vc_col = [0.0] * nz
        gas_fac = constants.TWO_THIRDS * constants.AVO * constants.KERG
        for k in range(nz - 1, -1, -1):
            c_k = float(cgrav[k])
            m_k = float(m_arr[k])
            r_k = float(r_arr[k])
            u_k = float(u_arr[k])
            t_k = float(t_arr[k])
            rho_k = float(rho_arr[k])
            vesc[k] = math.sqrt(2.0 * c_k * m_k / r_k)
            v_div_vesc[k] = _helpers.fdiv(u_k, vesc[k])
            grav_e[k] = -c_k * m_k / r_k
            kin_e[k] = 0.5 * u_k * u_k
            t4 = t_k * t_k * t_k * t_k  # `pow4` (`math_pown.f90:99`)
            therm_e[k] = (
                gas_fac * t_k / (2.0 * float(mu_arr[k]) * rho_k)
                + constants.CRAD * t4 / rho_k
            )
            tot_e[k] = grav_e[k] + kin_e[k] + therm_e[k]
            vc_col[k] = float(mlt_vc[k])
        return [
            ("vesc", vesc),
            ("v_div_vesc", v_div_vesc),
            ("specific_grav_e", grav_e),
            ("specific_kin_e", kin_e),
            ("specific_thermal_e", therm_e),
            ("total_specific_e", tot_e),
            ("mlt_vc", vc_col),
            ("spin_parameter", spin),
        ]

    # -- extras_start_step (`:814-1228`) -----------------------------------
    #
    # Upstream calls `star_lib` routines partway through and reads the state
    # they change, so the routine is split where it does: each part returns
    # its calls as `ops`, and `continue_with` names the next part, which gets
    # a fresh snapshot (#941). Fortran locals that span parts are
    # kept in `self._step`. Terminal `write(*,*)` lines and the `pg%`
    # interval writes (`pgstar` only) are not reproduced.

    def extras_start_step(self, state: FieldReadable) -> dict[str, Any]:
        """`:827-858`: turn the hook flag on, `star_set_power_info`, and the
        uniform-omega relax at helium ZAMS.
        """
        self._sync_from_state(state)
        ops: list[dict[str, Any]] = [
            _upd(use_other_before_struct_burn_mix=True),
            {"op": "set_power_info"},
        ]
        # `star_set_power_info` sets `L_nuc_burn_total = power_nuc_burn`
        # (`star/private/report.f90:112`); the snapshot's `power_nuc_burn` is
        # computed from the same state.
        if (
            not self.in_inlist_pulses
            and not self.lx_he_zams
            and bool(require_field(state, "change_rotation_flag"))
            and bool(require_field(state, "new_rotation_flag"))
        ):
            lburn_div_lsurf = abs(
                float(require_field(state, "power_nuc_burn"))
                * constants.LSUN
                / float(require_field(state, "l")[0])
            )
            if lburn_div_lsurf > 0.0 and (
                abs(_rust.log10(lburn_div_lsurf)) < 0.01
                and (
                    float(require_field(state, "star_age")) > 1.0e3
                    or float(require_field(state, "center_he4")) < 0.98
                )
            ):
                ops += [
                    _upd(use_other_before_struct_burn_mix=False),
                    {
                        "op": "relax_uniform_omega",
                        "kind_of_relax": 1,
                        "target_value": float(
                            require_field(state, "new_omega_div_omega_crit")
                        ),
                        "num_steps_to_relax_rotation": int(
                            require_field(state, "num_steps_to_relax_rotation")
                        ),
                        "relax_omega_max_yrs_dt": 1.0,
                    },
                    _upd(use_other_before_struct_burn_mix=True),
                ]
                self.lx_he_zams = True
                ops.append(self._xtra_upd(state))
                return {"ops": ops, "continue_with": "_start_step_main"}
        return self._start_step_main(state, ops)

    def _start_step_main(
        self, state: FieldReadable, ops: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """`:860-1103`: energy-error reset, ejecta boundary, relax checks and
        the relax to a lower mass.
        """
        ops = [] if ops is None else ops
        if not self.lx_hydro_has_been_on:
            ops.append(
                _upd(cumulative_energy_error=0.0, cumulative_extra_heating=0.0)
            )
        nz = int(require_field(state, "nz"))
        u_flag = bool(require_field(state, "u_flag"))
        cgrav, m, r = (
            require_field(state, "cgrav"),
            require_field(state, "m"),
            require_field(state, "r"),
        )
        u = require_field(state, "u") if u_flag else ()

        def v_esc(k1: int) -> float:
            i = k1 - 1
            return math.sqrt(2 * float(cgrav[i]) * float(m[i]) / float(r[i]))

        # Fortran `do k = s% nz-1, 1, -1 ... exit` leaves `k = 0` when no
        # cell exits.
        k = 0
        if u_flag:
            for kk in range(nz - 1, 0, -1):
                if float(u[kk - 1]) > v_esc(kk):
                    k = kk
                    break
            if 0 < k < nz:
                k += 1
        self.x_gamma_int_bound = -1.0
        ops.append(_upd(profile_interval=100))

        if u_flag and k > 0 and self.x_time_start_pulse > 0.0:
            relax = self._pulse_block(state, k, ops)
            if relax is not None:
                return relax
        return self._start_step_gamma(state, ops, just_did_relax=False)

    def _pulse_block(
        self, state: FieldReadable, k: int, ops: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """`:895-1030`: energy and escape velocity of the outer layers, the
        relax conditions and the start of the relax. Returns the result of
        the step when it relaxes or terminates, otherwise `None`.
        """
        p = self.ctrl_params
        nz = int(require_field(state, "nz"))
        cgrav, m, r = (
            require_field(state, "cgrav"),
            require_field(state, "m"),
            require_field(state, "r"),
        )
        u, dm, energy = (
            require_field(state, "u"),
            require_field(state, "dm"),
            require_field(state, "energy"),
        )
        q, csound = require_field(state, "q"), require_field(state, "csound")

        def g(i: int) -> float:
            return float(cgrav[i])

        avg_v_div_vesc = 0.0
        energy_removed_layers = 0.0
        for k0 in range(1, k + 1):
            i = k0 - 1
            dm_i, u_i = float(dm[i]), float(u[i])
            avg_v_div_vesc = avg_v_div_vesc + dm_i * u_i / math.sqrt(
                2 * g(i) * float(m[i]) / float(r[i])
            )
            energy_removed_layers = (
                energy_removed_layers
                + 0.5 * dm_i * u_i * u_i
                - dm_i * g(i) * float(m[i]) / float(r[i])
                + float(energy[i]) * dm_i
            )
        if energy_removed_layers > 0.0:
            for k0 in range(k + 1, nz + 1):
                i = k0 - 1
                u_i = float(u[i])
                denergy = (
                    0.5 * u_i * u_i
                    - g(i) * float(m[i]) / float(r[i])
                    + float(energy[i])
                )
                if denergy < 0.0:
                    k = k0 - 1
                    break
                energy_removed_layers = energy_removed_layers + denergy * float(
                    dm[i]
                )
                avg_v_div_vesc = avg_v_div_vesc + float(dm[i]) * u_i / (
                    math.sqrt(2 * g(i) * float(m[i]) / float(r[i]))
                )
        avg_v_div_vesc = avg_v_div_vesc / (float(m[0]) - float(m[k - 1]))
        self._step = {"k": k}

        gamma1_integral = compute_gamma1_integral(
            require_field(state, "pgas")[k - 1 :],
            require_field(state, "prad")[k - 1 :],
            dm[k - 1 :],
            require_field(state, "rho")[k - 1 :],
            require_field(state, "gamma1")[k - 1 :],
        )
        self.x_gamma_int_bound = gamma1_integral

        for k1 in range(1, nz + 1):
            if float(q[k1 - 1]) < 0.9:
                if (float(u[k1 - 1]) > 5.0e7 and float(u[0]) < 5.0e7) or (
                    self.ix_num_relaxations == 0
                    and gamma1_integral < 0.0
                    and float(u[0]) < 5.0e7
                ):
                    ops.append(_upd(profile_interval=10))
                else:
                    ops.append(_upd(profile_interval=100))
                break

        # Fortran leaves `k0 = nz + 1` when no cell exits; `u(k0:nz)` is
        # then empty and `maxval` returns `-huge(1d0)`.
        k0 = nz + 1
        for kk in range(k, nz + 1):
            if float(q[kk - 1]) < p["q_for_relax_check"] * float(q[k - 1]):
                k0 = kk
                break
        inner = range(k0 - 1, nz)
        max_v = max(
            (abs(float(u[i])) for i in inner), default=-sys.float_info.max
        )
        max_mach = max(
            (abs(float(u[i]) / float(csound[i])) for i in inner),
            default=-sys.float_info.max,
        )

        if float(q[k - 1]) > 1.0e-3:
            if (
                self.lx_hydro_on
                and self.x_time_start_pulse > 0.0
                and float(require_field(state, "time"))
                > self.x_time_start_pulse
                + self.x_dyn_time * p["num_dyn_ts_for_relax"]
                and max_v / 1.0e5 < p["max_v_for_relax"]
                and max_mach < p["max_machn_for_relax"]
                and gamma1_integral > p["min_gamma_sub_43_for_hydro"]
                and _rust.log10(float(require_field(state, "power_neutrinos")))
                < p["max_lneu_for_relax"]
                and _rust.log10(float(require_field(state, "power_nuc_burn")))
                < p["max_lnuc_for_relax"]
                and energy_removed_layers > 0.0
            ):
                self.ix_steps_met_relax_cond += 1
            else:
                self.ix_steps_met_relax_cond = 0
        else:
            # `:996-1013`: every cell above the boundary escaping is a PISN.
            k_esc = 0
            for kk in range(k, 0, -1):
                i = kk - 1
                if float(u[i]) < math.sqrt(
                    2 * g(i) * float(m[i]) / float(r[i])
                ):
                    k_esc = kk
                    break
            if k_esc == 0:
                ops.append(self._xtra_upd(state))
                ops.append(
                    {"op": "write_profile", "filename": "LOGS/pisn_prof.data"}
                )
                return {"action": "terminate", "ops": ops}

        if (
            self.ix_steps_met_relax_cond >= self.num_steps_before_relax
            and float(q[k - 1]) > 1.0e-3
        ):
            n = self.ix_num_relaxations + 1
            self.ix_num_relaxations = n
            self.x_star_age_at_relax = float(require_field(state, "star_age"))
            ops.append(self._xtra_upd(state))
            ops.append(
                {
                    "op": "write_profile",
                    "filename": f"LOGS/prerelax_prof{n:03d}.data",
                }
            )
            self.lx_hydro_on = False
            self.lx_have_saved_gamma_prof = False
            self.ix_steps_since_relax = 0
            self._step.update(
                max_center_cell_dq=float(
                    require_field(state, "max_center_cell_dq")
                ),
                dt=float(require_field(state, "dt")),
                dt_next=float(require_field(state, "dt_next")),
            )
            ops += [
                self._xtra_upd(state),
                _upd(
                    max_center_cell_dq=float(require_field(state, "dq")[nz - 1])
                ),
                {"op": "read_controls", "filename": "inlist_hydro_off"},
                {"op": "set_u_flag", "value": False},
            ]
            return {"ops": ops, "continue_with": "_relax_to_cut"}
        return None

    def _relax_to_cut(self, state: dict[str, Any]) -> dict[str, Any]:
        """`:1052-1103`: `my_before_struct_burn_mix`, the relax to the star
        cut, and the profile and model saved after it.
        """
        n = self.ix_num_relaxations
        sv = self._step
        ops = self._before_struct_burn_mix_ops(state)
        # Upstream reads `max_years_for_timestep` after the hook's own
        # `star_read_controls('inlist_hydro_off')` (`:1052-1060`); this
        # snapshot is taken after the first read of the same file, before
        # the hook's. Both reads leave the same namelist state and the hook
        # does not set `max_years_for_timestep`, so the value is the same.
        sv["max_years_for_timestep"] = float(state["max_years_for_timestep"])
        ops += [
            _upd(
                max_years_for_timestep=1.0,
                delta_lgl_nuc_limit=-1.0,
                delta_lgl_nuc_hard_limit=-1.0,
                use_other_before_struct_burn_mix=False,
                timestep_hold=0,
            ),
            {
                "op": "relax_to_star_cut",
                "k_remove": int(sv["k"]),
                "do_jrot": True,
                "do_entropy": True,
                "turn_off_energy_sources_and_sinks": True,
            },
            _upd(
                max_years_for_timestep=sv["max_years_for_timestep"],
                photo_interval=100,
                dt_next=min(1.0e2, sv["dt_next"]),
                dt=min(1.0e2, sv["dt"]),
            ),
        ]
        self.ix_steps_met_relax_cond = 0
        ops += [
            self._xtra_upd(state),
            _upd(max_center_cell_dq=sv["max_center_cell_dq"]),
            {
                "op": "write_profile",
                "filename": f"LOGS/postrelax_prof{n:03d}.data",
            },
            {
                "op": "write_model",
                "filename": f"LOGS/postrelax_model{n:03d}.mod",
            },
            _upd(use_other_before_struct_burn_mix=True),
        ]
        return {"ops": ops, "continue_with": "_start_step_after_relax"}

    def _start_step_after_relax(self, state: dict[str, Any]) -> dict[str, Any]:
        """`:1104-1131` after a relax (`just_did_relax`)."""
        return self._start_step_gamma(state, [], just_did_relax=True)

    def _start_step_gamma(
        self,
        state: FieldReadable,
        ops: list[dict[str, Any]],
        *,
        just_did_relax: bool,
    ) -> dict[str, Any]:
        """`:1104-1176`: whole-star gamma integral and turning on Riemann
        hydro.
        """
        p = self.ctrl_params
        gamma1_integral = compute_gamma1_integral(
            require_field(state, "pgas"),
            require_field(state, "prad"),
            require_field(state, "dm"),
            require_field(state, "rho"),
            require_field(state, "gamma1"),
        )
        if self.x_gamma_int_bound == -1.0:
            self.x_gamma_int_bound = gamma1_integral
        if gamma1_integral < 0.0 and not self.lx_have_saved_gamma_prof:
            self.lx_have_saved_gamma_prof = True
            ops.append(self._xtra_upd(state))
            ops.append(
                {
                    "op": "write_profile",
                    "filename": (
                        f"LOGS/gamma1_prof{self.ix_num_relaxations + 1:03d}"
                        ".data"
                    ),
                }
            )
        if just_did_relax:
            ops.append(self._xtra_upd(state))
            return {"ops": ops}
        self._step = {"gamma1_integral": gamma1_integral}
        if (
            self.ix_steps_since_relax > 10
            and not self.lx_hydro_on
            and gamma1_integral < p["min_gamma_sub_43_for_hydro"]
        ):
            n = self.ix_num_relaxations + 1
            ops += [
                {"op": "read_controls", "filename": "inlist_hydro_on"},
                {"op": "read_controls", "filename": "inlist_after_first_pulse"},
                _upd(
                    dt_next=min(1.0e2, float(require_field(state, "dt_next"))),
                    dt=min(1.0e2, float(require_field(state, "dt"))),
                    was_in_implicit_wind_limit=False,
                ),
                {
                    "op": "write_profile",
                    "filename": f"LOGS/prehydro_prof{n:03d}.data",
                },
                {
                    "op": "write_model",
                    "filename": f"LOGS/prehydro_model{n:03d}.mod",
                },
                {"op": "set_v_flag", "value": False},
                {"op": "set_u_flag", "value": True},
                # `s% xh(s% i_u,:) = 0`, `s% xh_old(s% i_u,:) = 0` and
                # `s% generations = 1` (`:1167-1169`). The `xh_old` write is
                # not reproduced: `new_generation` copies `xh` to `xh_old`
                # in the coming step's `prepare_for_new_step`
                # (`star/private/evolve.f90:1895`) before the step reads it.
                _upd(
                    xh_u=[0.0] * int(require_field(state, "nz")), generations=1
                ),
            ]
            self.lx_hydro_on = True
            self.lx_hydro_has_been_on = True
            self.x_time_start_pulse = -1.0
            self.ix_steps_since_hydro_on = 0
            ops.append(self._xtra_upd(state))
            return {"ops": ops, "continue_with": "_start_step_end"}
        return self._start_step_end(state, ops)

    def _start_step_end(
        self, state: FieldReadable, ops: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """`:1172-1227`: pulse onset, `v_flag` after a relax, and the closing
        `my_before_struct_burn_mix`.
        """
        ops = [] if ops is None else ops
        p = self.ctrl_params
        nz = int(require_field(state, "nz"))
        q, m, r = (
            require_field(state, "q"),
            require_field(state, "m"),
            require_field(state, "r"),
        )
        gamma1_integral = self._step["gamma1_integral"]
        k0 = nz + 1
        for kk in range(1, nz + 1):
            if float(q[kk - 1]) < p["q_for_relax_check"]:
                k0 = kk
                break
        if self.lx_hydro_on and self.x_time_start_pulse < 0.0:
            xh_u = require_field(state, "xh_u")
            max_u = max(
                (abs(float(xh_u[i])) for i in range(k0 - 1, nz)),
                default=-sys.float_info.max,
            )
            if max_u / 1.0e5 > p["max_v_for_pulse"] or gamma1_integral < 1.0e-3:
                core_mass = float(m[0])
                if float(require_field(state, "co_core_mass")) > 0.0:
                    core_mass = (
                        float(require_field(state, "co_core_mass"))
                        * constants.MSUN
                    )
                elif float(require_field(state, "he_core_mass")) > 0.0:
                    core_mass = (
                        float(require_field(state, "he_core_mass"))
                        * constants.MSUN
                    )
                k = nz + 1
                for kk in range(1, nz + 1):
                    if float(m[kk - 1]) / core_mass < p["q_for_dyn_ts"]:
                        k = kk
                        break
                if k > nz:
                    raise ValueError(
                        "ppisn extras_start_step: no cell has m/core_mass < "
                        "q_for_dyn_ts, and upstream then reads m(nz+1) and "
                        "r(nz+1) past the arrays (:1196-1201, #169)"
                    )
                r_k = float(r[k - 1])
                tdyn = 1.0 / math.sqrt(
                    float(m[k - 1])
                    / (4.0 / 3.0 * math.pi * (r_k * r_k * r_k))
                    * constants.STANDARD_CGRAV
                )
                self.x_time_start_pulse = float(require_field(state, "time"))
                self.x_dyn_time = tdyn
        t_center = float(require_field(state, "t")[nz - 1])
        if (
            (
                p["logt_for_v_flag"] < _rust.log10(t_center)
                or p["loglneu_for_v_flag"]
                < _rust.safe_log10(
                    float(require_field(state, "power_neutrinos"))
                )
            )
            and not bool(require_field(state, "u_flag"))
            and not bool(require_field(state, "v_flag"))
        ):
            ops += [
                {"op": "set_v_flag", "value": True},
                _upd(
                    dt_next=min(1.0e2, float(require_field(state, "dt_next"))),
                    dt=min(1.0e2, float(require_field(state, "dt"))),
                ),
            ]
        # `call my_before_struct_burn_mix(s% id, s% dt, extras_start_step)`
        # then `extras_start_step = keep_going` (`:1222-1226`).
        ops.append(self._xtra_upd(state))
        ops += self._before_struct_burn_mix_ops(state)
        return {"ops": ops}

    # -- my_before_struct_burn_mix (`:1229-1334`) --------------------------

    def other_before_struct_burn_mix(
        self, state: FieldReadable, dt: float
    ) -> dict[str, Any]:
        """`my_before_struct_burn_mix` before each solve (`:1229-1334`)."""
        return {"ops": self._before_struct_burn_mix_ops(state)}

    def _before_struct_burn_mix_ops(
        self, state: FieldReadable
    ) -> list[dict[str, Any]]:
        """`my_before_struct_burn_mix` as ops (`:1229-1334`).

        Everything it reads after `star_read_controls` and
        `star_set_power_info` (velocities, temperatures, the photo and
        neutrino powers) is unchanged by them, so it is computed from the
        snapshot taken before the calls.
        """
        p = self.ctrl_params
        nz = int(require_field(state, "nz"))
        vsurf = 1.0e5 * p["vsurf_for_fixed_bc"]
        ops: list[dict[str, Any]] = []
        if bool(require_field(state, "u_flag")):
            upd: dict[str, Any] = {}
            ops.append({"op": "read_controls", "filename": "inlist_hydro_on"})
            if self.x_time_start_pulse > 0.0:
                upd["max_timestep"] = 1.0e99
            else:
                upd["max_timestep"] = p["max_dt_before_pulse"]
            xh_u = [
                min(float(x), vsurf) for x in require_field(state, "xh_u")[:nz]
            ]
            upd["xh_u"] = xh_u
            if xh_u[0] >= vsurf:
                upd.update(
                    use_fixed_vsurf_outer_bc=True,
                    use_momentum_outer_bc=False,
                    fixed_vsurf=vsurf,
                )
            else:
                upd.update(
                    use_fixed_vsurf_outer_bc=False, use_momentum_outer_bc=True
                )
            ops.append(_upd(**upd))
        else:
            ops += [
                _upd(max_timestep=1.0e99),
                {"op": "read_controls", "filename": "inlist_hydro_off"},
            ]
        ops.append({"op": "set_power_info"})
        # `dot_product(dm, eps_nuc_categories(iphoto,:))/Lsun` is
        # `L_by_category(iphoto)` (`star/private/report.f90:64`; `iphoto` = 21,
        # `chem/public/chem_def.f90:439`).
        power_photo = float(require_field(state, "l_by_category")[20])
        lg_photo = _rust.safe_log10(abs(power_photo))
        upd2: dict[str, Any] = {}
        lim = p["delta_lglnuc_limit"]
        if lg_photo > p["max_lphoto_for_lglnuc_limit2"]:
            upd2.update(
                delta_lgl_nuc_limit=-1.0,
                delta_lgl_nuc_hard_limit=-1.0,
                delta_lgl_power_photo_limit=-1.0,
                delta_lgl_power_photo_hard_limit=-1.0,
            )
        else:
            if (
                self.ix_steps_since_relax == 0
                or lg_photo > p["max_lphoto_for_lglnuc_limit"]
            ):
                upd2.update(
                    delta_lgl_nuc_limit=-1.0, delta_lgl_nuc_hard_limit=-1.0
                )
            else:
                upd2.update(
                    delta_lgl_nuc_limit=lim, delta_lgl_nuc_hard_limit=2.0 * lim
                )
            if lg_photo > p["max_lphoto_for_lglnuc_limit"]:
                upd2.update(
                    delta_lgl_power_photo_limit=lim,
                    delta_lgl_power_photo_hard_limit=2.0 * lim,
                )
            else:
                upd2.update(
                    delta_lgl_power_photo_limit=-1.0,
                    delta_lgl_power_photo_hard_limit=-1.0,
                )
        if (
            self.ix_steps_since_relax < 50
            or _rust.safe_log10(float(require_field(state, "power_neutrinos")))
            > p["max_lneu_for_mass_loss"]
            or bool(require_field(state, "u_flag"))
        ):
            upd2.update(use_other_wind=False, was_in_implicit_wind_limit=False)
        else:
            upd2["use_other_wind"] = True
        # `maxval(s% T(1:s% nz)) > 9.8d0` compares a temperature in K with
        # what reads as a log10 threshold, so it is always true for a star;
        # reproduced as written (deferred #952).
        if max(float(t) for t in require_field(state, "t")[:nz]) > 9.8:
            upd2["delta_lgrho_cntr_hard_limit"] = -1.0
        else:
            upd2["delta_lgrho_cntr_hard_limit"] = p[
                "delta_lgrho_cntr_hard_limit"
            ]
        upd2["use_other_before_struct_burn_mix"] = True
        ops.append(_upd(**upd2))
        return ops

    # -- other_kap_get (`:408-493`) -----------------------------------------

    def other_kap_get(
        self, call: Any
    ) -> tuple[list[float], float, float, float, list[float]]:
        """`my_other_kap_get`: electron scattering at the surface cell while
        it escapes, otherwise `kap_get` (`:408-493`).

        On the escape path upstream returns without setting `kap_fracs`
        (`intent(out)`, `:460-465`); star copies them only into the
        `kap_frac_*` profile arrays, which this case does not write. NaN is
        returned there so that any other use shows.
        """
        sc = call.surface
        if sc is not None and bool(sc["u_flag"]):
            if int(sc["solver_iter"]) > 0:
                if sc["r_start_1"] is None or sc["xh_start_u_1"] is None:
                    raise ValueError(
                        "ppisn other_kap_get: solver_iter > 0 but the star "
                        "has no start-of-step state (r_start, xh_start)"
                    )
                velocity = float(sc["xh_start_u_1"])
                radius = float(sc["r_start_1"])
            else:
                velocity = float(sc["xh_u_1"])
                radius = float(sc["r_1"])
            if velocity > math.sqrt(
                2 * float(sc["cgrav_1"]) * float(sc["m_1"]) / radius
            ):
                kap = 0.2 * (1 + float(sc["x_1"]))
                # Upstream leaves `kap_fracs` unset here; the reference
                # build's caller local holds a NaN (#953).
                return (
                    [math.nan] * 4,
                    kap,
                    0.0,
                    0.0,
                    [0.0] * int(call.species),
                )
        result: tuple[list[float], float, float, float, list[float]] = (
            call.kap_get(
                call.xa,
                call.log10_rho,
                call.log10_t,
                call.lnfree_e,
                call.d_lnfree_e_dlnrho,
                call.d_lnfree_e_dlnt,
                call.eta,
                call.d_eta_dlnrho,
                call.d_eta_dlnt,
            )
        )
        return result

    # -- extras_finish_step (`:1342-1379`) ----------------------------------

    def extras_finish_step(self, state: FieldReadable) -> Any:
        """Pulse and relax counters, and the test's termination 100 days
        after the first relax (`:1342-1379`).
        """
        self._sync_from_state(state)
        if self.lx_have_reached_gamma_limit:
            self.x_time_since_first_gamma_zero = (
                self.x_time_since_first_gamma_zero
                + float(require_field(state, "dt"))
            )
        self.ix_steps_since_relax += 1
        self.ix_steps_since_hydro_on += 1
        upd = self._xtra_payload(state)
        if (
            self.ix_num_relaxations == 1
            and self.stop_100d_after_pulse
            and float(require_field(state, "star_age"))
            - self.x_star_age_at_relax
            > 100.0 / constants.DAYYER
        ):
            return {
                "action": "terminate",
                "termination_code_slot": "t_xtra1",
                "termination_code_str": (
                    "Successful test: evolved 100 days past first relax"
                ),
                "updates": upd,
            }
        return ("keep_going", upd)


def _upd(**fields: Any) -> dict[str, Any]:
    """An `updates` op: assignments to star fields, in order with the calls."""
    return {"op": "updates", "updates": fields}
