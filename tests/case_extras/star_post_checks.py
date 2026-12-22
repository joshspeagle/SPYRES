# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream wind-mass, convective-premixing, white-dwarf electric-field,
gravity-darkening, and semiconvection `StarExtras` ports (`#231`).

Covers:
- `star/test_suite/hot_cool_wind/src/run_star_extras.f90:38-165`
- `star/test_suite/conv_core_cpm/src/run_star_extras.f90:36-197`
- `star/test_suite/wd_diffusion/src/run_star_extras.f90:38-179`
- `star/test_suite/high_rot_darkening/src/run_star_extras.f90:44-170`
- `star/test_suite/semiconvection/src/run_star_extras.f90:36-205`
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from spyres import constants
from spyres.extras import FieldReadable, StarExtras
from tests.case_extras import _helpers
from tests.case_extras._helpers import require_field


class HotCoolWindStarExtras(StarExtras):
    """Post-evolution luminosity and remnant-mass check from
    `star/test_suite/hot_cool_wind/src/run_star_extras.f90:38-165`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_after_evolve": "extras_after_evolve",
    }

    def __init__(self) -> None:
        self.within_tolerance: bool | None = None

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:94-102`)."""
        return "keep_going"

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:156-164`)."""
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Check `log_surface_luminosity >= log_L_upper_limit` and
        `6.73 < Mass < 6.77` (`:69-90`).
        """
        mass = float(require_field(state, "mstar")) / constants.MSUN
        log_l = float(require_field(state, "log_surface_luminosity"))
        log_l_lim = float(require_field(state, "log_l_upper_limit"))
        self.within_tolerance = bool(
            log_l >= log_l_lim and mass > 6.73 and mass < 6.77
        )


class ConvCoreCpmStarExtras(StarExtras):
    """Convective-premixing final `mass_conv_core` range check from
    `star/test_suite/conv_core_cpm/src/run_star_extras.f90:36-197`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "restart",
        "extras_photo_read": "restart",
        "extras_photo_write": "inert",
    }

    def __init__(self) -> None:
        self.mass_conv_core: float | None = None
        self.within_tolerance: bool | None = None

    def extras_startup(self, _state: FieldReadable, _restart: bool) -> None:
        """Run startup (`extras_photo_read` is a no-op at `:57-62, 71-80`)."""

    def extras_start_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:114-122`)."""
        return "keep_going"

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:126-134`)."""
        return "keep_going"

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:188-196`)."""
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Verify `x_ctrl(1) <= mass_conv_core <= x_ctrl(2)` (`:83-111`)."""
        x_ctrl = require_field(state, "x_ctrl")
        min_mcc = float(x_ctrl[0])
        max_mcc = float(x_ctrl[1])
        mcc = float(require_field(state, "mass_conv_core"))
        self.mass_conv_core = mcc
        self.within_tolerance = not (mcc < min_mcc or mcc > max_mcc)


class WdDiffusionStarExtras(StarExtras):
    r"""White-dwarf cooling `Teff` guard and core $eE / (m_u g)$ check from
    `star/test_suite/wd_diffusion/src/run_star_extras.f90:38-179`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_after_evolve": "extras_after_evolve",
    }

    def __init__(self) -> None:
        self.core_eemg: float | None = None
        self.within_tolerance: bool | None = None

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:108-116`)."""
        return "keep_going"

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:170-178`)."""
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        r"""Require `Teff <= Teff_lower_limit` (`ierr = -1`) and evaluate core
        $eE / (m_u g)$ at $m < 0.5\,M_\odot$ (`:69-104`).
        """
        if float(require_field(state, "teff")) > float(
            require_field(state, "teff_lower_limit")
        ):
            raise RuntimeError("failed to reach target for Teff")
        nz = int(require_field(state, "nz"))
        m = require_field(state, "m")
        k0 = -1
        for k in range(nz):
            if float(m[k]) / constants.MSUN < 0.5:
                k0 = k
                break
        if k0 < 0:
            raise IndexError("mass profile does not fall below 0.5 Msun")
        eemg = _helpers.fdiv(
            constants.QE * float(require_field(state, "e_field")[k0]),
            constants.AMU
            * float(require_field(state, "g_field_element_diffusion")[k0]),
        )
        self.core_eemg = eemg
        self.within_tolerance = bool(eemg > 1.95 and eemg < 2.05)


class HighRotDarkeningStarExtras(StarExtras):
    """Rapid-rotation `w_div_w_crit_avg_surf` and surface Roche ratio step hook
    from `star/test_suite/high_rot_darkening/src/run_star_extras.f90:44-170`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_check_model": "extras_check_model",
        "extras_controls": "output",
        "extras_finish_step": "extras_finish_step",
        "extras_start_step": "extras_start_step",
        # Output: both return 0 extra columns
        # (`star/test_suite/high_rot_darkening/src/run_star_extras.f90:105-127`)
        # and differ from the template only by omitting its `star_ptr` lookup.
        "how_many_extra_history_columns": "output",
        "how_many_extra_profile_columns": "output",
    }

    def __init__(self) -> None:
        self.last_w_div_w_crit_avg_surf: float | None = None
        self.last_w_div_w_crit_roche_surf: float | None = None

    def extras_start_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:82-92`)."""
        return "keep_going"

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:94-102`)."""
        return "keep_going"

    def extras_finish_step(self, state: FieldReadable) -> str:
        """Read surface rotation ratios after pre-MS creation (`:143-158`)."""
        if bool(require_field(state, "create_pre_main_sequence_model")):
            return "keep_going"
        self.last_w_div_w_crit_avg_surf = float(
            require_field(state, "w_div_w_crit_avg_surf")
        )
        self.last_w_div_w_crit_roche_surf = float(
            require_field(state, "w_div_w_crit_roche")[0]
        )
        return "keep_going"


def _dq_avg_slice(
    vec: Sequence[float], dq: Sequence[float], k_lo: int, k_hi: int
) -> float:
    """Evaluate `dot_product(v(k_lo:k_hi), dq(k_lo:k_hi)) / sum(dq(k_lo:k_hi))`
    for inclusive 0-based bounds `k_lo..k_hi`
    (`star/test_suite/semiconvection/src/run_star_extras.f90:112-115`).
    """
    num = 0.0
    den = 0.0
    for k in range(k_lo, k_hi + 1):
        dq_k = float(dq[k])
        num += float(vec[k]) * dq_k
        den += dq_k
    return _helpers.fdiv(num, den)


class SemiconvectionStarExtras(StarExtras):
    """Post-evolution mixing-zone and `dq`-averaged `(logT, logRho)` checks from
    `star/test_suite/semiconvection/src/run_star_extras.f90:36-205`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_after_evolve": "extras_after_evolve",
    }

    def __init__(self) -> None:
        self.checks_okay: bool | None = None

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:134-142`)."""
        return "keep_going"

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:196-204`)."""
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Locate `0.125, 0.135, 0.145 Msun` cells and run all 5 checks
        (`:67-130`).
        """
        nz = int(require_field(state, "nz"))
        m = require_field(state, "m")
        msun = constants.MSUN
        k1 = -1
        k2 = -1
        k3 = -1
        for k in range(nz - 1, -1, -1):
            m_k = float(m[k])
            if m_k > 0.125 * msun and k1 < 0:
                k1 = k
            if m_k > 0.135 * msun and k2 < 0:
                k2 = k
            if m_k > 0.145 * msun and k3 < 0:
                k3 = k
        if min(k1, k2, k3) < 0:
            raise IndexError("mass profile does not span 0.125..0.145 Msun")
        mix = require_field(state, "mixing_type")
        dq = require_field(state, "dq")
        log_t_avg = (
            _dq_avg_slice(require_field(state, "lnt"), dq, k3, k2)
            / constants.LN10
        )
        log_rho_avg = (
            _dq_avg_slice(require_field(state, "lnd"), dq, k3, k2)
            / constants.LN10
        )
        self.checks_okay = all(
            (
                int(mix[k1]) == int(constants.MixingType.CONVECTIVE_MIXING),
                int(mix[k2]) == int(constants.MixingType.SEMICONVECTIVE_MIXING),
                int(mix[k3]) == int(constants.MixingType.NO_MIXING),
                7.15 <= log_t_avg <= 7.31,
                1.75 <= log_rho_avg <= 1.80,
            )
        )
