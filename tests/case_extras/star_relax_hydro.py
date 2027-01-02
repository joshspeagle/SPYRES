# SPDX-License-Identifier: GPL-3.0-or-later
r"""Upstream relaxation, angular-momentum accretion/conservation, sdB envelope,
and Riemann-shock `StarExtras` ports (`#231`).

Covers:
- `star/test_suite/relax_composition_j_entropy/src/run_star_extras.f90:33-363`
- `star/test_suite/accreted_material_j/src/run_star_extras.f90:37-246`
- `star/test_suite/make_sdb/src/run_star_extras.f90:38-180`
- `star/test_suite/conserve_angular_momentum/src/run_star_extras.f90:32-177`
- `star/test_suite/hse_riemann/src/run_star_extras.f90:37-216`
"""

from __future__ import annotations

import math
import pathlib
import struct
from typing import Any, ClassVar

from spyres import _rust, constants
from spyres.extras import FieldReadable, StarExtras
from tests.case_extras import _helpers
from tests.case_extras._helpers import get_field, require_field

# Exact IEEE-754 single-precision literal `1e-5` promoted to `real(dp)` at
# `star/test_suite/accreted_material_j/src/run_star_extras.f90:125`.
_REAL4_1E_MINUS_5: float = struct.unpack("f", struct.pack("f", 1.0e-5))[0]


def _parse_fortran_float(raw: str) -> float:
    """Parse a Fortran real token (`1.0d0`, `3.5D+33`) to `float64`."""
    tok = raw.strip().split()[0].replace("D", "E").replace("d", "e")
    return float(tok)


def _fmt_d26_18(val: float) -> str:
    """Format `val` using Fortran `1pd26.18`-compatible scientific text."""
    return f"{float(val):26.18E}"


_MISSING = object()


def _surface_luminosity_erg_s(state: FieldReadable) -> float:
    """Return surface luminosity $L_1$ in erg/s from `l` or `surface_l_lsun`."""
    l_arr = get_field(state, "l", _MISSING)
    if l_arr is not _MISSING:
        return float(l_arr[0])
    return float(require_field(state, "surface_l_lsun")) * float(constants.LSUN)


class RelaxCompositionJEntropyStarExtras(StarExtras):
    """Relaxation-profile generator and `(Teff, L)` checker
    (`star/test_suite/relax_composition_j_entropy/src/run_star_extras.f90`).
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_check_model": "extras_check_model",
        "extras_controls": "extras_controls",
        "extras_finish_step": "extras_finish_step",
    }

    def __init__(self) -> None:
        self.target_teff = 0.0
        self.target_l = 0.0
        self.loaded_initial_mass: float | None = None
        self.within_tolerance: bool | None = None

    def load_part2_targets(self, case_dir: pathlib.Path | str) -> float:
        """Read `initial_mass.dat` and `target_vals.dat` (`:69-103`).

        Args:
            case_dir: Staged directory containing the relaxation `.dat` files.

        Returns:
            Loaded `initial_mass` in $M_\\odot$.
        """
        root = pathlib.Path(case_dir)
        mass_text = (root / "initial_mass.dat").read_text(encoding="utf-8")
        init_mass = _parse_fortran_float(mass_text)
        t_lines = [
            ln.strip()
            for ln in (root / "target_vals.dat")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        if len(t_lines) < 2:
            raise ValueError(
                "target_vals.dat requires target_Teff and target_L"
            )
        self.loaded_initial_mass = init_mass
        self.target_teff = _parse_fortran_float(t_lines[0])
        self.target_l = _parse_fortran_float(t_lines[1])
        return init_mass

    def extras_controls(self, state: FieldReadable) -> dict[str, float] | None:
        """Load part-2 targets and return `initial_mass` when
        `x_integer_ctrl(1) == 2` (`:41-105`).
        """
        if int(require_field(state, "x_integer_ctrl")[0]) != 2:
            return None
        init_mass = self.load_part2_targets(
            str(require_field(state, "case_dir"))
        )
        return {"initial_mass": init_mass}

    def extras_check_model(self, state: FieldReadable) -> str | dict[str, str]:
        """Verify relaxed `(Teff, L(1))` within 0.5% in part 2 (`:124-159`)."""
        if int(require_field(state, "x_integer_ctrl")[0]) == 2:
            teff = float(require_field(state, "teff"))
            l_surf_erg = _surface_luminosity_erg_s(state)
            bad_teff = (
                teff > self.target_teff * 1.005
                or teff < self.target_teff * 0.995
            )
            bad_l = (
                l_surf_erg > self.target_l * 1.005
                or l_surf_erg < self.target_l * 0.995
            )
            print(
                f"relax_composition_j_entropy_check: "
                f"teff={teff:.16e} target_teff={self.target_teff:.16e} "
                f"l_surf_erg={l_surf_erg:.16e} "
                f"target_l_erg={self.target_l:.16e} "
                f"within_tolerance={not (bad_teff or bad_l)}",
                flush=True,
            )
            if bad_teff or bad_l:
                self.within_tolerance = False
                return {
                    "action": "terminate",
                    "termination_code_slot": "t_xtra1",
                    "termination_code_str": (
                        "Relaxed model does not match input"
                    ),
                }
            self.within_tolerance = True
            return {
                "action": "terminate",
                "termination_code_slot": "t_xtra1",
                "termination_code_str": (
                    "Values for Teff and L are within tolerance"
                ),
            }
        return "keep_going"

    def extras_finish_step(self, state: FieldReadable) -> str | dict[str, str]:
        """Write the 5 relaxation `.dat` files once `Teff < 8000 K` in part 1
        (`:232-348`).
        """
        if int(require_field(state, "x_integer_ctrl")[0]) == 1:
            teff = float(require_field(state, "teff"))
            if teff < 8000.0:
                self._write_relax_files(state)
                return {
                    "action": "terminate",
                    "termination_code_slot": "t_xtra1",
                    "termination_code_str": "produced files for relax",
                }
        return "keep_going"

    def _build_zone_relax_tables(
        self, state: FieldReadable
    ) -> tuple[list[str], list[str], list[str]]:
        """Format cell-wise entropy, angular-momentum, and composition tables
        (`:260-307`).
        """
        nz = int(require_field(state, "nz"))
        species = int(require_field(state, "species"))
        q = require_field(state, "q")
        dq = require_field(state, "dq")
        entropy = require_field(state, "entropy")
        j_rot = require_field(state, "j_rot")
        xa = require_field(state, "xa")
        ent_lines = [f" {nz}"]
        ang_lines = [f" {nz}"]
        comp_lines = [f" {nz} {species}"]
        for k in range(nz):
            q_k = float(q[k])
            dq_k = float(dq[k])
            xq_mid = 1.0 - (q_k - dq_k / 2.0)
            s_cgs = (float(entropy[k]) * constants.AVO) * constants.KERG
            ent_lines.append(f"{_fmt_d26_18(xq_mid)}{_fmt_d26_18(s_cgs)}")
            ang_lines.append(
                f"{_fmt_d26_18(1.0 - q_k)}{_fmt_d26_18(float(j_rot[k]))}"
            )
            xa_row = xa[k]
            if len(xa_row) != species:
                raise ValueError(
                    f"cell {k} xa length {len(xa_row)} != species {species}"
                )
            xa_fmt = "".join(_fmt_d26_18(float(val)) for val in xa_row)
            comp_lines.append(f"{_fmt_d26_18(xq_mid)}{xa_fmt}")
        return ent_lines, ang_lines, comp_lines

    def _write_relax_files(self, state: FieldReadable) -> None:
        """Write `entropy.dat`, `angular_momentum.dat`, `composition.dat`,
        `initial_mass.dat`, and `target_vals.dat` (`:260-339`).
        """
        root = pathlib.Path(str(require_field(state, "case_dir")))
        ent_lines, ang_lines, comp_lines = self._build_zone_relax_tables(state)
        (root / "entropy.dat").write_text(
            "\n".join(ent_lines) + "\n", encoding="utf-8"
        )
        (root / "angular_momentum.dat").write_text(
            "\n".join(ang_lines) + "\n", encoding="utf-8"
        )
        (root / "composition.dat").write_text(
            "\n".join(comp_lines) + "\n", encoding="utf-8"
        )
        (root / "initial_mass.dat").write_text(
            f"{_fmt_d26_18(float(require_field(state, 'star_mass')))}\n",
            encoding="utf-8",
        )
        l1 = _surface_luminosity_erg_s(state)
        teff = float(require_field(state, "teff"))
        (root / "target_vals.dat").write_text(
            f"{_fmt_d26_18(teff)}\n{_fmt_d26_18(l1)}\n", encoding="utf-8"
        )

    def extras_after_evolve(self, _state: FieldReadable) -> None:
        """Complete post-evolution hook (`:351-362`)."""


class AccretedMaterialJStarExtras(StarExtras):
    """Keplerian `accreted_material_j` hook and angular-momentum budget check
    from `star/test_suite/accreted_material_j/src/run_star_extras.f90:37-246`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "accretor_adjust_mdot": "other_adjust_mdot",
        "extras_check_model": "extras_check_model",
        "extras_controls": "extras_controls",
    }

    def __init__(self) -> None:
        self._lxtra1 = False
        self._lxtra2 = False
        self.wind_switch_ok: bool | None = None

    def extras_controls(self, _state: FieldReadable) -> None:
        """Reset `lxtra(1:2)` flags (`:37-61`)."""
        self._lxtra1 = False
        self._lxtra2 = False

    def compute_accretor_adjust_mdot(
        self, state: FieldReadable, current_mdot: float
    ) -> tuple[float, float]:
        r"""Compute `(accreted_material_j, mstar_dot)` in
        $(\mathrm{cm^2\,s^{-1}}, \mathrm{g\,s^{-1}})$ (`:63-74`).
        """
        x_ctrl = require_field(state, "x_ctrl")
        # Fortran evaluates `cgrav(1) * mstar * photosphere_r * Rsun`
        # left-to-right (`:69`).
        r_phot = float(require_field(state, "photosphere_r"))
        j_acc = float(x_ctrl[0]) * math.sqrt(
            (
                (
                    float(require_field(state, "cgrav")[0])
                    * float(require_field(state, "mstar"))
                )
                * r_phot
            )
            * constants.RSUN
        )
        mdot_new = float(current_mdot) + (
            (_rust.pow(10.0, float(x_ctrl[1])) * constants.MSUN)
            / constants.SECYER
        )
        return j_acc, mdot_new

    def other_adjust_mdot(
        self, state: FieldReadable, current_mdot: float
    ) -> dict[str, float]:
        """Set `accreted_material_j` and `mstar_dot` via `accretor_adjust_mdot`
        (`:63-74`).
        """
        j_acc, mdot_new = self.compute_accretor_adjust_mdot(state, current_mdot)
        return {
            "mstar_dot": mdot_new,
            "accreted_material_j": j_acc,
        }

    def extras_check_model(
        self, state: FieldReadable
    ) -> str | tuple[str, str] | dict[str, str]:
        """Check step accreted `J` error and implicit-wind sign flip
        (`:101-158`).
        """
        result: str | tuple[str, str] = "keep_going"
        model_number = int(require_field(state, "model_number"))
        mstar_dot = float(require_field(state, "mstar_dot"))
        if model_number > 1 and mstar_dot > 0.0:
            expected_dj = (
                float(require_field(state, "accreted_material_j"))
                * mstar_dot
                * float(require_field(state, "dt"))
            )
            j_cur = float(require_field(state, "total_angular_momentum"))
            j_old = float(require_field(state, "total_angular_momentum_old"))
            am_error = _helpers.fdiv(expected_dj - (j_cur - j_old), expected_dj)
            if (
                abs(am_error) > 1.0e-5
                and expected_dj > _REAL4_1E_MINUS_5 * j_cur
            ):
                result = ("terminate", "Error in accreted J is too high!")

        if model_number > 1 and int(require_field(state, "generations")) > 1:
            mstar_dot_old = float(require_field(state, "mstar_dot_old"))
            if mstar_dot < 0.0 and mstar_dot_old > 0.0:
                self._lxtra1 = True
            if mstar_dot > 0.0 and mstar_dot_old < 0.0:
                self._lxtra2 = True

        if float(require_field(state, "center_h1")) < 1.0e-6:
            self.wind_switch_ok = self._lxtra1
            # `s% termination_code = t_xa_central_lower_limit` or
            # `t_extras_check_model` (`:139-147`).
            if self._lxtra1:
                return {
                    "action": "terminate",
                    "message": "Test has finished with no problems.",
                    "termination_code_slot": "t_xa_central_lower_limit",
                }
            return {
                "action": "terminate",
                "message": "Apparent problem with implicit wind.",
                "termination_code_slot": "t_extras_check_model",
            }

        return result

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:225-245`)."""
        return "keep_going"


class MakeSdbStarExtras(StarExtras):
    """Hydrogen-envelope retry and wind-shutoff controller from
    `star/test_suite/make_sdb/src/run_star_extras.f90:38-180`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_check_model": "extras_check_model",
        "extras_startup": "extras_startup",
    }

    def extras_startup(
        self, state: FieldReadable, _restart: bool
    ) -> dict[str, float] | None:
        """Turn off winds when initial `h_env_mass < x_ctrl(1)` (`:57-76`)."""
        h_upper_limit = float(require_field(state, "x_ctrl")[0])
        h_env_mass = float(require_field(state, "star_mass")) - float(
            require_field(state, "he_core_mass")
        )
        if h_env_mass < h_upper_limit:
            return {
                "reimers_scaling_factor": 0.0,
                "blocker_scaling_factor": 0.0,
            }
        return None

    def extras_check_model(
        self, state: FieldReadable
    ) -> str | tuple[str, dict[str, float]]:
        """Retry below `h_lower_limit` or shut off winds inside target window
        (`:92-117`).
        """
        x_ctrl = require_field(state, "x_ctrl")
        h_upper_limit = float(x_ctrl[0])
        h_lower_limit = (1.0 - float(x_ctrl[1])) * h_upper_limit
        h_env_mass = float(require_field(state, "star_mass")) - float(
            require_field(state, "he_core_mass")
        )
        if h_env_mass > h_upper_limit:
            return "keep_going"
        if (
            h_env_mass < h_lower_limit
            and float(require_field(state, "reimers_scaling_factor")) > 0.0
        ):
            return "retry"
        return (
            "keep_going",
            {
                "reimers_scaling_factor": 0.0,
                "blocker_scaling_factor": 0.0,
            },
        )

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:171-179`)."""
        return "keep_going"


class ConserveAngularMomentumStarExtras(StarExtras):
    """Total angular-momentum conservation monitor (`1e-9` relative tolerance,
    `star/test_suite/conserve_angular_momentum/src/run_star_extras.f90:32-177`).
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "extras_after_evolve": "extras_after_evolve",
        "extras_check_model": "extras_check_model",
        "extras_controls": "extras_controls",
    }

    def __init__(self) -> None:
        self._total_angular_momentum = 0.0
        self.rel_err_total_j: float | None = None

    def extras_controls(self, _state: FieldReadable) -> None:
        """Zero reference angular momentum (`:40-56`)."""
        self._total_angular_momentum = 0.0

    def extras_check_model(self, state: FieldReadable) -> str | tuple[str, str]:
        """Record initial `total_angular_momentum` and check `1e-9` drift
        (`:91-114`).
        """
        if bool(require_field(state, "create_pre_main_sequence_model")):
            return "keep_going"
        j_cur = float(require_field(state, "total_angular_momentum"))
        if self._total_angular_momentum == 0.0:
            self._total_angular_momentum = j_cur
            return "keep_going"
        if (
            abs(self._total_angular_momentum - j_cur)
            > 1.0e-9 * self._total_angular_momentum
        ):
            return (
                "terminate",
                "failed to keep constant total angular momentum",
            )
        return "keep_going"

    def extras_finish_step(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:168-176`)."""
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Compute final relative angular-momentum drift (`:71-87`)."""
        if not bool(require_field(state, "create_pre_main_sequence_model")):
            _ = int(require_field(state, "model_number"))
            j_cur = float(require_field(state, "total_angular_momentum"))
            self.rel_err_total_j = _helpers.fdiv(
                self._total_angular_momentum - j_cur,
                self._total_angular_momentum,
            )


class HseRiemannStarExtras(StarExtras):
    """Hydrostatic Riemann shock-reach stop and Mach-number check from
    `star/test_suite/hse_riemann/src/run_star_extras.f90:37-216`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "data_for_extra_history_columns": "compute_pmax_history_columns",
        "data_for_extra_profile_columns": "output",
        "extras_after_evolve": "extras_after_evolve",
        "extras_finish_step": "extras_finish_step",
    }

    def __init__(self) -> None:
        self.max_abs_v_div_cs: float | None = None
        self.within_tolerance: bool | None = None

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:95-103`)."""
        return "keep_going"

    def compute_pmax_history_columns(
        self, state: dict[str, Any], n: int = 0
    ) -> list[tuple[str, float]]:
        """Evaluate `data_for_extra_history_columns` (`:106-163`, where
        `how_many_extra_history_columns = 0` sets `n = 0` by default).
        """
        if n == 0:
            return []
        nz = int(state["nz"])
        peos = state["peos"]
        r = state["r"]
        v = state["v"]
        rho = state["rho"]
        t_arr = state["t"]
        m = state["m"]
        time_sec = float(state["time"])
        k = max(range(nz), key=lambda idx: float(peos[idx]))
        if k == nz - 1:
            k = nz - 2
        p_k = float(peos[k])
        r_mid = 0.5 * (float(r[k]) + float(r[k + 1]))
        v_mid = 0.5 * (float(v[k]) + float(v[k + 1]))
        rho_k = float(rho[k])
        t_k = float(t_arr[k])
        return [
            ("Pmax_P", p_k),
            ("Pmax_r_1m13", r_mid * 1.0e-13),
            ("Pmax_v", v_mid),
            ("Pmax_rho", rho_k),
            ("Pmax_T", t_k),
            ("log_Pmax_P", _rust.log10(p_k)),
            ("log_Pmax_r", _rust.log10(r_mid)),
            ("log_Pmax_v", _rust.log10(v_mid)),
            ("log_Pmax_rho", _rust.log10(rho_k)),
            ("log_Pmax_T", _rust.log10(t_k)),
            ("Pmax_r_div_t", _helpers.fdiv(r_mid, time_sec)),
            ("Pmax_m_div_Msun", float(m[k]) / constants.MSUN),
        ]

    def extras_finish_step(self, state: FieldReadable) -> str | tuple[str, str]:
        """Stop when a supersonic cell exceeds `x_ctrl(9) * Rsun`
        (`:197-215`).
        """
        x9 = float(require_field(state, "x_ctrl")[8])
        if x9 <= 0.0:
            return "keep_going"
        nz = int(require_field(state, "nz"))
        v = require_field(state, "v")
        cs = require_field(state, "csound")
        r = require_field(state, "r")
        r_target = x9 * constants.RSUN
        for k in range(nz):
            if float(v[k]) > float(cs[k]) and float(r[k]) > r_target:
                return ("terminate", "shock has reached target location")
        return "keep_going"

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Check `max(|v|/cs) <= 0.1` and `time >= 0.99e5 s` (`:68-91`)."""
        nz = int(require_field(state, "nz"))
        vel = (
            require_field(state, "u")
            if bool(require_field(state, "u_flag"))
            else require_field(state, "v")
        )
        cs = require_field(state, "csound")
        max_mach = max(
            (
                abs(_helpers.fdiv(float(vel[k]), float(cs[k])))
                for k in range(nz)
            ),
            default=0.0,
        )
        self.max_abs_v_div_cs = max_mach
        time_sec = float(require_field(state, "time"))
        self.within_tolerance = (not (max_mach > 0.1)) and (
            not (time_sec < 0.99e5)
        )
