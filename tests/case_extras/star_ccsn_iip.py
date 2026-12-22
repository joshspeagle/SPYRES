# SPDX-License-Identifier: GPL-3.0-or-later
r"""Upstream Type II-P core-collapse supernova (`ccsn_IIp`) low-density wind,
$^{56}\mathrm{Ni}$/$^{56}\mathrm{Co}$ rescaling, shock `stop_m` locator, RTI
post-check, and STELLA handoff `StarExtras` port (`#231`).

Covers:
- `star/test_suite/ccsn_IIp/src/run_star_extras.f90:31-1065`
- `star/test_suite/ccsn_IIp/src/stella/stella.inc:2-646`
- `star/test_suite/ccsn_IIp/src/stella/stella_controls.inc:1-3`
"""

from __future__ import annotations

import pathlib
import struct
from typing import Any, ClassVar

from spyres import constants
from spyres.chem import catalog as chem_catalog
from spyres.extras import FieldReadable, StarExtras
from tests.case_extras import _helpers, star_ccsn_stella, star_core_collapse
from tests.case_extras._helpers import fortran_sum, get_field, require_field

_H1_LIMIT: float = 0.1
# Uninitialized Fortran `real(dp)` scalars start as gfortran `-finit-real=snan`
# (`utils/makefile_header:132`, bit pattern `0x7FF4000000000000`, `#1491`).
_INIT_REAL_SNAN: float = struct.unpack("<d", bytes.fromhex("000000000000f47f"))[
    0
]


def _parse_nml_scalar(raw: str) -> Any:
    """Parse a Fortran namelist RHS (`bool`, `int`, `float`, or `str`)."""
    return star_ccsn_stella.parse_nml_scalar(raw)


def set_nico_mass_arrays(
    xa: list[list[float]],
    dm: list[float],
    m_arr: list[float],
    *,
    i_o16_1: int,
    i_ni56_1: int,
    i_co56_1: int,
    new_ni: float,
    m_center: float,
    he_core_mass: float,
    x_ni_mass_start: float,
    x_ni_mass_end: float,
    u_flag: bool = False,
    u_arr: list[float] | None = None,
    min_cntr_u: float = 0.0,
    final_call: bool = False,
    stella_skip_inner_dm: float = 0.0,
    stella_skip_inner_v_limit: float = 5.0e7,
) -> float:
    r"""Port of `set_nico_mass` (`:193-381`) mutating `xa` `(species, nz)` in
    place and returning revised $^{56}\mathrm{Ni}$ mass in $M_\odot$.
    """
    if i_o16_1 <= 0:
        raise RuntimeError("need to have o16 in net for set_nico_mass")
    species = len(xa)
    nz = len(dm)
    o16 = i_o16_1 - 1
    ni56 = i_ni56_1 - 1
    co56 = i_co56_1 - 1
    msun = constants.MSUN

    for k in range(nz):
        for j in range(species):
            xa[j][k] = max(0.0, min(1.0, float(xa[j][k])))
        xsum = fortran_sum(xa[j][k] for j in range(species))
        if abs(xsum - 1.0) > 1.0e-12:
            for j in range(species):
                xa[j][k] = xa[j][k] / xsum

    min_m = x_ni_mass_start * msun + m_center
    max_m = x_ni_mass_end * msun + he_core_mass * msun
    if u_flag:
        if u_arr is None:
            raise KeyError("u")
        for k in range(nz - 1, -1, -1):
            if float(u_arr[k]) > min_cntr_u and float(m_arr[k]) > min_m:
                min_m = float(m_arr[k])
                break

    if max_m > 0.0:
        for k in range(nz):
            xa[o16][k] = xa[o16][k] + xa[ni56][k] + xa[co56][k]
            xa[co56][k] = 0.0
            xa[ni56][k] = 0.0
        max_m = min(max_m, float(m_arr[0]))
        if min_m < 0.0:
            min_m = max_m - new_ni * msun
            mp1 = float(m_arr[0])
            for k in range(nz):
                m00 = mp1
                mp1 = m00 - float(dm[k])
                if mp1 >= max_m:
                    continue
                if m00 <= max_m and mp1 >= min_m:
                    for j in range(species):
                        xa[j][k] = 0.0
                    xa[ni56][k] = 1.0
                else:
                    dm_ov = min(m00, max_m) - max(mp1, min_m)
                    f_rem = max(0.0, min(1.0, 1.0 - dm_ov / float(dm[k])))
                    for j in range(species):
                        xa[j][k] = f_rem * xa[j][k]
                    xa[ni56][k] = 0.0
                    xa[ni56][k] = 1.0 - fortran_sum(
                        xa[j][k] for j in range(species)
                    )
        else:
            min_m = max(min_m, m_center)
            if min_m >= max_m:
                raise RuntimeError("set_nico_mass: min_m >= max_m")
            new_ni_frac = new_ni * msun / (max_m - min_m)
            mp1 = float(m_arr[0])
            for k in range(nz):
                m00 = mp1
                mp1 = m00 - float(dm[k])
                if m00 <= min_m:
                    break
                if mp1 >= max_m:
                    continue
                dm_ov = (
                    float(dm[k])
                    if (m00 <= max_m and mp1 >= min_m)
                    else min(m00, max_m) - max(mp1, min_m)
                )
                xa[ni56][k] = 0.0
                jmax = max(range(species), key=lambda idx: xa[idx][k])
                if xa[jmax][k] < new_ni_frac:
                    raise RuntimeError("set_nico_mass: too much ni for cell")
                xa[ni56][k] = new_ni_frac * dm_ov / float(dm[k])
                xa[jmax][k] -= xa[ni56][k]
        mass_ni56 = (
            fortran_sum(float(dm[k]) * xa[ni56][k] for k in range(nz)) / msun
        )
        if abs(mass_ni56 - new_ni) > 1.0e-6 * new_ni:
            raise RuntimeError("set_nico_mass: bad new ni")
        return mass_ni56

    # `write(*,*) 'rescale Ni profile'` and the second abundance fixup
    # (`:291-300`).
    for k in range(nz):
        for j in range(species):
            xa[j][k] = max(0.0, min(1.0, float(xa[j][k])))
        xsum = fortran_sum(xa[j][k] for j in range(species))
        if abs(xsum - 1.0) > 1.0e-12:
            for j in range(species):
                xa[j][k] = xa[j][k] / xsum

    kcut = nz
    if final_call and stella_skip_inner_dm > 0.0:
        if u_arr is None and stella_skip_inner_v_limit >= 0.0:
            raise KeyError("u")
        mcut = m_center + stella_skip_inner_dm * msun
        for k in range(nz - 1, -1, -1):
            v_ok = stella_skip_inner_v_limit < 0.0 or (
                u_arr is not None
                and float(u_arr[k]) >= stella_skip_inner_v_limit
            )
            if float(m_arr[k]) >= mcut and v_ok:
                kcut = k + 1
                break

    for k in range(nz):
        xa[ni56][k] += xa[co56][k]
        xa[co56][k] = 0.0
    mass_ni56 = (
        fortran_sum(float(dm[k]) * xa[ni56][k] for k in range(kcut)) / msun
    )
    mass_co56 = (
        fortran_sum(float(dm[k]) * xa[co56][k] for k in range(kcut)) / msun
    )
    old_nico = mass_ni56 + mass_co56
    if new_ni < 0.0:
        raise RuntimeError("bad mass set_nico_mass")
    alfa_nico = _helpers.fdiv(new_ni, old_nico)
    for k in range(kcut):
        xo16 = xa[o16][k]
        old_xnico = xa[ni56][k] + xa[co56][k]
        new_xnico = alfa_nico * old_xnico
        dxnico = new_xnico - old_xnico
        xa[co56][k] = 0.0
        xa[ni56][k] = new_xnico
        if dxnico <= xo16:
            xa[o16][k] = xo16 - dxnico
        else:
            jmax = max(range(species), key=lambda idx: xa[idx][k])
            xa[jmax][k] -= dxnico
            if xa[jmax][k] <= 0.0:
                raise RuntimeError("failed in set_nico_mass")
    check_ni56 = (
        fortran_sum(float(dm[k]) * xa[ni56][k] for k in range(kcut)) / msun
    )
    if abs(check_ni56 - new_ni) > 1.0e-10 * max(1.0e-10, new_ni):
        raise RuntimeError("bad check mass in set_nico_mass")
    return new_ni


def do_boxcar_mixing(
    xa: list[list[float]],
    m_arr: list[float],
    dm: list[float],
    min_mass: float,
    max_mass: float,
    boxcar_nominal_mass: float,
    number_iterations: int,
) -> None:
    r"""Port of `do_boxcar_mixing` (`star/private/star_utils.f90:1983-2026`,
    called through `smooth_xa_by_boxcar_mass`, `star/public/star_lib.f90:
    2691-2704`), mutating species-major `xa` `(species, nz)` in place.

    Each pass walks `k_inner` from the centre outwards and replaces the
    composition of the cells from `k_inner` out to where the summed mass
    first exceeds the boxcar by their mass-weighted mean. Masses are in
    $M_\odot$; `m_arr` and `dm` in g. The caller sets `need_to_setvars`,
    as upstream does at `:2025`.
    """
    nz = len(dm)
    species = len(xa)
    msun = constants.MSUN
    target_mass = boxcar_nominal_mass * msun
    min_m = min_mass * msun
    max_m = max_mass * msun
    for _ in range(number_iterations):
        for k_inner in range(nz - 1, -1, -1):
            if float(m_arr[k_inner]) < min_m:
                continue
            dm_sum = 0.0
            k_outer = 0
            for k in range(k_inner, -1, -1):
                dm_sum = dm_sum + float(dm[k])
                if dm_sum > target_mass:
                    k_outer = k
                    break
            if float(m_arr[k_outer]) > max_m:
                continue
            actual_mass = dm_sum
            for j in range(species):
                xsum = 0.0
                for k in range(k_outer, k_inner + 1):
                    xsum = xsum + xa[j][k] * float(dm[k])
                for k in range(k_outer, k_inner + 1):
                    xa[j][k] = xsum / dm_sum
            if actual_mass < target_mass:
                break


def species_major_xa(state: FieldReadable) -> list[list[float]]:
    """Return the snapshot's `xa` `(nz, species)` as `(species, nz)` lists."""
    xa_zone = require_field(state, "xa")
    nz = int(require_field(state, "nz"))
    species = int(require_field(state, "species"))
    return [[float(xa_zone[k][j]) for k in range(nz)] for j in range(species)]


def zone_major_xa(xa: list[list[float]]) -> list[list[float]]:
    """Return species-major `xa` as the `(nz, species)` `xa` update."""
    species = len(xa)
    nz = len(xa[0]) if species else 0
    return [[xa[j][k] for j in range(species)] for k in range(nz)]


def call_set_nico_mass(
    state: FieldReadable,
    xa: list[list[float]],
    new_ni: float,
    final_call: bool,
    stella_params: dict[str, Any],
) -> float:
    """Call `set_nico_mass(s, ni56, co56, new_ni, final_call, ...)` on
    species-major `xa` with the star's slots, masses and controls
    (`:193-381`).
    """
    x_ctrl = require_field(state, "x_ctrl")
    return set_nico_mass_arrays(
        xa,
        require_field(state, "dm"),
        require_field(state, "m"),
        i_o16_1=int(require_field(state, "net_iso_o16")),
        i_ni56_1=int(require_field(state, "net_iso_ni56")),
        i_co56_1=int(require_field(state, "net_iso_co56")),
        new_ni=new_ni,
        m_center=float(require_field(state, "m_center")),
        he_core_mass=float(require_field(state, "he_core_mass")),
        x_ni_mass_start=float(x_ctrl[34]),
        x_ni_mass_end=float(x_ctrl[35]),
        u_flag=bool(require_field(state, "u_flag")),
        u_arr=require_field(state, "u")
        if bool(require_field(state, "u_flag"))
        else None,
        min_cntr_u=float(x_ctrl[36]),
        final_call=final_call,
        stella_skip_inner_dm=float(stella_params["stella_skip_inner_dm"]),
        stella_skip_inner_v_limit=float(
            stella_params["stella_skip_inner_v_limit"]
        ),
    )


def enable_magnetar(state: FieldReadable) -> None:
    """Guard magnetar injection (`:1038-1065`; deferred upstream bug `#245`).

    Upstream declares an uninitialized local `real(dp) :: age_days` at `:1040`
    and branches on it at `:1050-1062` whenever `x_ctrl(55) > 0`.
    """
    l_center = float(require_field(state, "x_ctrl")[54])
    if l_center <= 0.0:
        return
    raise RuntimeError(
        "ccsn_IIp: enable_magnetar (:1040, 1050-1062) branches on an "
        "uninitialized local age_days when x_ctrl(55) > 0 (#245, #169)"
    )


def compute_adjusted_v_center(state: FieldReadable) -> float:
    r"""Evaluate `adjust_v_center` in $\mathrm{cm\,s^{-1}}$ (`:928-938`)."""
    nz = int(require_field(state, "nz"))
    v_c = float(require_field(state, "v_center"))
    r_c = float(require_field(state, "r_center"))
    dt = float(require_field(state, "dt"))
    v_c = v_c - float(require_field(state, "cgrav")[nz - 1]) * float(
        require_field(state, "m_center")
    ) / (r_c * r_c)
    v_c = max(v_c, -float(require_field(state, "x_ctrl")[0]) * constants.CLIGHT)
    if r_c + v_c * dt < float(require_field(state, "center_r_lower_limit")):
        v_c = (float(require_field(state, "center_r_lower_limit")) - r_c) / dt
    return v_c


class CcsnIIpStarExtras(StarExtras):
    r"""Type II-P CCSN shock progression, low-density wind, $^{56}\mathrm{Ni}$
    mass rescaling, RTI mixing check, and STELLA export hooks from
    `star/test_suite/ccsn_IIp/src/run_star_extras.f90:31-1065` and
    `star/test_suite/ccsn_IIp/src/stella/stella.inc:2-646`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "alpha_mlt_routine": "other_alpha_mlt",
        "data_for_extra_profile_columns": "extra_profile_columns",
        "enable_magnetar": "extras_start_step",
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "extras_controls",
        "extras_finish_step": "extras_finish_step",
        "extras_photo_read": "other_photo_read",
        "extras_photo_write": "other_photo_write",
        "extras_start_step": "extras_start_step",
        "extras_startup": "extras_startup",
        "how_many_extra_profile_columns": "extra_profile_columns",
        "low_density_wind_routine": "other_wind",
        "read_inlist_stella": "extras_controls",
        "set_nico_mass": "extras_startup",
        # STELLA input files
        # (`star/test_suite/ccsn_IIp/src/stella/stella.inc:44-646`).
        "write_stella_data": "output",
        "write_stella_files": "output",
    }

    def other_photo_read(
        self, state: FieldReadable, records: list[bytes]
    ) -> None:
        """Restore shock bounds and initial state (`:1002-1021`)."""
        if len(records) != 2:
            raise ValueError(
                f"ccsn_IIp: expected 2 photo records, got {len(records)}"
            )
        rec0_size = struct.calcsize("<5d")
        if len(records[0]) != rec0_size:
            raise ValueError(
                f"ccsn_IIp: expected {rec0_size}-byte photo record 0, "
                f"got {len(records[0])} bytes"
            )
        rec1_size = struct.calcsize("<2did")
        if len(records[1]) != rec1_size:
            raise ValueError(
                f"ccsn_IIp: expected {rec1_size}-byte photo record 1, "
                f"got {len(records[1])} bytes"
            )
        (
            self.initial_nico,
            self.initial_m_center,
            self.initial_mass,
            self.initial_time,
            self.initial_he_core_mass,
        ) = struct.unpack("<5d", records[0])
        (
            self.start_m,
            self.stop_m,
            inlist_part,
            self.max_mass_h,
        ) = struct.unpack("<2did", records[1])
        expected_part = int(require_field(state, "x_integer_ctrl")[0])
        if int(inlist_part) != expected_part:
            raise ValueError(
                f"ccsn_IIp: photo was saved for inlist part {inlist_part}, "
                f"expected {expected_part}"
            )

    def other_photo_write(self, state: FieldReadable) -> list[bytes]:
        """`extras_photo_write`: two records, the second with the inlist
        part `x_integer_ctrl(I_INLIST_PART)`."""
        return [
            _helpers.unformatted_record(
                [
                    float(self.initial_nico),
                    float(self.initial_m_center),
                    float(self.initial_mass),
                    float(self.initial_time),
                    float(self.initial_he_core_mass),
                ]
            ),
            _helpers.unformatted_record(
                [
                    float(self.start_m),
                    float(self.stop_m),
                    int(require_field(state, "x_integer_ctrl")[0]),
                    float(self.max_mass_h),
                ]
            ),
        ]

    def __init__(self) -> None:
        self.stella_params: dict[str, Any] = {
            "save_stella_data_for_model_number": 0,
            "save_stella_data_when_terminate": True,
            "save_stella_data_filename": "mesa",
            "stella_num_points": 400,
            "stella_nz_extra": 0,
            "stella_min_surf_logrho": -100.0,
            "stella_min_velocity": 0.0,
            "stella_skip_inner_dm": 0.0,
            "stella_skip_inner_v_limit": 5.0e7,
            "stella_mdot_years_for_wind": 1.0,
            "stella_mdot_for_wind": 0.25,
            "stella_v_wind": 10.0,
            "stella_show_headers": False,
        }
        self.initial_nico = 0.0
        self.initial_m_center = 0.0
        self.initial_he_core_mass = 0.0
        self.initial_mass = 0.0
        self.initial_time = 0.0
        # `start_m` is module-level
        # (`star/test_suite/ccsn_IIp/src/run_star_extras.f90:95`) and NOT
        # zeroed in `extras_startup` (`:420-438`, where `part == -3` exits;
        # `#1491`).
        self.start_m = _INIT_REAL_SNAN
        self.stop_m = 0.0
        self.max_mass_h = -1.0

    def read_inlist_stella(self, case_dir: pathlib.Path | str) -> None:
        """Read `inlist_stella`
        (`star/test_suite/ccsn_IIp/src/stella/stella.inc:2-41`).
        """
        star_ccsn_stella.read_inlist_stella_into(case_dir, self.stella_params)

    def extras_controls(self, state: FieldReadable) -> None:
        """Reset per-stage Fortran module state and read `inlist_stella`
        (`:95, 105-132`).
        """
        # Upstream `./rn` spawns a fresh `./star` process per stage, resetting
        # module-level `-finit-real=snan` variables
        # (`star/test_suite/ccsn_IIp/src/run_star_extras.f90:95`, `#1491`).
        self.start_m = _INIT_REAL_SNAN
        self.stop_m = _INIT_REAL_SNAN
        self.max_mass_h = -1.0
        self.read_inlist_stella(str(require_field(state, "case_dir")))

    def other_alpha_mlt(self, state: FieldReadable) -> list[float] | None:
        """Set per-cell `alpha_mlt(1:nz)` via H1 mass fraction (`:138-161`)."""
        return star_core_collapse.compute_alpha_mlt_vector(state)

    def other_wind(
        self,
        state: FieldReadable,
        _l_surf: float,
        _m_surf: float,
        _r_surf: float,
        _t_surf: float,
    ) -> float:
        r"""Evaluate `low_density_wind_routine` in $M_\odot\,\mathrm{yr^{-1}}$
        (`:164-190`).
        """
        i_lnd = int(require_field(state, "i_lnd"))
        if i_lnd <= 0:
            return 0.0
        nz = int(require_field(state, "nz"))
        lnd = require_field(state, "lnd")
        dm = require_field(state, "dm")
        lnd_limit = constants.LN10 * (-14.5)
        msum = 0.0
        for k in range(nz):
            if float(lnd[k]) >= lnd_limit:
                break
            msum += float(dm[k])
        if msum == 0.0:
            return 0.0
        return (msum / constants.MSUN) / (
            float(require_field(state, "dt")) / constants.SECYER
        )

    def find_stop_m(
        self,
        state: FieldReadable,
        xa: list[list[float]] | None = None,
    ) -> tuple[float, float]:
        r"""Compute `(start_m, stop_m)` in $M_\odot$ for shock parts `1..5`
        (`:484-614`).

        The `find_inlist_partN_stop_m` searches read `s% xa` after
        `extras_startup` has smoothed it and run `set_nico_mass` (`:453-479`),
        so `xa`, species-major `(species, nz)`, is that edited abundance when
        the startup changed it; `None` reads the snapshot's.
        """

        def xa_row(name: str) -> Any:
            # `s% xa(net_iso(i<name>), :)` (`:406-408`).
            if xa is None:
                return require_field(state, f"xa_{name}")
            net_iso = require_field(state, "net_iso")
            if isinstance(net_iso, dict):
                slot = int(net_iso.get(name, 0))
            else:
                chem_id = chem_catalog.get_nuclide_index(name)
                slot = int(net_iso[chem_id - 1])
            if slot <= 0:
                raise KeyError(f"ccsn_IIp: find_stop_m: {name} not in net")
            return xa[slot - 1]

        nz = int(require_field(state, "nz"))
        msun = constants.MSUN
        m_center = float(require_field(state, "m_center"))
        star_mass = float(require_field(state, "star_mass"))
        m_arr = require_field(state, "m")
        x_ctrl = require_field(state, "x_ctrl")
        part = int(require_field(state, "x_integer_ctrl")[0])

        start_m = float(require_field(state, "shock_mass"))
        if start_m == 0.0:
            u_arr = require_field(state, "u")
            k_max = max(range(nz), key=lambda idx: float(u_arr[idx]))
            start_m = float(m_arr[k_max]) / msun
            if start_m >= 2.0 * m_center / msun:
                start_m = m_center / msun

        force_stop = float(x_ctrl[97])
        default_stop = float(x_ctrl[98])
        below_surf = float(x_ctrl[15])
        stop_m = 0.0
        if force_stop > 0.0:
            stop_m = force_stop
        elif part == 1:
            xa_o16 = xa_row("o16")
            xa_he4 = xa_row("he4")
            for k in range(nz):
                if float(xa_o16[k]) > float(xa_he4[k]):
                    m_k = float(m_arr[k])
                    stop_m = (0.15 * m_center + 0.85 * m_k) / msun
                    if stop_m <= start_m:
                        stop_m = (0.05 * m_center + 0.95 * m_k) / msun
                        if stop_m <= start_m:
                            stop_m = (0.01 * m_center + 0.99 * m_k) / msun
                            if stop_m <= start_m:
                                stop_m = 1.001 * start_m
                    break
            if stop_m == 0.0:
                if default_stop <= 0.0:
                    raise RuntimeError("failed to find stop_m")
                stop_m = default_stop
        elif part == 2:
            xa_h1 = xa_row("h1")
            xa_he4 = xa_row("he4")
            xa_o16 = xa_row("o16")
            k1 = -1
            for k in range(nz):
                if float(xa_he4[k]) > float(xa_h1[k]):
                    k1 = k
                    break
            if k1 >= 0:
                for k in range(k1 + 1, nz):
                    if float(xa_o16[k]) > float(xa_he4[k]):
                        f_he = float(x_ctrl[6])
                        stop_m = (
                            (1.0 - f_he) * float(m_arr[k])
                            + f_he * float(m_arr[k1])
                        ) / msun
                        break
            if stop_m == 0.0:
                if default_stop <= 0.0:
                    raise RuntimeError("failed to find stop_m")
                stop_m = default_stop
        elif part == 3:
            xa_h1 = xa_row("h1")
            xa_he4 = xa_row("he4")
            for k in range(nz):
                if float(xa_he4[k]) > float(xa_h1[k]):
                    stop_m = 0.95 * float(m_arr[k]) / msun + 0.05 * (
                        star_mass - 0.1
                    )
                    break
            if stop_m == 0.0:
                raise RuntimeError("failed to find stop_m")
        elif part == 4:
            stop_m = star_mass - below_surf
        elif part == 5 and below_surf > 0.0:
            stop_m = star_mass - below_surf

        if below_surf > 0.0:
            stop_m = min(stop_m, star_mass - below_surf)
        if start_m > stop_m and stop_m > 0.0:
            raise RuntimeError("extras_startup: start_m > stop_m")
        return start_m, stop_m

    def check_rti(self, state: FieldReadable) -> float:
        """Evaluate `check_rti` (`:764-789`), reproducing double `net_iso` at
        `:775` (`#246`, `#169`).
        """
        nz = int(require_field(state, "nz"))
        species = int(require_field(state, "species"))
        net_iso = require_field(state, "net_iso")
        m_arr = require_field(state, "m")
        xa_matrix = require_field(state, "xa")

        def net_iso_of(chem_id: int) -> int:
            # `s% net_iso(chem_id)`: the snapshot gives `net_iso` as a dict of
            # isotope name to 1-based slot (absent isotopes are 0), a test
            # may give upstream's chem-id-indexed array.
            if isinstance(net_iso, dict):
                name = chem_catalog.get_nuclide_info(chem_id).name.lower()
                return int(net_iso.get(name, 0))
            return int(net_iso[chem_id - 1])

        ih1 = chem_catalog.get_nuclide_index("h1")
        first_slot = net_iso_of(ih1)
        # A net slot is at most `species`, far below the number of chem ids,
        # so only a list shorter than that can make the second index fail.
        n_chem = first_slot if isinstance(net_iso, dict) else len(net_iso)
        if first_slot <= 0 or first_slot > n_chem:
            raise IndexError(
                f"ccsn_IIp: check_rti (:775) net_iso(ih1)={first_slot} out of "
                "bounds for double net_iso lookup (#246, #169)"
            )
        # Reproduce `s% net_iso(s% net_iso(ih1))` verbatim (#246, #169).
        second_slot = net_iso_of(first_slot)
        if second_slot <= 0 or second_slot > species:
            raise IndexError(
                "ccsn_IIp: check_rti (:775) double lookup "
                f"net_iso(net_iso(ih1))={second_slot} out of 1..{species} "
                "(#246, #169)"
            )

        h1_mass = -1.0
        for k in range(nz - 1):
            if (
                float(m_arr[k]) >= self.max_mass_h
                and float(m_arr[k + 1]) <= self.max_mass_h
            ):
                # The snapshot's `xa` is `(nz, species)`.
                h1_mass = float(xa_matrix[k][second_slot - 1])
                break
        if h1_mass < 0.0:
            raise RuntimeError("Error: Could not find h1 limit")
        if h1_mass < _H1_LIMIT * 2.0:
            raise RuntimeError("Error: RTI mxiing did not seem to work")
        return h1_mass

    def extras_startup(
        self, state: FieldReadable, restart: bool
    ) -> dict[str, Any] | None:
        """Initialize stage state or apply restart checks (`:383-546`)."""
        if (
            int(require_field(state, "net_iso_o16")) <= 0
            or int(require_field(state, "net_iso_he4")) <= 0
            or int(require_field(state, "net_iso_h1")) <= 0
        ):
            raise RuntimeError("missing o16, he4, or h1")
        if float(require_field(state, "logrho_min_opal_scvh_limit")) > -12.0:
            raise RuntimeError(
                "extras_startup: logRho_min_OPAL_SCVH_limit > -12"
            )

        x_ctrl = require_field(state, "x_ctrl")
        updates: dict[str, Any] = {}
        if not restart:
            self.initial_nico = 0.0
            self.stop_m = 0.0
            self.initial_m_center = float(require_field(state, "m_center"))
            self.initial_mass = float(require_field(state, "star_mass"))
            self.initial_time = float(require_field(state, "time"))
            self.initial_he_core_mass = float(
                require_field(state, "he_core_mass")
            )
            self.max_mass_h = -1.0

            part = int(require_field(state, "x_integer_ctrl")[0])
            if part == -3:
                if float(
                    require_field(state, "total_mass_for_inject_extra_ergs_sec")
                ) > 0.0 and bool(require_field(state, "v_flag")):
                    raise NotImplementedError(
                        "ccsn_IIp: extras_startup part -3 zeros "
                        "s% v(1:nz) (:430-435), which StarExtras updates do "
                        "not expose (#152)"
                    )
                return None

            if part == 4:
                nz = int(require_field(state, "nz"))
                xa_h1 = require_field(state, "xa_h1")
                m_arr = require_field(state, "m")
                for k in range(nz):
                    if float(xa_h1[k]) < _H1_LIMIT:
                        self.max_mass_h = float(m_arr[k])
                        break
                if self.max_mass_h < 0.0:
                    raise RuntimeError("Error: Could not find h1 limit")

            if part == 5 and float(x_ctrl[18]) > 0.0:
                raise NotImplementedError(
                    "ccsn_IIp: add_csm (:616-733) requires in-place "
                    "hydro/EOS cell reconstruction (#154)"
                )
            x_integer_ctrl = require_field(state, "x_integer_ctrl")
            m_center_msun = (
                float(require_field(state, "m_center")) / constants.MSUN
            )
            he_core_mass = float(require_field(state, "he_core_mass"))
            xa: list[list[float]] | None = None

            def smooth(
                i_start: int, i_end: int, i_box: int, i_iters: int
            ) -> None:
                nonlocal xa
                # `smooth_xa_by_boxcar_mass` with `min_mass = x_ctrl(start) +
                # M_center/Msun` and `max_mass = x_ctrl(end) + he_core_mass`
                # (`:453-460, 470-477`).
                if (
                    float(x_ctrl[i_box]) > 0.0
                    and int(x_integer_ctrl[i_iters]) > 0
                ):
                    if xa is None:
                        xa = species_major_xa(state)
                    do_boxcar_mixing(
                        xa,
                        require_field(state, "m"),
                        require_field(state, "dm"),
                        float(x_ctrl[i_start]) + m_center_msun,
                        float(x_ctrl[i_end]) + he_core_mass,
                        float(x_ctrl[i_box]),
                        int(x_integer_ctrl[i_iters]),
                    )

            smooth(44, 45, 46, 2)
            # `set_nico_mass(s, ni56, co56, x_ctrl(X_NI_MASS), .false., ...)`
            # (`:462-468`).
            if (
                int(require_field(state, "net_iso_ni56")) > 0
                and int(require_field(state, "net_iso_co56")) > 0
            ):
                xni56 = 0.0
                if float(x_ctrl[11]) > 0.0:
                    if xa is None:
                        xa = species_major_xa(state)
                    xni56 = call_set_nico_mass(
                        state, xa, float(x_ctrl[11]), False, self.stella_params
                    )
                self.initial_nico = xni56
            smooth(47, 48, 49, 3)
            if xa is not None:
                updates["xa"] = zone_major_xa(xa)
            if part == 1:
                # `s% cumulative_energy_error = 0d0  ! part1 reset` (:481-482).
                updates["cumulative_energy_error"] = 0.0

            self.start_m, self.stop_m = self.find_stop_m(state, xa)

        below_surf = float(x_ctrl[15])
        if below_surf > 0.0:
            self.stop_m = min(
                self.stop_m,
                float(require_field(state, "star_mass")) - below_surf,
            )
        if self.start_m > self.stop_m and self.stop_m > 0.0:
            raise RuntimeError("extras_startup: start_m > stop_m")
        if self.stop_m > 0.0:
            # `s% x_ctrl(X_STOP_M) = stop_m` (`:537-538`).
            new_x_ctrl = [float(v) for v in x_ctrl]
            new_x_ctrl[1] = self.stop_m
            updates["x_ctrl"] = new_x_ctrl
        return updates or None

    def extras_check_model(self, _state: FieldReadable) -> str:
        """Return `keep_going` (`:796-806`)."""
        return "keep_going"

    def extra_profile_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, list[float]]]:
        """Return `du` zero-column in shock part 3 (`:834-873`)."""
        if int(require_field(state, "x_integer_ctrl")[0]) == 3:
            return [("du", [0.0] * int(require_field(state, "nz")))]
        return []

    def extras_start_step(
        self, state: FieldReadable
    ) -> str | tuple[str, dict[str, Any]]:
        """Run the step-start control changes of `extras_start_step`
        (`:877-948`): the part-1 `max_timestep` release, `turn_off_rti`,
        `enable_magnetar`, `adjust_delta_lgL` and `adjust_v_center`, returned
        as updates applied before the step.
        """
        updates: dict[str, Any] = {}
        part = int(require_field(state, "x_integer_ctrl")[0])
        if part == 1 and int(require_field(state, "model_number")) >= 1000:
            # `s% max_timestep = 0  ! turn off limit` (`:891-892`).
            updates["max_timestep"] = 0.0
        x_ctrl = require_field(state, "x_ctrl")
        age_days = float(require_field(state, "star_age")) * 365.25
        if (
            float(x_ctrl[13]) > 0.0
            and age_days >= float(x_ctrl[13])
            and float(require_field(state, "rti_c")) > 0.0
        ):
            # `turn_off_rti` (`:896-899, 914-925`).
            updates.update(
                {
                    "rti_c": 0.0,
                    "rti_log_max_boost": 0.0,
                    "rti_m_full_boost": -1.0,
                    "rti_m_no_boost": 0.0,
                    "dedt_rti_diffusion_factor": 1.0,
                    "composition_rti_diffusion_factor": 1.0,
                }
            )
        enable_magnetar(state)
        if age_days >= float(x_ctrl[31]):
            # `adjust_delta_lgL` (`:903-905, 941-946`): with the default
            # `x_ctrl(32) = 0` this runs every step, zeroing the inlists'
            # `delta_lgL` limits, as upstream does (deferred #949).
            updates["delta_lgl_limit"] = float(x_ctrl[32])
            updates["delta_lgl_hard_limit"] = float(x_ctrl[33])
        if (
            bool(require_field(state, "x_logical_ctrl")[0])
            and float(require_field(state, "dt")) > 0.0
        ):
            # `adjust_v_center` (`:907-909, 928-938`).
            updates["v_center"] = compute_adjusted_v_center(state)
        if updates:
            return ("keep_going", updates)
        return "keep_going"

    def write_stella_data(self, state: FieldReadable) -> None:
        """Write `<fname>.hyd` and `<fname>.abn`
        (`star/test_suite/ccsn_IIp/src/stella/stella.inc:44-646`).
        """
        star_ccsn_stella.write_stella_data(state, self.stella_params)

    def extras_finish_step(self, state: FieldReadable) -> str | dict[str, Any]:
        """Stop when `shock_mass >= x_ctrl(2)` and guard `restore_nico_mass` /
        STELLA output (`:952-1000`).
        """
        x_ctrl = require_field(state, "x_ctrl")
        stop_m_target = float(x_ctrl[1])
        if stop_m_target <= 0.0:
            return "keep_going"
        result: str | dict[str, Any] = "keep_going"
        if float(require_field(state, "shock_mass")) >= stop_m_target:
            # `s% termination_code = t_extras_finish_step` (`:970-971`).
            result = {
                "action": "terminate",
                "message": "shock has reached target location",
                "termination_code_slot": "t_extras_finish_step",
            }
            # `restore_nico_mass` (`:972, 986-997`).
            if (
                int(require_field(state, "net_iso_ni56")) > 0
                and int(require_field(state, "net_iso_co56")) > 0
                and float(x_ctrl[11]) > 0.0
            ):
                xa = species_major_xa(state)
                call_set_nico_mass(
                    state, xa, float(x_ctrl[11]), True, self.stella_params
                )
                result["updates"] = {"xa": zone_major_xa(xa)}
        # `write_stella_data` at `save_stella_data_for_model_number` in part 5
        # (`:978-982`).
        if int(require_field(state, "x_integer_ctrl")[0]) == 5 and int(
            get_field(state, "model_number", -1)
        ) == int(self.stella_params["save_stella_data_for_model_number"]):
            self.write_stella_data(state)
        return result

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Run part-5 `write_stella_data` and part-4 `check_rti` (`:738-792`).

        Part-5 `write_stella_data` (`:748-752`,
        `star/test_suite/ccsn_IIp/src/stella/stella.inc:44-646`) runs when
        `save_stella_data_when_terminate` is set, writing `<fname>.{hyd,abn}`
        in `case_dir` and enforcing all upstream `stop 'write_stella_files'`
        checks (`star/test_suite/ccsn_IIp/src/stella/stella.inc:406-409,
        434-437, 440-444, 453-456, 513-516, 541-544, 640-642`).
        """
        part = int(require_field(state, "x_integer_ctrl")[0])
        if part == 5 and bool(
            self.stella_params["save_stella_data_when_terminate"]
        ):
            self.write_stella_data(state)
        if part == 4 and bool(require_field(state, "rti_flag")):
            self.check_rti(state)
