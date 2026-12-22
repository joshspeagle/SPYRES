# SPDX-License-Identifier: GPL-3.0-or-later
"""STELLA handoff data writer for ``star/ccsn_IIp`` (``#1742``).

Line-for-line port of ``read_inlist_stella``, ``write_stella_data``,
``write_stella_files``, and ``interp1`` from
``star/test_suite/ccsn_IIp/src/stella/stella.inc:2-646`` plus
``inlist_stella:1-14``.
"""

from __future__ import annotations

import math
import pathlib
from typing import Any

import numpy as np

from spyres import _rust, constants
from spyres.extras import FieldReadable
from tests.case_extras import _helpers
from tests.case_extras._helpers import fortran_sum, get_field, require_field

# Lodders 2009 na/n (`star/test_suite/ccsn_IIp/src/stella/stella.inc:345`).
_F_NA23 = 0.044538489161177
# Lodders 2009 al/n (`star/test_suite/ccsn_IIp/src/stella/stella.inc:346`).
_F_AL27 = 0.0766594958504439
# `star/test_suite/ccsn_IIp/src/stella/stella.inc:372`.
_MINX = 1.0e-30

_STELLA_ISOTOPES: tuple[str, ...] = (
    "h1",
    "he3",
    "he4",
    "c12",
    "n14",
    "o16",
    "ne20",
    "mg24",
    "si28",
    "s32",
    "ar36",
    "ca40",
    "ti44",
    "cr48",
    "cr60",
    "fe52",
    "fe54",
    "fe56",
    "co56",
    "ni56",
)


def parse_nml_scalar(raw: str) -> Any:
    """Parse a Fortran namelist scalar (`bool`, `int`, `float`, `str`)."""
    text = raw.strip().rstrip(",").strip()
    low = text.lower()
    if low in (".true.", "t"):
        return True
    if low in (".false.", "f"):
        return False
    if (text.startswith("'") and text.endswith("'")) or (
        text.startswith('"') and text.endswith('"')
    ):
        return text[1:-1]
    if any(ch in low for ch in (".", "d", "e")):
        return float(text.replace("D", "e").replace("d", "e"))
    return int(text)


def read_inlist_stella_into(
    case_dir: pathlib.Path | str,
    params: dict[str, Any],
) -> None:
    """Populate ``params`` from ``&stella`` in ``case_dir/inlist_stella``
    (``star/test_suite/ccsn_IIp/src/stella/stella.inc:2-41``).
    """
    nml_path = pathlib.Path(case_dir) / "inlist_stella"
    raw = nml_path.read_text(encoding="utf-8")
    in_nml = False
    found = False
    for raw_line in raw.splitlines():
        code = raw_line.split("!", 1)[0].strip()
        if not code:
            continue
        low = code.lower()
        if not in_nml:
            if low.startswith("&stella"):
                in_nml = True
                found = True
            continue
        if low == "/" or low.startswith("/"):
            break
        if "=" not in code:
            raise ValueError(f"Malformed &stella line: {code!r}")
        key, val_str = (part.strip() for part in code.split("=", 1))
        key_low = key.lower()
        if key_low not in params:
            raise ValueError(f"Unknown &stella control: {key!r}")
        params[key_low] = parse_nml_scalar(val_str)
    if not found:
        raise ValueError(f"Missing &stella namelist in {nml_path}")


def fortran_1pe(v: float, w: int, d: int) -> str:
    """Format ``v`` matching gfortran ``1PEw.d`` with ``-fno-sign-zero``
    (``utils/makefile_header:132``).
    """
    if math.isnan(v):
        body = "NaN"
    elif math.isinf(v):
        s = "Infinity" if v > 0.0 else "-Infinity"
        if len(s) <= w:
            body = s
        else:
            body = "Inf" if v > 0.0 else "-Inf"
    else:
        val = 0.0 if v == 0.0 else float(v)
        mant, ep = f"{val:.{d}e}".split("e")
        exp = int(ep)
        mag = abs(exp)
        sign = "-" if exp < 0 else "+"
        if mag <= 99:
            exp_field = f"E{sign}{mag:02d}"
        elif mag <= 999:
            exp_field = f"{sign}{mag:03d}"
        else:
            return "*" * w
        body = f"{mant}{exp_field}"
    if len(body) > w:
        return "*" * w
    return body.rjust(w)


def _interp1_pm(
    model_ks: np.ndarray,
    interp_ks: np.ndarray,
    v_old: list[float],
) -> np.ndarray:
    """Port ``interp1`` calling ``interpolate_vector(..., interp_pm, ...)``
    (``star/test_suite/ccsn_IIp/src/stella/stella.inc:637-643``).
    """
    arr = np.asarray(v_old, dtype=np.float64)
    try:
        coeffs = np.asarray(
            _rust.interp_pm(model_ks, arr), dtype=np.float64
        ).ravel()
        return np.asarray(
            _rust.interp_values(model_ks, coeffs, interp_ks), dtype=np.float64
        )
    except Exception as exc:
        raise RuntimeError(
            f"write_stella_files failed in interpolate_vector: {exc}"
        ) from exc


def write_stella_data(state: FieldReadable, params: dict[str, Any]) -> None:
    """Port ``write_stella_data``
    (``star/test_suite/ccsn_IIp/src/stella/stella.inc:44-55``).
    """
    write_stella_files(
        state,
        fname=str(params["save_stella_data_filename"]),
        min_surf_log_rho=float(params["stella_min_surf_logrho"]),
        min_velocity=float(params["stella_min_velocity"]),
        skip_inner_dm=float(params["stella_skip_inner_dm"]),
        skip_inner_v_limit=float(params["stella_skip_inner_v_limit"]),
        num_points=int(params["stella_num_points"]),
        nz_extra=int(params["stella_nz_extra"]),
        mdot_years_for_csm=float(params["stella_mdot_years_for_wind"]),
        mdot_for_csm=float(params["stella_mdot_for_wind"]),
        v_csm=float(params["stella_v_wind"]),
        show_headers=bool(params["stella_show_headers"]),
    )


def write_stella_files(
    state: FieldReadable,
    *,
    fname: str,
    min_surf_log_rho: float,
    min_velocity: float,
    skip_inner_dm: float,
    skip_inner_v_limit: float,
    num_points: int,
    nz_extra: int,
    mdot_years_for_csm: float,
    mdot_for_csm: float,
    v_csm: float,
    show_headers: bool,
) -> None:
    """Write ``<fname>.hyd`` and ``<fname>.abn`` into ``state["case_dir"]``
    (``star/test_suite/ccsn_IIp/src/stella/stella.inc:58-646``).
    """
    case_dir = pathlib.Path(str(get_field(state, "case_dir", ".")))
    net_iso_map = require_field(state, "net_iso")
    iso_slot: dict[str, int] = {
        name: int(net_iso_map.get(name, 0)) for name in _STELLA_ISOTOPES
    }

    nz = int(require_field(state, "nz"))
    n = num_points - nz_extra
    msun = constants.MSUN
    secyer = constants.SECYER
    ln10 = constants.LN10
    pi = constants.PI

    m_arr = require_field(state, "m")
    r_arr = require_field(state, "r")
    tau_arr = require_field(state, "tau")
    u_arr = require_field(state, "u")
    rho_arr = require_field(state, "rho")
    peos_arr = require_field(state, "peos")
    t_arr = require_field(state, "t")
    energy_arr = require_field(state, "energy")
    entropy_arr = require_field(state, "entropy")
    opacity_arr = require_field(state, "opacity")
    csound_arr = require_field(state, "csound")
    lnd_arr = require_field(state, "lnd")
    dm_arr = require_field(state, "dm")
    xa_arr = require_field(state, "xa")
    m_center_star = float(require_field(state, "m_center"))
    r_center_star = float(require_field(state, "r_center"))

    if nz_extra > 0:
        radius_wind = (
            float(r_arr[0]) + v_csm * 1.0e5 * mdot_years_for_csm * secyer
        )
    else:
        radius_wind = 0.0

    # `star/test_suite/ccsn_IIp/src/stella/stella.inc:157-176`.
    k_center = nz
    for k in range(nz, 0, -1):
        if float(m_arr[k - 1]) >= m_center_star + skip_inner_dm * msun:
            k_center = k
            break
    for k in range(k_center, 0, -1):
        if float(u_arr[k - 1]) > skip_inner_v_limit:
            k_center = k
            break
    k_surf = 1
    for k in range(1, k_center + 1):
        if float(lnd_arr[k - 1]) >= min_surf_log_rho * ln10:
            k_surf = k
            break

    # `star/test_suite/ccsn_IIp/src/stella/stella.inc:178-179`.
    i_ni56 = iso_slot["ni56"]
    i_co56 = iso_slot["co56"]
    if i_ni56 <= 0 or i_co56 <= 0:
        raise RuntimeError(
            "write_stella_files: ni56 and co56 must be present in net"
        )
    tot_ni56 = fortran_sum(
        float(dm_arr[k]) * float(xa_arr[k][i_ni56 - 1]) for k in range(k_center)
    )
    tot_co56 = fortran_sum(
        float(dm_arr[k]) * float(xa_arr[k][i_co56 - 1]) for k in range(k_center)
    )

    nz_mod = k_center - k_surf + 1
    model_ks = np.arange(1, nz_mod + 1, dtype=np.float64)
    kout = 10
    di = (nz_mod - kout) * 1.0 / (n - kout)
    interp_ks_list: list[float] = [
        1.0 + (k - 1) * di for k in range(1, n - kout + 1)
    ]
    for _ in range(n - kout + 1, n + 1):
        interp_ks_list.append(interp_ks_list[-1] + 1.0)
    interp_ks = np.asarray(interp_ks_list, dtype=np.float64)

    # `star/test_suite/ccsn_IIp/src/stella/stella.inc:218-225`.
    mmid = [0.0] * nz
    rmid = [0.0] * nz
    taumid = [0.0] * nz
    for k in range(nz - 1):
        mmid[k] = 0.5 * (float(m_arr[k]) + float(m_arr[k + 1]))
        rmid[k] = 0.5 * (float(r_arr[k]) + float(r_arr[k + 1]))
        taumid[k] = 0.5 * (float(tau_arr[k]) + float(tau_arr[k + 1]))
    mmid[nz - 1] = 0.5 * (float(m_arr[nz - 1]) + m_center_star)
    rmid[nz - 1] = 0.5 * (float(r_arr[nz - 1]) + r_center_star)
    taumid[nz - 1] = float(tau_arr[nz - 1])

    # Cell centers inner-to-outer
    # (`star/test_suite/ccsn_IIp/src/stella/stella.inc:228-261`).
    rev_idx = [k_center - k for k in range(1, nz_mod + 1)]
    mmid_out = _interp1_pm(model_ks, interp_ks, [mmid[j] for j in rev_idx])
    rmid_out = _interp1_pm(model_ks, interp_ks, [rmid[j] for j in rev_idx])
    u_out = _interp1_pm(model_ks, interp_ks, [float(u_arr[j]) for j in rev_idx])
    rho_out = _interp1_pm(
        model_ks, interp_ks, [float(rho_arr[j]) for j in rev_idx]
    )
    pressure_out = _interp1_pm(
        model_ks, interp_ks, [float(peos_arr[j]) for j in rev_idx]
    )
    temperature_out = _interp1_pm(
        model_ks, interp_ks, [float(t_arr[j]) for j in rev_idx]
    )
    energy_out = _interp1_pm(
        model_ks, interp_ks, [float(energy_arr[j]) for j in rev_idx]
    )
    entropy_out = _interp1_pm(
        model_ks, interp_ks, [float(entropy_arr[j]) for j in rev_idx]
    )
    opacity_out = _interp1_pm(
        model_ks, interp_ks, [float(opacity_arr[j]) for j in rev_idx]
    )
    tau_out = _interp1_pm(model_ks, interp_ks, [taumid[j] for j in rev_idx])
    v_div_csound_out = _interp1_pm(
        model_ks,
        interp_ks,
        [_helpers.fdiv(float(u_arr[j]), float(csound_arr[j])) for j in rev_idx],
    )

    iso_out: dict[str, np.ndarray] = {}
    for name in _STELLA_ISOTOPES:
        slot = iso_slot[name]
        if slot > 0:
            iso_out[name] = _interp1_pm(
                model_ks,
                interp_ks,
                [float(xa_arr[j][slot - 1]) for j in rev_idx],
            )

    if k_center == nz:
        m_center = m_center_star
        r_center = r_center_star
    else:
        m_center = float(m_arr[k_center])
        r_center = float(r_arr[k_center])
    rho_center = float(rho_arr[k_center - 1])

    hyd_lines: list[str] = []
    abn_lines: list[str] = []
    if show_headers:
        hyd_lines.append(
            "            " + "   n      mass IB        R IB           rho IB"
        )
    hyd_lines.append(
        fortran_1pe(0.0, 12, 6)
        + f"{n + nz_extra:5d}"
        + f"   {fortran_1pe(m_center / msun, 12, 6)}"
        + f"   {fortran_1pe(r_center, 12, 6)}"
        + f"   {fortran_1pe(rho_center, 12, 6)}"
    )
    if show_headers:
        hyd_labels = (
            "mass (Msun)",
            "radius (cm)",
            "density",
            "temperature",
            "velocity (cm/s)",
            "pressure",
            " ",
            "energy",
            "entropy",
            "opacity",
            "tau",
            "v_div_csound",
        )
        hyd_lines.append("".join(lbl.rjust(24) for lbl in hyd_labels))
        abn_labels_13 = ("mass", "dm", "r")
        abn_labels_14 = (
            "h",
            "he",
            "c",
            "n",
            "o",
            "ne",
            "na",
            "mg",
            "al",
            "si",
            "s",
            "ar",
            "ca",
            "fe",
            "",
            "co+ni",
        )
        abn_lines.append(
            "".join(lbl.rjust(13) for lbl in abn_labels_13)
            + "".join(lbl.rjust(14) for lbl in abn_labels_14)
        )

    # First pass over `i = 1..n` measuring `co56 + ni56`
    # (`star/test_suite/ccsn_IIp/src/stella/stella.inc:375-445`).
    total_co56 = 0.0
    total_ni56 = 0.0
    mass = m_center
    for i in range(n):
        m_prev = mass
        mass = float(mmid_out[i])
        dm = mass - m_prev
        norm = _normalize_stella_zone_abundances(iso_out, i)
        total_co56 = total_co56 + norm["co56"] * dm
        total_ni56 = total_ni56 + norm["ni56"] * dm
        if not math.isfinite(total_co56 + total_ni56):
            raise RuntimeError(
                "stop 'write_stella_files': "
                f"bad total_co56+total_ni56 at zone {i + 1}"
            )

    # Preserve `(tot_co56 + tot_ni56)` mass
    # (`star/test_suite/ccsn_IIp/src/stella/stella.inc:448-459`).
    f = _helpers.fdiv(tot_co56 + tot_ni56, total_co56 + total_ni56)
    o16_arr = iso_out.get("o16")
    co56_arr = iso_out.get("co56")
    ni56_arr = iso_out.get("ni56")
    for i in range(n):
        c_i = float(co56_arr[i]) if co56_arr is not None else 0.0
        n_i = float(ni56_arr[i]) if ni56_arr is not None else 0.0
        if o16_arr is not None:
            o_new = float(o16_arr[i]) - (f - 1.0) * (c_i + n_i)
            if o_new > 10.0 or o_new < 0.0:
                raise RuntimeError(
                    "stop 'write_stella_files': "
                    f"bad renormalized o16 at zone {i + 1}: {o_new}"
                )
            o16_arr[i] = o_new
        if co56_arr is not None:
            co56_arr[i] = f * c_i
        if ni56_arr is not None:
            ni56_arr[i] = f * n_i

    # Write `io_hyd` and `io_abn` rows
    # (`star/test_suite/ccsn_IIp/src/stella/stella.inc:461-568`).
    r = 0.0
    density = 0.0
    temperature = 0.0
    velocity = 0.0
    pressure = 0.0
    norm = {name: 0.0 for name in (*_STELLA_ISOTOPES, "na23", "al27")}
    total_co56 = 0.0
    total_ni56 = 0.0

    mass = m_center
    for i in range(n):
        m_prev = mass
        mass = float(mmid_out[i])
        dm = mass - m_prev
        r = float(rmid_out[i])
        density = float(rho_out[i])
        temperature = float(temperature_out[i])
        u_i = float(u_out[i])
        velocity = min_velocity if min_velocity > u_i else u_i
        pressure = float(pressure_out[i])
        energy = float(energy_out[i])
        entropy = float(entropy_out[i])
        opacity = float(opacity_out[i])
        tau = float(tau_out[i])
        v_div_csound = float(v_div_csound_out[i])
        hyd_vals = (
            mass / msun,
            r,
            density,
            temperature,
            velocity,
            pressure,
            0.0,
            energy,
            entropy,
            opacity,
            tau,
            v_div_csound,
        )
        hyd_lines.append(
            f"{i + 1:4d}" + "".join(fortran_1pe(v, 24, 16) for v in hyd_vals)
        )

        norm = _normalize_stella_zone_abundances(iso_out, i)
        total_co56 = total_co56 + norm["co56"] * dm
        total_ni56 = total_ni56 + norm["ni56"] * dm
        abn_lines.append(
            _format_abn_line(
                i + 1,
                mass / msun,
                dm / msun,
                r,
                norm,
            )
        )

    # Extra wind zones
    # (`star/test_suite/ccsn_IIp/src/stella/stella.inc:570-606`).
    if nz_extra > 0 and radius_wind > r:
        velocity = v_csm * 1.0e5
        k_wind = mdot_for_csm * msun / secyer / (4.0 * pi * velocity)
        dr = (radius_wind - r) / (nz_extra - 1)
        for i in range(1, nz_extra + 1):
            r_inner = r
            r = r_inner + dr
            vol = 4.0 * pi / 3.0 * (r * r * r - r_inner * r_inner * r_inner)
            density = k_wind / (r * r)
            dm = vol * density
            mass = mass + dm
            wind_hyd = (
                mass / msun,
                r,
                density,
                temperature,
                velocity,
                pressure,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            )
            hyd_lines.append(
                f"{n + i:4d}"
                + "".join(fortran_1pe(v, 24, 16) for v in wind_hyd)
            )
            abn_lines.append(
                _format_abn_line(
                    n + i,
                    mass / msun,
                    dm / msun,
                    r,
                    norm,
                )
            )

    (case_dir / f"{fname}.hyd").write_text(
        "\n".join(hyd_lines) + "\n", encoding="utf-8"
    )
    (case_dir / f"{fname}.abn").write_text(
        "\n".join(abn_lines) + "\n", encoding="utf-8"
    )


def _normalize_stella_zone_abundances(
    iso_out: dict[str, np.ndarray],
    zone_idx: int,
) -> dict[str, float]:
    """Normalize STELLA mass fractions for 0-based ``zone_idx``, preserving
    upstream ``fe56 = 0.0``
    (`star/test_suite/ccsn_IIp/src/stella/stella.inc:388-445, 488-545`).
    """
    vals = {
        name: float(iso_out[name][zone_idx]) if name in iso_out else 0.0
        for name in _STELLA_ISOTOPES
        # `star/test_suite/ccsn_IIp/src/stella/stella.inc:396-399`: `fe56 = 0`.
        if name != "fe56"
    }
    fe56 = 0.0
    n14_raw = vals["n14"]
    na23 = _F_NA23 * n14_raw
    al27 = _F_AL27 * n14_raw
    n14 = n14_raw - na23 - al27

    xsum = (
        vals["h1"]
        + vals["he3"]
        + vals["he4"]
        + vals["c12"]
        + n14
        + vals["o16"]
        + vals["ne20"]
        + na23
        + vals["mg24"]
        + al27
        + vals["si28"]
        + vals["s32"]
        + vals["ar36"]
        + vals["ca40"]
        + vals["ti44"]
        + vals["cr48"]
        + vals["cr60"]
        + vals["fe52"]
        + vals["fe54"]
        + fe56
        + vals["co56"]
        + vals["ni56"]
    )
    if xsum > 1.1 or xsum < 0.9 or not math.isfinite(xsum):
        raise RuntimeError(
            f"stop 'write_stella_files': bad raw xsum at zone {zone_idx + 1}: "
            f"{xsum}"
        )
    out = {
        "h1": vals["h1"] / xsum,
        "he3": vals["he3"] / xsum,
        "he4": vals["he4"] / xsum,
        "c12": vals["c12"] / xsum,
        "n14": n14 / xsum,
        "o16": vals["o16"] / xsum,
        "ne20": vals["ne20"] / xsum,
        "na23": na23 / xsum,
        "mg24": vals["mg24"] / xsum,
        "al27": al27 / xsum,
        "si28": vals["si28"] / xsum,
        "s32": vals["s32"] / xsum,
        "ar36": vals["ar36"] / xsum,
        "ca40": vals["ca40"] / xsum,
        "ti44": vals["ti44"] / xsum,
        "cr48": vals["cr48"] / xsum,
        "cr60": vals["cr60"] / xsum,
        "fe52": vals["fe52"] / xsum,
        "fe54": vals["fe54"] / xsum,
        "fe56": fe56 / xsum,
        "co56": vals["co56"] / xsum,
        "ni56": vals["ni56"] / xsum,
    }
    xsum2 = (
        out["h1"]
        + out["he3"]
        + out["he4"]
        + out["c12"]
        + out["n14"]
        + out["o16"]
        + out["ne20"]
        + out["na23"]
        + out["mg24"]
        + out["al27"]
        + out["si28"]
        + out["s32"]
        + out["ar36"]
        + out["ca40"]
        + out["ti44"]
        + out["cr48"]
        + out["cr60"]
        + out["fe52"]
        + out["fe54"]
        + out["fe56"]
        + out["co56"]
        + out["ni56"]
    )
    if xsum2 > 1.0001 or xsum2 < 0.9999:
        raise RuntimeError(
            "stop 'write_stella_files': "
            f"bad renormalized xsum at zone {zone_idx + 1}: {xsum2}"
        )
    return out


def _format_abn_line(
    zone_idx: int,
    mass_msun: float,
    dm_msun: float,
    r_cm: float,
    norm: dict[str, float],
) -> str:
    cols_13 = (mass_msun, dm_msun, r_cm)
    cols_14 = (
        norm["h1"],
        norm["he3"] + norm["he4"],
        norm["c12"],
        norm["n14"],
        norm["o16"],
        norm["ne20"],
        norm["na23"],
        norm["mg24"],
        norm["al27"],
        norm["si28"],
        norm["s32"],
        norm["ar36"],
        norm["ca40"],
        norm["fe52"] + norm["fe54"] + norm["fe56"],
        _MINX,
        norm["co56"] + norm["ni56"],
    )
    return (
        f"{zone_idx:4d}"
        + "".join(fortran_1pe(v, 13, 6) for v in cols_13)
        + "".join(
            fortran_1pe(v if v > _MINX else _MINX, 14, 6) for v in cols_14
        )
    )
