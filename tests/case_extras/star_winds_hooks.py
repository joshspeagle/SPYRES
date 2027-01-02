# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream wind, physics-hook, and magnetic-braking `StarExtras` ports
(`#231`).

Covers:
- `star/test_suite/other_physics_hooks/src/run_star_extras.f90:45-435`
- `star/test_suite/other_physics_hooks/src/other_winds/other_winds.inc:2-556`
- `star/test_suite/magnetic_braking/src/run_star_extras.f90:38-305`
"""

from __future__ import annotations

import math
import pathlib
import re
from collections.abc import Sequence
from typing import Any, ClassVar

from spyres import _rust, constants
from spyres.extras import FieldReadable, StarExtras
from tests.case_extras import _helpers
from tests.case_extras._helpers import get_field, require_field

_NML_KV_RE = re.compile(r"^([A-Za-z_]\w*)(?:\((\d+)\))?\s*=\s*(.+)$")
_NUM_OVERSHOOT_PARAM_SETS = 16


def _parse_fortran_float(raw: str) -> float:
    """Parse a Fortran real literal (`1d0`, `1.35d-12`, `-0.5`) to `float64`."""
    cleaned = raw.strip().rstrip(",").strip()
    return float(cleaned.replace("D", "E").replace("d", "e"))


def _read_namelist_entries(
    nml_path: pathlib.Path, block_name: str
) -> list[tuple[str, int | None, str]]:
    """Parse key/optional-index/value entries inside `&<block_name>`."""
    text = nml_path.read_text(encoding="utf-8")
    in_block = False
    found_block = False
    entries: list[tuple[str, int | None, str]] = []
    target_hdr = f"&{block_name.lower()}"
    for raw_line in text.splitlines():
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(target_hdr) and (
            len(low) == len(target_hdr) or not low[len(target_hdr)].isalnum()
        ):
            in_block = True
            found_block = True
            continue
        if in_block and low.startswith("/"):
            break
        if not in_block:
            continue
        m = _NML_KV_RE.match(line)
        if m is None:
            raise ValueError(f"Malformed &{block_name} line: {line!r}")
        idx = int(m.group(2)) if m.group(2) is not None else None
        val_str = m.group(3).strip().rstrip(",").strip()
        entries.append((m.group(1).lower(), idx, val_str))
    if not found_block:
        raise ValueError(f"Missing &{block_name} namelist in {nml_path}")
    return entries


def _cf(u: float, alpha: float, beta: float) -> float:
    """Finite cone-angle correction factor (`:276-293` of `other_winds`)."""
    xl = (beta + 1.0) * u - 1.0
    xl = xl * u / beta
    if abs(xl) <= 1.0e-3:
        return 1.0
    val = 1.0 - _rust.pow(1.0 - xl, 1.0 + alpha)
    val = val / xl
    return val / (1.0 + alpha)


def _phicr(vsquar: float) -> float:
    """Pauldrach `phi` function at `ucrit` (`:329-341` of `other_winds`)."""
    vsq = math.sqrt(vsquar)
    xl = _rust.log10(vsq)
    xl = 0.36 + xl
    xl = 0.3 * xl
    xl = _rust.pow(vsq, xl)
    return 3.0 * xl


def _betcr(alpha: float, delta: float) -> float:
    """Critical-point `beta` selector (`:358-387` of `other_winds`)."""
    if alpha <= 0.7:
        if delta < 0.03:
            return 2.0
        if delta < 0.055:
            return 1.0
        if delta < 0.085:
            return 0.7
        if delta < 0.095:
            return 0.5
        return 0.25
    if delta >= 0.03:
        if delta >= 0.095:
            return 0.7
        if delta <= 0.055:
            return 2.0
        return 1.0
    return 2.0


def _qq(beta: float, delta: float) -> float:
    """Piecewise `q(beta, delta)` helper (`:390-410` of `other_winds`)."""
    b = min(2.5, max(0.2, beta))
    if b >= 1.0:
        a = 15.0 * (b - 1.0) + 7.5
    elif b >= 0.7:
        a = 11.66667 * (b - 0.7) + 4.0
    elif b >= 0.5:
        a = 7.5 * (b - 0.5) + 2.5
    else:
        a = 5.28 * (b - 0.25) + 1.18
    return _rust.pow(a, delta - 1.0)


def _uc(alpha: float, _beta: float, delta: float, vsquar: float) -> float:
    """Reciprocal critical point `uc` (`:307-326` of `other_winds`)."""
    sigma = alpha * alpha * (1.0 - alpha) / vsquar
    xphi = _phicr(vsquar)
    sigma = sigma / (xphi * xphi)
    bbb = _betcr(alpha, delta)
    q = _qq(bbb, delta)
    xc = -2.0 * q / (sigma * 3.0)
    hilf = (1.46 / sigma) * (alpha + 1.0) * _rust.pow(alpha, 0.6)
    xc = _rust.pow(hilf, 1.0 / 3.0) + xc
    if xc < 1.03:
        xc = 1.03
    return 1.0 / xc


def _vaucr(vsound: float, vesc: float, alpha: float) -> float:
    """Critical-point velocity (`:344-355` of `other_winds`)."""
    vsq = vsound * vsound / (vesc * vesc)
    phi = _phicr(vsq)
    hilf = math.sqrt(phi / (1.0 - alpha))
    h = 1.0 - _rust.pow(1.0 - alpha, 2.0 / alpha)
    return vsound * (hilf / h)


def _xintap(alpha: float, beta: float, delta: float, ucrit: float) -> float:
    """Approximate wind velocity integral (`:413-460` of `other_winds`)."""
    q = _qq(beta, delta)
    hilfex = 1.0 / (1.0 - alpha)
    alaaf = _rust.pow(1.0 / (1.0 + alpha), hilfex)
    a0 = (1.0 + beta - alaaf) / beta
    a1 = a0 - alaaf
    b1 = alpha * hilfex / (2.0 * beta)
    b2 = b1 * (beta + 1.0)
    bet1 = 1.0 / (1.0 + beta)
    bet2 = bet1 * bet1
    bet3 = bet2 * bet1
    bet4 = bet3 * bet1
    bet5 = bet4 * bet1
    uc1 = ucrit
    uc2 = uc1 * uc1
    uc3 = uc2 * uc1
    uc4 = uc3 * uc1
    x = a0 * (uc1 - bet1 + hilfex * q * (uc3 - bet3) / 3.0)
    x = x - a1 * ((uc2 - bet2) / 2.0 + hilfex * q * (uc4 - bet4) / 4.0)
    x = x + bet1
    x = x + b1 * (bet2 / 2.0 + hilfex * q * bet4 / 4.0)
    x = x - b2 * (bet3 / 3.0 + hilfex * q * bet5 / 5.0)
    x = x + hilfex * q * bet3 / 3.0
    g = (1.0 / (a0 - a1 * uc1)) * _rust.pow(1.0 / (q * uc2 + 1.0), hilfex)
    z = (2.0 / alpha) * (1.0 - 1.0 / g)
    return g * (1.0 + math.sqrt(z)) * x


def _sigmae(yps: float, xihe: float) -> float:
    """Thomson scattering opacity per mass (`:486-493` of `other_winds`)."""
    return ((1.0 + xihe * yps) / (1.0 + 4.0 * yps)) * 0.3978


def _gammma(stlum: float, stmass: float, sig: float) -> float:
    """Eddington factor `Gamma` (`:496-500` of `other_winds`)."""
    return 7.655e-5 * sig * stlum / stmass


def _xmdcak(
    xk: float,
    alpha: float,
    stlum: float,
    stmass: float,
    sig: float,
    ga: float,
    teff: float,
) -> float:
    """Evaluate CAK mass-loss factor (`:463-483` of `other_winds`)."""
    hilfex = 1.0 / alpha
    hilf = _rust.pow(1.2762e23 * xk * stlum * 1.0e-10, hilfex)
    hiover = _rust.pow(1.0e10, hilfex)
    hilf = hilf * alpha / (1.2848e4 * math.sqrt(teff))
    hi = _rust.pow(
        sig * (1.0 - alpha) / (1.6671e27 * stmass * (1.0 - ga)),
        hilfex * (1.0 - alpha),
    )
    return hilf * hi * hiover


def _xmdfc(
    alpha: float,
    beta: float,
    delta: float,
    xint: float,
    ucrit: float,
    rst: float,
    vesc: float,
    yps: float,
    xmdcak_val: float,
) -> float:
    """Evaluate finite-cone-angle mass loss (`:510-535` of `other_winds`)."""
    d_val = (
        (3.92859e1 * (1.0 + 2.0 * yps) / (1.0 + 4.0 * yps))
        / (rst * rst)
        / vesc
        * 1.0e-11
        * math.sqrt((1.0 - alpha) / alpha)
    )
    hiexa = 1.0 / (alpha - delta)
    a_val = _rust.pow(d_val / math.sqrt(xint), hiexa * delta)
    b_val = _rust.pow(
        _cf(ucrit, alpha, beta) * (1.0 + _qq(beta, delta) * ucrit * ucrit),
        hiexa,
    )
    c_val = _rust.pow(xmdcak_val, hiexa * alpha) * 1.58661e-26
    return a_val * b_val * c_val


def eval_kuma_wind(
    xlogl: float, xlteff: float, stmass: float, xsurf: float
) -> tuple[float, float]:
    """Evaluate Kudritzki radiation-driven wind
    (`star/test_suite/other_physics_hooks/src/other_winds/other_winds.inc:220-556`).

    Args:
        xlogl: $\\log_{10}(L / L_\\odot)$ (dimensionless).
        xlteff: $\\log_{10}(T_{\\mathrm{eff}} / \\mathrm{K})$ (dimensionless).
        stmass: Stellar mass $M / M_\\odot$ (solar masses).
        xsurf: Surface hydrogen mass fraction $X$ (dimensionless).

    Returns:
        Tuple `(xmdfic, vinfkm)` giving mass-loss rate in
        $M_\\odot\\,\\mathrm{yr^{-1}}$ and terminal velocity in
        $\\mathrm{km\\,s^{-1}}$.
    """
    teff = _rust.exp10(xlteff)
    stlum = _rust.exp10(xlogl)
    ttt = teff / 5780.0
    ttt = ttt * ttt * ttt * ttt
    rst = math.sqrt(stlum / ttt)
    yps = (0.98 - xsurf) / (4.0 * xsurf)
    sig = _sigmae(yps, 2.0)
    ga = _gammma(stlum, stmass, sig)
    vesckm = 617.0 * math.sqrt(stmass * (1.0 - ga) / rst)
    vesc = vesckm * 1.0e5
    vsound = 9.085e3 * math.sqrt(((2.0 + 3.0 * yps) / (1.0 + 4.0 * yps)) * teff)
    vsquar = (vsound / vesc) * (vsound / vesc)

    xk, alpha, beta, delta = 0.085, 0.657, 1.0, 0.095
    ucrit = _uc(alpha, beta, delta, vsquar)
    xx = _xintap(alpha, beta, delta, ucrit)
    vc = _vaucr(vsound, vesc, alpha)
    xx = xx + (1.0 - alpha) * vc * vc / (alpha * vesc * vesc)
    vinfkm = vesckm * math.sqrt(xx) * math.sqrt(alpha / (1.0 - alpha))
    xmdca = _xmdcak(xk, alpha, stlum, stmass, sig, ga, teff)
    xmdfic = _xmdfc(alpha, beta, delta, xx, ucrit, rst, vesc, yps, xmdca)
    return xmdfic, vinfkm


def eval_grafener_wind(
    l_cgs: float,
    m_cgs: float,
    t_surf: float,
    x_surf: float,
    z_surf: float,
    scaling_factor: float = 1.0,
) -> float:
    """Evaluate Grafener & Hamann (2008) WR wind
    (`star/test_suite/other_physics_hooks/src/other_winds/other_winds.inc:70-95`).

    Args:
        l_cgs: Surface luminosity $L$ in $\\mathrm{erg\\,s^{-1}}$.
        m_cgs: Stellar mass $M$ in $\\mathrm{g}$.
        t_surf: Surface temperature $T_{\\mathrm{surf}}$ in $\\mathrm{K}$.
        x_surf: Surface hydrogen mass fraction $X$ (dimensionless).
        z_surf: Surface metal mass fraction $Z$ (dimensionless).
        scaling_factor: Multiplicative `Grafener_scaling_factor`.

    Returns:
        Wind mass-loss rate $w$ in $M_\\odot\\,\\mathrm{yr^{-1}}$.
    """
    gamma_edd = (
        _rust.exp10(-4.813)
        * (1.0 + x_surf)
        * (l_cgs / constants.LSUN)
        * (constants.MSUN / m_cgs)
    )
    lg_z = _rust.log10(z_surf / 0.019)
    beta = 1.727 + 0.250 * lg_z
    gammazero = 0.326 - 0.301 * lg_z - 0.045 * lg_z * lg_z
    if gammazero > gamma_edd:
        return 0.0
    log_mdot = (
        10.046
        - 3.5 * _rust.log10(t_surf)
        + beta * _rust.log10(gamma_edd - gammazero)
        + 0.42 * _rust.log10(l_cgs / constants.LSUN)
        - 0.45 * x_surf
    )
    return _rust.exp10(log_mdot) * scaling_factor


def wr_hamann(xsl: float, xhs: float, znow: float) -> float:
    """Evaluate Hamann et al. (1982, 1995) wind (`:192-217` of `other_winds`).

    Args:
        xsl: Surface luminosity $L$ in $\\mathrm{erg\\,s^{-1}}$.
        xhs: Surface hydrogen mass fraction $X_{\\mathrm{s}}$ (dimensionless).
        znow: Effective metallicity $Z$ (dimensionless).

    Returns:
        Unscaled WR wind rate in $M_\\odot\\,\\mathrm{yr^{-1}}$.
    """
    xlogl = _rust.log10(xsl / constants.LSUN)
    logz = _rust.log10(max(1.0e-20, znow) / 0.02)
    if xlogl > 4.5:
        xlogmd = 1.5 * xlogl - 2.85 * xhs - 11.95 + 0.86 * logz
    else:
        xlogmd = 6.8 * xlogl - 2.85 * xhs - 35.8 + 0.86 * logz
    return _rust.exp10(xlogmd)


def _stern51_h_rich(
    l_cgs: float,
    m_cgs: float,
    r_cgs: float,
    teff: float,
    x_surf: float,
    xhs: float,
    xhc: float,
    zbase: float,
    z_fe: float,
    z_cno: float,
) -> float:
    """Compute `Stern51` wind for `X_surf > 0.3` (`:146-175`)."""
    znow = max(
        0.0,
        min(1.0, 0.02 * (0.5 * (z_fe / 1.32e-3) + 0.5 * (z_cno / 0.01868))),
    )
    if xhc < 1.0e-6:
        logmd = (
            1.24 * _rust.log10(l_cgs / constants.LSUN)
            + 0.16 * _rust.log10(m_cgs / constants.MSUN)
            + 0.81 * _rust.log10(r_cgs / constants.RSUN)
            - 14.016
        )
        dms = _rust.exp10(logmd)
    else:
        dms, _ = eval_kuma_wind(
            _rust.log10(l_cgs / constants.LSUN),
            _rust.log10(teff),
            m_cgs / constants.MSUN,
            xhs,
        )
    dms = dms * _rust.pow(znow / 0.02, 0.69)
    if x_surf <= 0.45:
        znow = max(zbase, 1.0e-6)
        dms1 = dms
        dms2 = wr_hamann(l_cgs, xhs, znow) / 10.0
        xxx = (xhs - 0.375) * 12.0
        fff = 0.25 * (2.0 - 3.0 * xxx + xxx * xxx * xxx)
        dms = max(dms1, (1.0 - fff) * dms1 + fff * dms2)
    return dms


def eval_stern51_wind(
    state: FieldReadable,
    l_cgs: float,
    m_cgs: float,
    r_cgs: float,
    teff: float,
    x_surf: float,
    z_surf: float,
) -> float:
    """Evaluate Stern51 composite wind (`:114-189` of `other_winds`)."""
    zbase = float(require_field(state, "zbase"))
    if zbase < 0.0:
        raise ValueError("must set Zbase to use stern51 wind")
    z_fe = zbase * 0.07
    z_cno = z_surf - z_fe
    if bool(require_field(state, "has_h1_iso")):
        xhs = float(require_field(state, "surface_h1"))
        xhc = float(require_field(state, "center_h1"))
    else:
        xhs = x_surf
        xhc = 0.0
    if x_surf > 0.3:
        return _stern51_h_rich(
            l_cgs, m_cgs, r_cgs, teff, x_surf, xhs, xhc, zbase, z_fe, z_cno
        )
    znow = max(zbase, 1.0e-6)
    dms = wr_hamann(l_cgs, xhs, znow) / 10.0
    if z_cno >= znow:
        dms = dms * (1.0 + 19.0 * (z_cno - znow) / (1.0 - znow))
    return dms


def _apply_xtrans_pass(
    out: list[float],
    xa: Any,
    peos: Any,
    rho: Any,
    grav: Any,
    r_arr: Any,
    *,
    nz: int,
    step: int,
    xtra_coef: float,
    xtra_dist: float,
) -> None:
    """Apply one directional pass of `xtrans_mesh_factor` (`:62-104`)."""
    if xtra_coef == 1.0 or nz <= 0:
        return
    start_k = 0 if step > 0 else nz - 1
    limit_k = nz - 1 if step > 0 else 0
    direction = -1.0 if step > 0 else 1.0
    prev_jmax = max(
        range(len(xa[start_k])), key=lambda idx: float(xa[start_k][idx])
    )
    k = start_k + step
    while (k < nz) if step > 0 else (k >= 0):
        jmax = max(range(len(xa[k])), key=lambda idx: float(xa[k][idx]))
        if jmax != prev_jmax:
            prev_jmax = jmax
            hp = float(peos[k]) / (float(rho[k]) * float(grav[k]))
            r_extra = max(0.0, float(r_arr[k]) + direction * xtra_dist * hp)
            while True:
                rk = float(r_arr[k])
                if (rk < r_extra) if step > 0 else (rk > r_extra):
                    break
                if xtra_coef < out[k]:
                    out[k] = xtra_coef
                if k == limit_k:
                    break
                k += step
        k += step


def _check_integer_timestep_limit(
    limit: int,
    hard_limit: int,
    value: int,
    skip_hard_limit: bool,
    dt_limit_ratio: float,
) -> tuple[str, float]:
    """Port `check_integer_limit` (`star/private/timestep.f90:384-408`)."""
    if value > hard_limit > 0 and not skip_hard_limit:
        return "retry", dt_limit_ratio
    if value <= 0 or limit <= 0:
        return "keep_going", dt_limit_ratio
    ratio = float(value) / float(limit) - 0.05
    return "keep_going", 0.0 if ratio <= 1.0 else ratio


def _check_change_timestep_limit(
    delta_value: float,
    lim_in: float,
    hard_lim_in: float,
    time_delta_coeff: float,
    skip_hard_limit: bool,
    dt_limit_ratio: float,
) -> tuple[str, float]:
    """Port `check_change` (`star/private/timestep.f90:732-766`)."""
    abs_change = abs(delta_value)
    lim = lim_in * time_delta_coeff
    hard_lim = hard_lim_in * time_delta_coeff
    if hard_lim > 0.0 and abs_change > hard_lim and not skip_hard_limit:
        return "retry", dt_limit_ratio
    if lim <= 0.0:
        return "keep_going", dt_limit_ratio
    ratio = abs_change / lim
    return "keep_going", 0.0 if ratio <= 1.0 else ratio


class OtherPhysicsHooksStarExtras(StarExtras):
    """Physics-hook test harness from
    `star/test_suite/other_physics_hooks/src/run_star_extras.f90:45-435` and
    its included `other_winds`, `overshoot_dbl_exp`, `timestep_limit`, and
    `xtrans_mesh_factor` modules.

    Upstream routines without an engine counterpart are declared `inert`
    because they leave the run unchanged for this case's inlists:
    `my_other_eos_results` adds `0` to `res(i_lnPgas)` (`:303`); it never
    sets its `intent(out)` `ierr`
    (`star/test_suite/other_physics_hooks/src/run_star_extras.f90:275-305`),
    which `eos/private/eosdt_eval.f90:256-261` returns to the EOS call, so
    upstream reads an undefined value there; SPYRES reproduces the value
    MESA keeps in practice, `0` (no error), deferred `#827`. That `0` is
    measured: a MESA `26.4.1` tap after every hook call of a full run found
    `ierr = 0` in all 3,493,905 calls
    (`benchmarks/fortran_mesa/eos_ierr_tap/`);
    `my_other_eos_frac` and `my_other_eos_component` are installed with
    `use_other_eos_component = .false.` (`:67`); `my_close_gaps` replaces
    `close_gaps`, which returns at once for the default
    `min_convective_gap`, `min_thermohaline_gap` and `min_semiconvection_gap`
    of `-1` (`star/private/mix_info.f90:1129`,
    `star/defaults/controls.defaults:3619, 3630, 3658`; no case inlist sets
    them), and its own loop is `.false. .and. ...` (`:410`);
    `my_other_pressure` sets `extra_pressure = 0` (`:429-431`), the same as
    the engine's default `other_pressure` hook (`default_other_pressure`,
    `star/other/other_pressure.f90:30-45`), which runs because
    `extras_controls` sets `use_other_pressure` (`:80`); the
    `use_other_pressure` paths then add that zero
    (`star/private/star_utils.f90:3436`, `hydro_energy.f90:747-755`).
    In the case's `other_winds` include, `mdote` (lines 538-556) computes
    outputs `eval_kuma_wind` never reads (line 239), and `gdel` (lines
    296-304) is never called.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "betcr": "other_wind",
        "cf": "other_wind",
        "check_delta_mdot": "other_timestep_limit",
        "check_dlgt_change": "other_timestep_limit",
        "check_rotation_steps_limit": "other_timestep_limit",
        "coeff": "other_wind",
        "eval_grafener_wind": "other_wind",
        "eval_kudritzki_wind": "other_wind",
        "eval_kuma_wind": "other_wind",
        "eval_overshoot_dbl_exp": "other_overshooting_scheme",
        "eval_stern51_wind": "other_wind",
        "extras_controls": "extras_controls",
        "gammma": "other_wind",
        "gdel": "inert",
        "mdote": "inert",
        "my_close_gaps": "inert",
        "my_kap_get": "other_kap_get",
        "my_other_eos_component": "inert",
        "my_other_eos_frac": "inert",
        # Its `ierr` is never set upstream (class docstring); MESA keeps `0`,
        # measured in `benchmarks/fortran_mesa/eos_ierr_tap/` (`#827`).
        "my_other_eos_results": "inert",
        "my_other_pressure": "inert",
        "my_rate_get": "other_rate_get",
        "my_screening": "other_screening",
        "other_mesh_delta_coeff_factor": "other_mesh_delta_coeff_factor",
        "other_wind": "other_wind",
        "phicr": "other_wind",
        "qq": "other_wind",
        "read_inlist_other_timestep_limit": "extras_controls",
        "read_inlist_other_winds": "extras_controls",
        "read_inlist_overshoot_dbl_exp": "extras_controls",
        "read_inlist_xtrans_mesh_factor": "extras_controls",
        "set_other_timestep_limit": "other_timestep_limit",
        "sigmae": "other_wind",
        "uc": "other_wind",
        "vaucr": "other_wind",
        "vtherm": "other_wind",
        "wr_hamann": "other_wind",
        "xintap": "other_wind",
        "xmdcak": "other_wind",
        "xmdfc": "other_wind",
    }

    def __init__(self) -> None:
        self.wind_scheme = ""
        self.kudritzki_scaling_factor = 0.0
        self.grafener_scaling_factor = 0.0
        self.stern51_scaling_factor = 0.0
        self._loaded_inlist = False

        self.overshoot_f2 = [0.0] * _NUM_OVERSHOOT_PARAM_SETS
        self.overshoot_d2 = [0.0] * _NUM_OVERSHOOT_PARAM_SETS
        self._loaded_overshoot = False

        self.delta_lg_t_limit = 0.5
        self.delta_lg_t_hard_limit = -1.0
        self.delta_lg_t_limit_min_lg_t = 1.0e99
        self.rotation_steps_limit = 500
        self.rotation_steps_hard_limit = 700
        self.delta_mdot_atol = 1.0e-3
        self.delta_mdot_rtol = 0.5
        self.delta_mdot_limit = -1.0
        self.delta_mdot_hard_limit = -1.0
        self._loaded_timestep_limit = False

        self.xtra_coef_above_xtrans = 1.0
        self.xtra_coef_below_xtrans = 1.0
        self.xtra_dist_above_xtrans = 0.0
        self.xtra_dist_below_xtrans = 0.0
        self._loaded_xtrans = False

    def read_inlist_other_winds(self, case_dir: pathlib.Path | str) -> None:
        """Read `inlist_other_winds` (`:2-33` of `other_winds`)."""
        self.wind_scheme = ""
        self.kudritzki_scaling_factor = 0.0
        self.grafener_scaling_factor = 0.0
        self.stern51_scaling_factor = 0.0
        nml_path = pathlib.Path(case_dir) / "inlist_other_winds"
        for key, _idx, val_str in _read_namelist_entries(
            nml_path, "other_winds"
        ):
            if key == "wind_scheme":
                self.wind_scheme = val_str.strip("'\"")
            elif key == "kudritzki_scaling_factor":
                self.kudritzki_scaling_factor = _parse_fortran_float(val_str)
            elif key == "grafener_scaling_factor":
                self.grafener_scaling_factor = _parse_fortran_float(val_str)
            elif key == "stern51_scaling_factor":
                self.stern51_scaling_factor = _parse_fortran_float(val_str)
            else:
                raise ValueError(f"Unknown &other_winds control: {key!r}")
        self._loaded_inlist = True

    def read_inlist_overshoot_dbl_exp(
        self, case_dir: pathlib.Path | str
    ) -> None:
        """Read `inlist_overshoot_dbl_exp` (`:3-32` of `overshoot_dbl_exp`)."""
        self.overshoot_f2 = [0.0] * _NUM_OVERSHOOT_PARAM_SETS
        self.overshoot_d2 = [0.0] * _NUM_OVERSHOOT_PARAM_SETS
        nml_path = pathlib.Path(case_dir) / "inlist_overshoot_dbl_exp"
        for key, idx, val_str in _read_namelist_entries(
            nml_path, "overshoot_dbl_exp"
        ):
            pos = 0 if idx is None else idx - 1
            if not (0 <= pos < _NUM_OVERSHOOT_PARAM_SETS):
                raise ValueError(
                    f"&overshoot_dbl_exp index {idx} out of range 1..16"
                )
            val = _parse_fortran_float(val_str)
            if key == "overshoot_f2":
                self.overshoot_f2[pos] = val
            elif key == "overshoot_d2":
                self.overshoot_d2[pos] = val
            else:
                raise ValueError(f"Unknown &overshoot_dbl_exp control: {key!r}")
        self._loaded_overshoot = True

    def read_inlist_other_timestep_limit(
        self, case_dir: pathlib.Path | str
    ) -> None:
        """Read `inlist_other_timestep_limit` (`:3-39` of `timestep_limit`)."""
        self.delta_lg_t_limit = 0.5
        self.delta_lg_t_hard_limit = -1.0
        self.delta_lg_t_limit_min_lg_t = 1.0e99
        self.rotation_steps_limit = 500
        self.rotation_steps_hard_limit = 700
        self.delta_mdot_atol = 1.0e-3
        self.delta_mdot_rtol = 0.5
        self.delta_mdot_limit = -1.0
        self.delta_mdot_hard_limit = -1.0
        nml_path = pathlib.Path(case_dir) / "inlist_other_timestep_limit"
        float_map = {
            "delta_lgt_limit": "delta_lg_t_limit",
            "delta_lgt_hard_limit": "delta_lg_t_hard_limit",
            "delta_lgt_limit_min_lgt": "delta_lg_t_limit_min_lg_t",
            "delta_mdot_atol": "delta_mdot_atol",
            "delta_mdot_rtol": "delta_mdot_rtol",
            "delta_mdot_limit": "delta_mdot_limit",
            "delta_mdot_hard_limit": "delta_mdot_hard_limit",
        }
        int_map = {
            "rotation_steps_limit": "rotation_steps_limit",
            "rotation_steps_hard_limit": "rotation_steps_hard_limit",
        }
        for key, _idx, val_str in _read_namelist_entries(
            nml_path, "other_timestep_limit"
        ):
            if key in float_map:
                setattr(self, float_map[key], _parse_fortran_float(val_str))
            elif key in int_map:
                setattr(self, int_map[key], int(val_str))
            else:
                raise ValueError(
                    f"Unknown &other_timestep_limit control: {key!r}"
                )
        self._loaded_timestep_limit = True

    def read_inlist_xtrans_mesh_factor(
        self, case_dir: pathlib.Path | str
    ) -> None:
        """Load `inlist_xtrans_mesh_factor` (`:3-34`)."""
        self.xtra_coef_above_xtrans = 1.0
        self.xtra_coef_below_xtrans = 1.0
        self.xtra_dist_above_xtrans = 0.0
        self.xtra_dist_below_xtrans = 0.0
        nml_path = pathlib.Path(case_dir) / "inlist_xtrans_mesh_factor"
        valid = {
            "xtra_coef_above_xtrans",
            "xtra_coef_below_xtrans",
            "xtra_dist_above_xtrans",
            "xtra_dist_below_xtrans",
        }
        for key, _idx, val_str in _read_namelist_entries(
            nml_path, "xtrans_mesh_factor"
        ):
            if key in valid:
                setattr(self, key, _parse_fortran_float(val_str))
            else:
                raise ValueError(
                    f"Unknown &xtrans_mesh_factor control: {key!r}"
                )
        self._loaded_xtrans = True

    def extras_controls(self, state: FieldReadable) -> dict[str, bool]:
        """Read the sub-inlists and enable the hooks (`:45-92`).

        `star/test_suite/other_physics_hooks/src/timestep_limit/timestep_limit_extras_controls.inc:1`
        and
        `star/test_suite/other_physics_hooks/src/xtrans_mesh_factor/xtrans_mesh_factor_extras_controls.inc:2`
        set
        `use_other_timestep_limit` and `use_other_mesh_delta_coeff_factor`;
        `:62`, `:71`, `:74` and `:80` set `use_other_kap`,
        `use_other_screening`, `use_other_rate_get` and `use_other_pressure`;
        the engine's default `other_pressure` zeroes `extra_pressure` as
        `my_other_pressure` does. The EOS and gap hooks of `:65-78` are inert
        (class docstring).
        """
        case_dir = str(get_field(state, "case_dir", "")).strip()
        if case_dir:
            self.read_inlist_overshoot_dbl_exp(case_dir)
            self.read_inlist_other_timestep_limit(case_dir)
            self.read_inlist_other_winds(case_dir)
            self.read_inlist_xtrans_mesh_factor(case_dir)
        return {
            "use_other_timestep_limit": True,
            "use_other_mesh_delta_coeff_factor": True,
            "use_other_kap": True,
            "use_other_screening": True,
            "use_other_rate_get": True,
            "use_other_pressure": True,
        }

    def other_kap_get(
        self, call: Any
    ) -> tuple[list[float], float, float, float, list[float]]:
        """`my_kap_get` (`:308-352`): `kap_get` with the hook's own arguments.

        Args:
            call: The `KapGetCall` for one cell (its inputs and `kap_get`).

        Returns:
            `(kap_fracs, kap, dlnkap_dlnrho, dlnkap_dlnt, dlnkap_dxa)`, with
            `kap` in $\\mathrm{cm^2\\,g^{-1}}$.
        """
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

    def other_screening(
        self, _sc: Any, _z1: float, _z2: float, _a1: float, _a2: float
    ) -> tuple[float, float, float]:
        """`my_screening` (`:355-373`): no screening, `screen = 1` (`:369-372`).

        Returns:
            `(screen, dscreendt, dscreendd)`.
        """
        return 1.0, 0.0, 0.0

    def other_rate_get(
        self, _ir: int, _name: str, _temp: float, raw_rate: float
    ) -> float:
        """`my_rate_get` (`:376-395`): `ierr = 0` and the rate unchanged.

        Its only change is under `.false. .and. ...` (`:388`). Installed
        through `use_other_rate_get` (`:74-75`), it runs after every rate
        the rate tables are built from
        (`rates/private/raw_rates.f90:754-756`).

        Returns:
            The unscreened rate, unchanged.
        """
        return raw_rate

    def other_overshooting_scheme(
        self, state: FieldReadable, i_bdy: int, j_param: int
    ) -> tuple[int, int, list[float], list[float]]:
        """Evaluate Battino+ (2016) double-exponential overshooting
        (`:35-207` of `overshoot_dbl_exp.inc`).
        """
        if not self._loaded_overshoot and get_field(state, "case_dir"):
            self.read_inlist_overshoot_dbl_exp(
                str(require_field(state, "case_dir"))
            )
        f = float(require_field(state, "overshoot_f")[j_param])
        f0 = float(require_field(state, "overshoot_f0")[j_param])
        f2 = self.overshoot_f2[j_param]
        d0 = float(require_field(state, "overshoot_d0")[j_param])
        delta0 = float(require_field(state, "overshoot_delta0")[j_param])
        d2 = self.overshoot_d2[j_param]
        if f <= 0.0 or f0 <= 0.0 or f2 <= 0.0:
            raise ValueError(
                "for double exponential overshooting, must set f, f0 and f2 > 0"
            )
        if d0 <= 0.0 and delta0 <= 0.0:
            raise ValueError(
                "for double exponential overshooting, must set D0 or Delta0 > 0"
            )
        if d2 <= 0.0:
            raise ValueError(
                "for double exponential overshooting, must set D2 > 0"
            )
        star_mass = float(require_field(state, "star_mass"))
        m_on = float(require_field(state, "overshoot_mass_full_on")[j_param])
        m_off = float(require_field(state, "overshoot_mass_full_off")[j_param])
        if star_mass < m_on:
            if star_mass > m_off:
                w = (star_mass - m_off) / (m_on - m_off)
                fac = 0.5 * (1.0 - _rust.cospi(w))
                f, f0, f2 = f * fac, f0 * fac, f2 * fac
            else:
                f, f0, f2 = 0.0, 0.0, 0.0

        hp_cb = float(require_field(state, "conv_bdy_hp")[i_bdy])
        eval_ob = get_field(state, "eval_over_bdy_params")
        if callable(eval_ob):
            k_ob_val, r_ob_val, d_ob_val, vc_ob_val = eval_ob(i_bdy, f0)
            k_ob = int(k_ob_val)
            r_ob = float(r_ob_val)
            d_ob = float(d_ob_val)
            vc_ob = float(vc_ob_val)
        else:
            k_ob = int(require_field(state, "over_bdy_k")[i_bdy])
            r_ob = float(require_field(state, "over_bdy_r")[i_bdy])
            d_ob = float(require_field(state, "over_bdy_d")[i_bdy])
            vc_ob = float(require_field(state, "over_bdy_vc")[i_bdy])

        d_start = d0 + delta0 * d_ob
        if f2 > 0.0 and d2 > 0.0 and d2 < d_start:
            dr2 = f * hp_cb * _rust.safe_log(d_start / d2) / 2.0
        else:
            dr2 = math.inf

        nz = int(require_field(state, "nz"))
        outward = bool(require_field(state, "top_conv_bdy")[i_bdy])
        k_a, k_b, dk = (k_ob, 0, -1) if outward else (k_ob + 1, nz - 1, 1)
        d_arr = [0.0] * nz
        vc_arr = [0.0] * nz
        d_min = float(require_field(state, "overshoot_d_min"))
        r_arr = require_field(state, "r")
        k = k_a
        while (k >= k_b) if dk < 0 else (k <= k_b):
            r_k = float(r_arr[k])
            dr = (r_k - r_ob) if outward else (r_ob - r_k)
            if f > 0.0 and f2 > 0.0:
                if dr >= dr2:
                    exponent = -2.0 * (
                        dr2 / (f * hp_cb) + (dr - dr2) / (f2 * hp_cb)
                    )
                else:
                    exponent = -2.0 * dr / (f * hp_cb)
                factor = _rust.crmath_exp(exponent)
            else:
                factor = 0.0
            d_arr[k] = d_start * factor
            vc_arr[k] = (
                (d0 / d_ob + delta0) * vc_ob * factor if d_ob != 0.0 else 0.0
            )
            if d_arr[k] < d_min:
                k_b = k
                break
            k += dk
        return k_a, k_b, d_arr, vc_arr

    def other_timestep_limit(
        self,
        state: FieldReadable,
        skip_hard_limit: bool,
        _dt: float,
    ) -> dict[str, Any]:
        """Evaluate `set_other_timestep_limit` (`:42-182`)."""
        if not self._loaded_timestep_limit and get_field(state, "case_dir"):
            self.read_inlist_other_timestep_limit(
                str(require_field(state, "case_dir"))
            )
        model_number = int(require_field(state, "model_number"))
        if model_number < 29 or model_number > 42:
            return {"action": "keep_going", "dt_limit_ratio": 0.0}

        dt_limit_ratio = 0.0
        if int(require_field(state, "num_retries")) == 0:
            return {"action": "retry", "dt_limit_ratio": dt_limit_ratio}
        if bool(get_field(state, "rotation_flag", False)):
            action, dt_limit_ratio = _check_integer_timestep_limit(
                self.rotation_steps_limit,
                self.rotation_steps_hard_limit,
                int(require_field(state, "num_rotation_solver_steps")),
                skip_hard_limit,
                dt_limit_ratio,
            )
            if action != "keep_going":
                return {"action": action, "dt_limit_ratio": dt_limit_ratio}

        mdot = float(require_field(state, "mstar_dot"))
        mdot_old = float(require_field(state, "mstar_dot_old"))
        denom = (
            self.delta_mdot_atol * constants.MSUN / constants.SECYER
            + self.delta_mdot_rtol * max(abs(mdot), abs(mdot_old))
        )
        delta_mdot = abs(mdot - mdot_old) / denom
        if delta_mdot != 0.0:
            if (
                self.delta_mdot_hard_limit > 0.0
                and not skip_hard_limit
                and delta_mdot > self.delta_mdot_hard_limit
            ):
                return {"action": "retry", "dt_limit_ratio": dt_limit_ratio}
            if self.delta_mdot_limit > 0.0:
                ratio = delta_mdot / self.delta_mdot_limit
                dt_limit_ratio = 0.0 if ratio <= 1.0 else ratio

        nz = int(require_field(state, "nz"))
        lnt = require_field(state, "lnt")
        lnt_start = require_field(state, "lnt_start")
        lim_lnt = constants.LN10 * self.delta_lg_t_limit_min_lg_t
        max_dlnt = 0.0
        found_cell = False
        for k in range(nz):
            lnt_k = float(lnt[k])
            if lnt_k < lim_lnt:
                continue
            diff = abs(lnt_k - float(lnt_start[k]))
            if diff > max_dlnt:
                max_dlnt = diff
                found_cell = True
        if found_cell:
            action, dt_limit_ratio = _check_change_timestep_limit(
                max_dlnt / constants.LN10,
                self.delta_lg_t_limit,
                self.delta_lg_t_hard_limit,
                float(get_field(state, "time_delta_coeff", 1.0)),
                skip_hard_limit,
                dt_limit_ratio,
            )
            if action != "keep_going":
                return {"action": action, "dt_limit_ratio": dt_limit_ratio}

        return {"action": "keep_going", "dt_limit_ratio": dt_limit_ratio}

    def other_mesh_delta_coeff_factor(
        self,
        state: FieldReadable,
        _factor: Sequence[float] | None = None,
    ) -> list[float] | None:
        """Evaluate `other_mesh_delta_coeff_factor` (`:37-106` of
        `xtrans_mesh_factor`).
        """
        if not self._loaded_xtrans and get_field(state, "case_dir"):
            self.read_inlist_xtrans_mesh_factor(
                str(require_field(state, "case_dir"))
            )
        model_number = int(require_field(state, "model_number"))
        if model_number < 20 or model_number > 40:
            return None
        nz = int(require_field(state, "nz"))
        out = [0.75] * nz
        if (
            self.xtra_coef_above_xtrans >= 1.0
            and self.xtra_coef_below_xtrans >= 1.0
        ):
            return out
        xa = require_field(state, "xa")
        peos = require_field(state, "peos")
        rho = require_field(state, "rho")
        grav = require_field(state, "grav")
        r_arr = require_field(state, "r")
        _apply_xtrans_pass(
            out,
            xa,
            peos,
            rho,
            grav,
            r_arr,
            nz=nz,
            step=1,
            xtra_coef=self.xtra_coef_below_xtrans,
            xtra_dist=self.xtra_dist_below_xtrans,
        )
        _apply_xtrans_pass(
            out,
            xa,
            peos,
            rho,
            grav,
            r_arr,
            nz=nz,
            step=-1,
            xtra_coef=self.xtra_coef_above_xtrans,
            xtra_dist=self.xtra_dist_above_xtrans,
        )
        return out

    def other_mesh_functions(
        self, _state: FieldReadable
    ) -> list[tuple[str, bool, list[float]]]:
        """Match `null_how_many_other_mesh_fcns = 0` (`inlist:61`)."""
        return []

    def other_wind(
        self,
        state: FieldReadable,
        l_surf: float,
        m_surf: float,
        r_surf: float,
        t_surf: float,
    ) -> float:
        """Evaluate `other_wind` in $M_\\odot\\,\\mathrm{yr^{-1}}$
        (`star/test_suite/other_physics_hooks/src/other_winds/other_winds.inc:36-67`).
        """
        if not self._loaded_inlist:
            self.read_inlist_other_winds(str(require_field(state, "case_dir")))
        _ = int(require_field(state, "model_number"))
        x_surf = float(require_field(state, "surface_h1"))
        y_surf = float(require_field(state, "surface_he4"))
        zbase = float(require_field(state, "zbase"))
        # Matches star/private/winds.f90:336-341 for Z passed to s% other_wind.
        z_surf = zbase if zbase >= 0.0 else 1.0 - (x_surf + y_surf)
        if self.wind_scheme == "Stern51":
            return eval_stern51_wind(
                state, l_surf, m_surf, r_surf, t_surf, x_surf, z_surf
            )
        if self.wind_scheme == "Grafener":
            self.grafener_scaling_factor = 1.0
            return eval_grafener_wind(
                l_surf,
                m_surf,
                t_surf,
                x_surf,
                z_surf,
                self.grafener_scaling_factor,
            )
        if self.wind_scheme == "Kudritzki":
            self.kudritzki_scaling_factor = 1.0
            xmdfic, _ = eval_kuma_wind(
                _rust.log10(l_surf / constants.LSUN),
                _rust.log10(t_surf),
                m_surf / constants.MSUN,
                x_surf,
            )
            return xmdfic * self.kudritzki_scaling_factor
        raise ValueError(
            f"other_wind: invalid wind_scheme: <{self.wind_scheme}>"
        )


def _distribute_dipole_torque(
    nz: int, j_dot: float, dt: float, j_rot: Any, dm_bar: Any
) -> list[float]:
    """Distribute `j_dot` across shells with `-j_rot/dt` cap (`:133-150`)."""
    extra_jdot = [0.0] * nz
    residual_jdot = 0.0
    j_capped = 0
    for k in range(nz):
        dm_k = float(dm_bar[k])
        cap_k = _helpers.fdiv(float(j_rot[k]), dt)
        ej_k = _helpers.fdiv(j_dot, float(nz) * dm_k)
        if abs(ej_k) > abs(cap_k):
            residual_jdot -= (abs(ej_k) - abs(cap_k)) * dm_k
            ej_k = -cap_k
            j_capped += 1
        extra_jdot[k] = ej_k
    for k in range(nz):
        dm_k = float(dm_bar[k])
        cap_k = _helpers.fdiv(float(j_rot[k]), dt)
        if abs(extra_jdot[k]) < abs(cap_k):
            extra_jdot[k] += _helpers.fdiv(
                residual_jdot, float(nz - j_capped) * dm_k
            )
    return extra_jdot


class MagneticBrakingStarExtras(StarExtras):
    """Ud-Doula et al. (2008) dipole magnetic-braking torque and spindown limit
    from `star/test_suite/magnetic_braking/src/run_star_extras.f90:38-305`.
    """

    upstream_routines: ClassVar[dict[str, str]] = {
        "data_for_extra_profile_columns": "extra_profile_columns",
        "extras_after_evolve": "extras_after_evolve",
        "extras_controls": "extras_controls",
        "how_many_extra_profile_columns": "extra_profile_columns",
        "magnetic_braking": "other_torque",
        "other_timestep_limit": "other_timestep_limit",
    }

    # `magnetic_braking` opens with `star_surface_omega_crit` (`:89-90`),
    # which stores fresh surface rotation averages before the reads below.
    other_torque_calls_star_surface_omega_crit = True

    def __init__(self) -> None:
        self._t_spindown = 1.0e100
        self._j_tot = 0.0
        self._last_torque_over_jdot: float | None = None
        self.spindown_ok: bool | None = None

    def extras_controls(self, state: FieldReadable) -> None:
        """Accept `use_other_timestep_limit` (`:38-57`)."""
        _ = bool(require_field(state, "use_other_timestep_limit"))

    def other_torque(self, state: FieldReadable) -> list[float]:
        """Compute `extra_jdot` `(nz,)` in $\\mathrm{cm^2\\,s^{-2}}$
        (`:60-171`).
        """
        nz = int(require_field(state, "nz"))
        bfield = float(require_field(state, "x_ctrl")[0])
        v_rot = float(require_field(state, "v_rot_avg_surf"))
        j_rot = require_field(state, "j_rot")
        dm_bar = require_field(state, "dm_bar")
        j_tot = 0.0
        for k in range(nz):
            j_tot += float(j_rot[k]) * float(dm_bar[k])
        self._j_tot = j_tot

        extra_jdot = [0.0] * nz
        mstar_dot = float(require_field(state, "mstar_dot"))
        if mstar_dot != 0.0 and j_tot > 1.0e50 and v_rot > 0.8e5:
            _ = bool(require_field(state, "x_logical_ctrl")[0])
            r_phot_cm = (
                float(require_field(state, "photosphere_r")) * constants.RSUN
            )
            vinf = 1.92 * math.sqrt(
                2.0
                * constants.STANDARD_CGRAV
                * float(require_field(state, "mstar"))
                / r_phot_cm
            )
            eta = ((r_phot_cm * bfield) * (r_phot_cm * bfield)) / (
                abs(mstar_dot) * vinf
            )
            j_dot = (
                (2.0 / 3.0)
                * mstar_dot
                * float(require_field(state, "omega_avg_surf"))
                * (r_phot_cm * r_phot_cm)
                * eta
            )
            dt = float(require_field(state, "dt"))
            self._t_spindown = abs(_helpers.fdiv(j_tot, j_dot))
            distributed = _distribute_dipole_torque(
                nz, j_dot, dt, j_rot, dm_bar
            )
            if j_dot != 0.0:
                torque_sum = sum(
                    distributed[k] * float(dm_bar[k]) for k in range(nz)
                )
                self._last_torque_over_jdot = torque_sum / j_dot
            return distributed
        return extra_jdot

    def other_timestep_limit(
        self,
        state: FieldReadable,
        _skip_hard_limit: bool = False,
        _dt: float = 0.0,
    ) -> dict[str, Any]:
        """Evaluate spindown `dt_limit_ratio` (`:270-292`)."""
        dt_limit_ratio = 0.0
        if (
            self._j_tot > 1.0e50
            and float(require_field(state, "v_rot_avg_surf")) > 0.8e5
            and self._t_spindown > 0.0
        ):
            dt_limit_ratio = (
                float(require_field(state, "x_ctrl")[1])
                * float(require_field(state, "dt"))
                / self._t_spindown
            )
        return {"action": "keep_going", "dt_limit_ratio": dt_limit_ratio}

    def extra_profile_columns(
        self, state: FieldReadable
    ) -> list[tuple[str, list[float]]]:
        """Return `zbar_div_abar` profile column (`:239-267`)."""
        return _helpers.zbar_div_abar_profile_column(state)

    def extras_after_evolve(self, state: FieldReadable) -> None:
        """Record final surface rotation velocity check (`:186-201`)."""
        v_rot_surf = float(require_field(state, "v_rot_avg_surf"))
        self.spindown_ok = v_rot_surf < 1.0e5
        ratio_str = (
            "none"
            if self._last_torque_over_jdot is None
            else f"{self._last_torque_over_jdot:.16e}"
        )
        print(
            f"magnetic_braking_summary: "
            f"surf_avg_v_rot_km_s={v_rot_surf * 1.0e-5:.16e} "
            f"last_torque_over_jdot={ratio_str} "
            f"spindown_ok={self.spindown_ok}",
            flush=True,
        )
