#!/usr/bin/env python3
"""Evaluate MESA `extras_after_evolve` / `extras_check_model` checks.

Implements the case-specific pass/fail checks from MESA `26.4.1`
`star/test_suite/*/src/run_star_extras.f90` for accepted `spyres-next`
cases so lab scorecards can report a `"Case's own check"` column alongside
global convergence and conservation metrics.

Missing files, missing columns, or non-finite values are masked explicitly
and reported as `"n/a (...)"` without substituting synthetic numbers.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import re
import sys
from typing import Any

# Exact gravitational solar mass used in MESA const_def.f90:126 and
# crates/spyres-const/src/lib.rs:230 (mu_sun / standard_cgrav, g).
MSUN_G: float = 1.327_124_4e26 / 6.674_30e-8
LN10: float = math.log(10.0)

# MESA 26.4.1 const_def.f90:158-167 / spyres-const MixingType codes.
NO_MIXING = 0
CONVECTIVE_MIXING = 1
OVERSHOOT_MIXING = 2
SEMICONVECTIVE_MIXING = 3
THERMOHALINE_MIXING = 4
MINIMUM_MIXING = 7
LEFTOVER_CONVECTIVE_MIXING = 9

MIXING_TYPE_NAMES: dict[int, str] = {
    -1: "cryst",
    NO_MIXING: "none",
    CONVECTIVE_MIXING: "conv",
    OVERSHOOT_MIXING: "ov",
    SEMICONVECTIVE_MIXING: "sc",
    THERMOHALINE_MIXING: "th",
    5: "rot",
    6: "rti",
    MINIMUM_MIXING: "min",
    8: "anon",
    LEFTOVER_CONVECTIVE_MIXING: "lconv",
    10: "ps",
}

# Cases whose extras implement a pass/fail check in extras_after_evolve.
CHECKED_CASES: frozenset[str] = frozenset(
    {
        "12M_pre_ms_to_core_collapse",
        "20M_pre_ms_to_core_collapse",
        "diffusion_smoothness",
        "hb_2M",
        "hot_cool_wind",
        "semiconvection",
    }
)

# Cases whose extras are custom stopping rules rather than pass/fail bounds.
STOP_RULE_CASES: frozenset[str] = frozenset(
    {
        "5M_cepheid_blue_loop",
        "cburn_inward",
    }
)

_PROFILE_TSV_RE = re.compile(r"^profile_(\d+)\.tsv$")
_PROFILE_DATA_RE = re.compile(r"^profile(\d+)\.data$")
_H_EXHAUSTION_LIMIT = 1.0e-3
_DIFFUSION_SMOOTHNESS_N = 150
_DIFFUSION_SMOOTHNESS_LIMIT = 0.05


@dataclasses.dataclass(frozen=True)
class CaseCheckResult:
    """Outcome of one case's own MESA extras check.

    Attributes:
        case: MESA test-suite case name.
        status: One of ``"PASS"``, ``"FAIL"``, ``"n/a"``, or ``"none"``.
        summary: Short human-readable text for scorecard tables.
        details: Structured numeric diagnostics backing ``summary``.
    """

    case: str
    status: str
    summary: str
    details: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ProfileData:
    """One stellar profile normalized to surface-first ordering (index 0).

    Attributes:
        m_msun: Outer cell mass coordinate in solar masses, shape ``(nz,)``.
        dq: Cell mass fraction (dimensionless, sums to ~1), shape ``(nz,)``.
        log_t: Base-10 temperature ``log10(T / K)``, shape ``(nz,)``.
        log_rho: Base-10 density ``log10(rho / (g cm^-3))``, shape ``(nz,)``.
        mixing_type: Optional integer mixing code per cell (``None`` where
            missing or non-finite), length ``nz``.
        brunt_n2_comp: Optional ``brunt_N2_composition_term`` in ``s^-2``,
            shape ``(nz,)``.
        source_path: File path from which the profile was loaded.
    """

    m_msun: list[float]
    dq: list[float]
    log_t: list[float]
    log_rho: list[float]
    mixing_type: list[int | None] | None
    brunt_n2_comp: list[float] | None
    source_path: pathlib.Path


def _parse_float(raw: str) -> float:
    return float(raw.strip().replace("D", "E").replace("d", "e"))


def _parse_optional_int(raw: str) -> int | None:
    try:
        val = _parse_float(raw)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return round(val)


def _normalize_surface_first(
    m_msun: list[float],
    dq: list[float],
    log_t: list[float],
    log_rho: list[float],
    mixing_type: list[int | None] | None,
    brunt_n2_comp: list[float] | None,
    source_path: pathlib.Path,
) -> ProfileData:
    """Ensure index 0 is the surface (largest mass coordinate)."""
    finite_m = [v for v in m_msun if math.isfinite(v)]
    if len(finite_m) >= 2 and finite_m[0] < finite_m[-1]:
        m_msun = list(reversed(m_msun))
        dq = list(reversed(dq))
        log_t = list(reversed(log_t))
        log_rho = list(reversed(log_rho))
        if mixing_type is not None:
            mixing_type = list(reversed(mixing_type))
        if brunt_n2_comp is not None:
            brunt_n2_comp = list(reversed(brunt_n2_comp))
    return ProfileData(
        m_msun=m_msun,
        dq=dq,
        log_t=log_t,
        log_rho=log_rho,
        mixing_type=mixing_type,
        brunt_n2_comp=brunt_n2_comp,
        source_path=source_path,
    )


def _read_mesa_profile_model(path: pathlib.Path) -> int | None:
    """Read ``model_number`` from a MESA ``profile*.data`` header."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if len(lines) < 3:
        return None
    cols = lines[1].split()
    vals = lines[2].split()
    if "model_number" not in cols:
        return None
    idx = cols.index("model_number")
    if idx >= len(vals):
        return None
    return _parse_optional_int(vals[idx])


def find_end_profile_with_model(
    run_dir: pathlib.Path,
) -> tuple[pathlib.Path, int] | None:
    """Return ``(path, model_number)`` for the latest saved profile, if any.

    Prefers ``profiles/profile_<N>.tsv`` emitted by ``star_run`` (where ``N``
    is ``model_number``) and falls back to MESA-format ``LOGS/profile<N>.data``
    (reading ``model_number`` from the header when present, else ``N``).
    """
    best_num = -1
    best_path: pathlib.Path | None = None
    tsv_dir = run_dir / "profiles"
    if tsv_dir.is_dir():
        for entry in tsv_dir.iterdir():
            if not entry.is_file():
                continue
            match = _PROFILE_TSV_RE.match(entry.name)
            if match is not None:
                num = int(match.group(1))
                if num > best_num:
                    best_num = num
                    best_path = entry
    if best_path is not None:
        return best_path, best_num

    logs_dir = run_dir / "LOGS"
    if logs_dir.is_dir():
        for entry in logs_dir.iterdir():
            if not entry.is_file():
                continue
            match = _PROFILE_DATA_RE.match(entry.name)
            if match is not None:
                num = int(match.group(1))
                if num > best_num:
                    best_num = num
                    best_path = entry
    if best_path is not None:
        hdr_model = _read_mesa_profile_model(best_path)
        return best_path, (hdr_model if hdr_model is not None else best_num)
    return None


def find_end_profile(run_dir: pathlib.Path) -> pathlib.Path | None:
    """Return the highest-numbered saved profile in ``run_dir``, if any.

    Prefers ``profiles/profile_<N>.tsv`` emitted by ``star_run`` and falls
    back to MESA-format ``LOGS/profile<N>.data``.
    """
    found = find_end_profile_with_model(run_dir)
    return found[0] if found is not None else None


def read_profile_tsv(path: pathlib.Path) -> ProfileData:
    """Read a ``star_run`` ``profiles/profile_*.tsv`` file.

    Handles the variable-width ``x[0..n]`` species block and optional 8
    trailing face columns (``grad_rad grad_t d_mix a mixing_type D_mix
    grada_face gradL``) written by ``crates/spyres-next-lab/src/star_run.rs``.
    Also reads an explicit ``brunt_N2_composition_term`` column if present.
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path}: empty or header-only profile TSV")
    header = lines[0].split("\t")
    has_face = any(col.startswith("face:") for col in header)
    has_x_block = "x[0..n]" in header
    has_n2 = "brunt_N2_composition_term" in header
    n2_abs_idx: int | None = None
    n2_rel_idx: int | None = None
    if has_n2:
        if has_x_block:
            # Written immediately after variable-width x[0..n], before the 8
            # optional trailing face columns.
            n2_rel_idx = -9 if has_face else -1
        else:
            n2_abs_idx = header.index("brunt_N2_composition_term")

    m_face_g: list[float] = []
    dm_g: list[float] = []
    log_t: list[float] = []
    log_rho: list[float] = []
    mixing_type: list[int | None] | None = [] if has_face else None
    brunt_n2: list[float] | None = [] if has_n2 else None

    for lineno, line in enumerate(lines[1:], start=2):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split("\t")
        if len(parts) < 7:
            raise ValueError(
                f"{path}:{lineno}: expected >= 7 columns, got {len(parts)}"
            )
        m_face_g.append(_parse_float(parts[1]))
        dm_g.append(_parse_float(parts[2]))
        ln_t = _parse_float(parts[5])
        ln_rho = _parse_float(parts[6])
        log_t.append(ln_t / LN10 if math.isfinite(ln_t) else math.nan)
        log_rho.append(ln_rho / LN10 if math.isfinite(ln_rho) else math.nan)
        if mixing_type is not None:
            if len(parts) < 15:
                mixing_type.append(None)
            else:
                # 8 trailing face columns; mixing_type is 5th of 8 (index -4).
                mixing_type.append(_parse_optional_int(parts[-4]))
        if brunt_n2 is not None:
            if n2_rel_idx is not None:
                min_cols = 18 if has_face else 10
                brunt_n2.append(
                    _parse_float(parts[n2_rel_idx])
                    if len(parts) >= min_cols
                    else math.nan
                )
            elif n2_abs_idx is not None and n2_abs_idx < len(parts):
                brunt_n2.append(_parse_float(parts[n2_abs_idx]))
            else:
                brunt_n2.append(math.nan)

    total_dm = sum(v for v in dm_g if math.isfinite(v) and v > 0.0)
    dq = [
        (v / total_dm) if (total_dm > 0.0 and math.isfinite(v)) else math.nan
        for v in dm_g
    ]
    m_msun = [(v / MSUN_G) if math.isfinite(v) else math.nan for v in m_face_g]
    return _normalize_surface_first(
        m_msun=m_msun,
        dq=dq,
        log_t=log_t,
        log_rho=log_rho,
        mixing_type=mixing_type,
        brunt_n2_comp=brunt_n2,
        source_path=path,
    )


def read_mesa_profile(path: pathlib.Path) -> ProfileData:
    """Read a MESA-format ``LOGS/profile*.data`` file (6-line header)."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 7:
        raise ValueError(f"{path}: expected MESA profile header + data rows")
    cols = lines[5].split()
    col_idx = {name: idx for idx, name in enumerate(cols)}

    def _find(*names: str) -> int | None:
        for name in names:
            if name in col_idx:
                return col_idx[name]
        return None

    mass_i = _find("mass")
    m_g_i = _find("m")
    dq_i = _find("dq")
    dm_i = _find("dm")
    logt_i = _find("logT")
    lnt_i = _find("lnT")
    logr_i = _find("logRho")
    lnd_i = _find("lnd")
    mix_i = _find("mixing_type")
    n2_i = _find("brunt_N2_composition_term")

    if mass_i is None and m_g_i is None:
        raise ValueError(f"{path}: missing mass/m column")
    if logt_i is None and lnt_i is None:
        raise ValueError(f"{path}: missing logT/lnT column")
    if logr_i is None and lnd_i is None:
        raise ValueError(f"{path}: missing logRho/lnd column")

    m_msun: list[float] = []
    raw_dq: list[float] = []
    raw_dm: list[float] = []
    log_t: list[float] = []
    log_rho: list[float] = []
    mixing_type: list[int | None] | None = [] if mix_i is not None else None
    brunt_n2: list[float] | None = [] if n2_i is not None else None

    for line in lines[6:]:
        parts = line.split()
        if len(parts) < len(cols):
            continue
        if mass_i is not None:
            m_msun.append(_parse_float(parts[mass_i]))
        elif m_g_i is not None:
            m_val = _parse_float(parts[m_g_i])
            m_msun.append(m_val / MSUN_G if math.isfinite(m_val) else math.nan)
        if dq_i is not None:
            raw_dq.append(_parse_float(parts[dq_i]))
        if dm_i is not None:
            raw_dm.append(_parse_float(parts[dm_i]))
        if logt_i is not None:
            log_t.append(_parse_float(parts[logt_i]))
        elif lnt_i is not None:
            lt_val = _parse_float(parts[lnt_i])
            log_t.append(lt_val / LN10 if math.isfinite(lt_val) else math.nan)
        if logr_i is not None:
            log_rho.append(_parse_float(parts[logr_i]))
        elif lnd_i is not None:
            ld_val = _parse_float(parts[lnd_i])
            log_rho.append(ld_val / LN10 if math.isfinite(ld_val) else math.nan)
        if mixing_type is not None and mix_i is not None:
            mixing_type.append(_parse_optional_int(parts[mix_i]))
        if brunt_n2 is not None and n2_i is not None:
            brunt_n2.append(_parse_float(parts[n2_i]))

    if raw_dq:
        dq = raw_dq
    elif raw_dm:
        total_dm = sum(v for v in raw_dm if math.isfinite(v) and v > 0.0)
        dq = [
            (v / total_dm)
            if (total_dm > 0.0 and math.isfinite(v))
            else math.nan
            for v in raw_dm
        ]
    else:
        dq = [math.nan] * len(m_msun)

    return _normalize_surface_first(
        m_msun=m_msun,
        dq=dq,
        log_t=log_t,
        log_rho=log_rho,
        mixing_type=mixing_type,
        brunt_n2_comp=brunt_n2,
        source_path=path,
    )


def read_profile(path: pathlib.Path) -> ProfileData:
    """Load either a ``star_run`` TSV profile or a MESA ``profile*.data``."""
    if path.suffix == ".tsv":
        return read_profile_tsv(path)
    return read_mesa_profile(path)


def read_history_columns(path: pathlib.Path) -> dict[str, list[float]]:
    """Read a MESA-format ``LOGS/history.data`` into column lists."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 7:
        return {}
    cols = lines[5].split()
    out: dict[str, list[float]] = {c: [] for c in cols}
    for line in lines[6:]:
        parts = line.split()
        if len(parts) < len(cols):
            continue
        vals: list[float] = []
        ok = True
        for tok in parts[: len(cols)]:
            try:
                vals.append(_parse_float(tok))
            except ValueError:
                ok = False
                break
        if ok:
            for col, val in zip(cols, vals, strict=True):
                out[col].append(val)
    return out


def _read_inlist_float(
    test_suite_dir: pathlib.Path | None,
    case: str,
    inlist_name: str,
    key: str,
    default: float,
) -> float:
    if test_suite_dir is None:
        return default
    path = test_suite_dir / case / inlist_name
    if not path.is_file():
        return default
    pat = re.compile(
        rf"(?i)^\s*{re.escape(key)}\s*=\s*([+-]?\d+(?:\.\d*)?(?:[dDeE][+-]?\d+)?)"
    )
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        code = line.split("!", 1)[0]
        match = pat.match(code)
        if match is not None:
            try:
                return _parse_float(match.group(1))
            except ValueError:
                return default
    return default


def check_hb_2M(
    hist: dict[str, list[float]],
    *,
    min_mass: float = 0.14,
    max_mass: float = 0.25,
) -> CaseCheckResult:
    """Check ``hb_2M`` convective core mass at first step with ``Yc < 0.50``.

    Matches ``star/test_suite/hb_2M/src/run_star_extras.f90:231-235``
    (exact row value at first ``center_he4 < 0.5``, no interpolation) and
    also reports the largest ``mass_conv_core`` within 5 rows either way.
    """
    yhe = hist.get("center_he4", [])
    mcore = hist.get("mass_conv_core", [])
    if not yhe:
        return CaseCheckResult("hb_2M", "n/a", "n/a (no center_he4)")
    if not mcore or len(mcore) != len(yhe):
        return CaseCheckResult("hb_2M", "n/a", "n/a (no mass_conv_core)")

    start = 0
    xh = hist.get("center_h1", [])
    if xh and len(xh) == len(yhe):
        ex = next(
            (
                i
                for i, v in enumerate(xh)
                if math.isfinite(v) and v <= _H_EXHAUSTION_LIMIT
            ),
            None,
        )
        if ex is None:
            return CaseCheckResult("hb_2M", "n/a", "n/a (H not exhausted)")
        start = ex

    idx = next(
        (
            i
            for i in range(start, len(yhe))
            if math.isfinite(yhe[i]) and yhe[i] < 0.50
        ),
        None,
    )
    if idx is None:
        return CaseCheckResult("hb_2M", "n/a", "n/a (Yc<0.50 not reached)")

    val = mcore[idx]
    if not math.isfinite(val):
        return CaseCheckResult("hb_2M", "n/a", "n/a (non-finite m_core)")

    lo = max(start, idx - 5)
    hi = min(len(mcore), idx + 6)
    window = [v for v in mcore[lo:hi] if math.isfinite(v)]
    max_pm5 = max(window) if window else val

    passed = min_mass <= val <= max_mass
    status = "PASS" if passed else "FAIL"
    comp = "in" if passed else "outside"
    summary = (
        f"{status} ({val:.3f} {comp} [{min_mass:g},{max_mass:g}]; "
        f"max±5={max_pm5:.3f})"
    )
    return CaseCheckResult(
        "hb_2M",
        status,
        summary,
        {
            "mass_conv_core_y050": val,
            "max_pm5": max_pm5,
            "row_index": idx,
            "min_mass": min_mass,
            "max_mass": max_mass,
        },
    )


def check_hot_cool_wind(
    hist: dict[str, list[float]],
    *,
    log_l_upper_limit: float = 4.1,
    min_mass: float = 6.73,
    max_mass: float = 6.77,
) -> CaseCheckResult:
    """Check ``hot_cool_wind`` final ``log_L`` and ``star_mass``.

    Matches ``star/test_suite/hot_cool_wind/src/run_star_extras.f90:79-86``:
    ``log_surface_luminosity >= log_L_upper_limit`` and ``6.73 < mass < 6.77``.
    """
    log_l_col = hist.get("log_surface_luminosity") or hist.get("log_L") or []
    mass_col = hist.get("star_mass", [])
    if not log_l_col or not mass_col:
        return CaseCheckResult(
            "hot_cool_wind", "n/a", "n/a (missing log_L/star_mass)"
        )
    log_l = log_l_col[-1]
    mass = mass_col[-1]
    if not (math.isfinite(log_l) and math.isfinite(mass)):
        return CaseCheckResult(
            "hot_cool_wind", "n/a", "n/a (non-finite log_L/star_mass)"
        )
    ok_l = log_l >= log_l_upper_limit
    ok_m = min_mass < mass < max_mass
    passed = ok_l and ok_m
    status = "PASS" if passed else "FAIL"
    summary = (
        f"{status} (logL={log_l:.3f} vs >={log_l_upper_limit:g}, "
        f"M={mass:.4f} vs ({min_mass:g}, {max_mass:g}))"
    )
    return CaseCheckResult(
        "hot_cool_wind",
        status,
        summary,
        {
            "log_L": log_l,
            "log_L_upper_limit": log_l_upper_limit,
            "star_mass": mass,
            "min_mass": min_mass,
            "max_mass": max_mass,
        },
    )


def check_core_collapse(
    case: str,
    hist: dict[str, list[float]],
    *,
    fe_core_mass_min: float = 1.0,
    fe_core_infall_limit: float = 1.0e7,
) -> CaseCheckResult:
    """Check ``12M``/``20M_pre_ms_to_core_collapse`` final Fe core metrics.

    Matches ``src/run_star_extras.f90:125-138`` and ``history.f90:2130-2131``:
    ``history.data`` writes ``fe_core_infall`` in km s^-1
    (``s% fe_core_infall * 1e-5``), while ``fe_core_infall_limit`` in
    ``inlist_to_cc`` is in cm s^-1 (default ``1.0e7`` cm s^-1 = ``100``
    km s^-1).
    """
    m_col = hist.get("fe_core_mass", [])
    v_col = hist.get("fe_core_infall", [])
    if not m_col or not v_col:
        return CaseCheckResult(
            case, "n/a", "n/a (missing fe_core_mass/fe_core_infall)"
        )
    fe_mass = m_col[-1]
    fe_infall = v_col[-1]
    if not (math.isfinite(fe_mass) and math.isfinite(fe_infall)):
        return CaseCheckResult(
            case, "n/a", "n/a (non-finite fe_core_mass/fe_core_infall)"
        )
    limit_km_s = fe_core_infall_limit * 1.0e-5
    passed = fe_mass >= fe_core_mass_min and fe_infall > limit_km_s
    status = "PASS" if passed else "FAIL"
    summary = (
        f"{status} (M_Fe={fe_mass:.3f} vs >={fe_core_mass_min:g}, "
        f"v_infall={fe_infall:.2f} km/s vs >{limit_km_s:g} km/s)"
    )
    return CaseCheckResult(
        case,
        status,
        summary,
        {
            "fe_core_mass": fe_mass,
            "fe_core_mass_min": fe_core_mass_min,
            "fe_core_infall": fe_infall,
            "fe_core_infall_limit": fe_core_infall_limit,
            "fe_core_infall_limit_km_s": limit_km_s,
        },
    )


def _dq_weighted_mean(values: list[float], dq: list[float]) -> float | None:
    """Compute ``sum(v * dq) / sum(dq)`` over jointly finite entries."""
    num = 0.0
    den = 0.0
    for val, w in zip(values, dq, strict=True):
        if math.isfinite(val) and math.isfinite(w) and w > 0.0:
            num += val * w
            den += w
    if den <= 0.0:
        return None
    return num / den


def check_semiconvection(profile: ProfileData | None) -> CaseCheckResult:
    """Check ``semiconvection`` mixing types and shell mean ``logT``/``logRho``.

    Matches ``star/test_suite/semiconvection/src/run_star_extras.f90:86-107``
    using normalized surface-first indexing (``k = nz-1`` down to ``0``):
    - ``k1``: first cell outward with ``m > 0.125 Msun`` -> ``convective (1)``
    - ``k2``: first cell outward with ``m > 0.135 Msun`` -> ``semiconv (3)``
    - ``k3``: first cell outward with ``m > 0.145 Msun`` -> ``no_mixing (0)``
    - ``dq``-weighted means over ``k3..=k2``: ``logT in [7.15, 7.31]``,
      ``logRho in [1.75, 1.80]``.
    """
    if profile is None:
        return CaseCheckResult("semiconvection", "n/a", "n/a (no profile)")
    if profile.mixing_type is None or all(
        mt is None for mt in profile.mixing_type
    ):
        return CaseCheckResult(
            "semiconvection", "n/a", "n/a (no mixing_type in profile)"
        )

    nz = len(profile.m_msun)
    k1: int | None = None
    k2: int | None = None
    k3: int | None = None
    for k in range(nz - 1, -1, -1):
        m = profile.m_msun[k]
        if not math.isfinite(m):
            continue
        if m > 0.125 and k1 is None:
            k1 = k
        if m > 0.135 and k2 is None:
            k2 = k
        if m > 0.145 and k3 is None:
            k3 = k

    if k1 is None or k2 is None or k3 is None:
        return CaseCheckResult(
            "semiconvection",
            "FAIL",
            f"FAIL (shell missing: k1={k1}, k2={k2}, k3={k3})",
            {"k1": k1, "k2": k2, "k3": k3},
        )

    mt1 = profile.mixing_type[k1]
    mt2 = profile.mixing_type[k2]
    mt3 = profile.mixing_type[k3]
    if mt1 is None or mt2 is None or mt3 is None:
        return CaseCheckResult(
            "semiconvection",
            "n/a",
            f"n/a (NaN mixing_type at k1={k1}, k2={k2}, k3={k3})",
            {"k1": k1, "k2": k2, "k3": k3},
        )

    lo, hi = (k3, k2) if k3 <= k2 else (k2, k3)
    avg_log_t = _dq_weighted_mean(
        profile.log_t[lo : hi + 1], profile.dq[lo : hi + 1]
    )
    avg_log_rho = _dq_weighted_mean(
        profile.log_rho[lo : hi + 1], profile.dq[lo : hi + 1]
    )
    if avg_log_t is None or avg_log_rho is None:
        return CaseCheckResult(
            "semiconvection",
            "n/a",
            "n/a (non-finite logT/logRho/dq in shell)",
            {"k1": k1, "k2": k2, "k3": k3},
        )

    ok_mt = (
        mt1 == CONVECTIVE_MIXING
        and mt2 == SEMICONVECTIVE_MIXING
        and mt3 == NO_MIXING
    )
    ok_t = 7.15 <= avg_log_t <= 7.31
    ok_rho = 1.75 <= avg_log_rho <= 1.80
    passed = ok_mt and ok_t and ok_rho
    status = "PASS" if passed else "FAIL"
    n1 = MIXING_TYPE_NAMES.get(mt1, str(mt1))
    n2 = MIXING_TYPE_NAMES.get(mt2, str(mt2))
    n3 = MIXING_TYPE_NAMES.get(mt3, str(mt3))
    summary = (
        f"{status} (mix={n1}/{n2}/{n3}, "
        f"logT={avg_log_t:.3f}, logRho={avg_log_rho:.3f})"
    )
    return CaseCheckResult(
        "semiconvection",
        status,
        summary,
        {
            "k1": k1,
            "k2": k2,
            "k3": k3,
            "mixing_type_k1": mt1,
            "mixing_type_k2": mt2,
            "mixing_type_k3": mt3,
            "avg_log_t": avg_log_t,
            "avg_log_rho": avg_log_rho,
            "ok_mixing_types": ok_mt,
            "ok_log_t": ok_t,
            "ok_log_rho": ok_rho,
        },
    )


def check_diffusion_smoothness(
    profile: ProfileData | None,
    *,
    n_cells: int = _DIFFUSION_SMOOTHNESS_N,
    limit: float = _DIFFUSION_SMOOTHNESS_LIMIT,
) -> CaseCheckResult:
    """Check ``diffusion_smoothness`` (MESA buggy and proper 2nd diff).

    MESA ``26.4.1`` ``run_star_extras.f90:84-91`` (#2352) intends a centered
    2nd difference over the innermost ``n = 150`` cells, but updates
    ``N200 = N2m1; N2p1 = N200; N2m1 = N2(k)`` before computing
    ``abs(0.5*(N2m1 + N2p1) - N200)/N200``, yielding a half first difference
    that skips ``nz-1`` (149 terms divided by 150).

    Both metrics are computed and reported side by side. Overall ``PASS``
    requires **both** the proper centered 2nd difference
    ``mean(|0.5*(N2[k-1]+N2[k+1]) - N2[k]| / |N2[k]|) < limit`` and MESA's
    formula ``< limit``.
    """
    if profile is None:
        return CaseCheckResult(
            "diffusion_smoothness", "n/a", "n/a (no profile)"
        )
    n2 = profile.brunt_n2_comp
    if n2 is None:
        return CaseCheckResult(
            "diffusion_smoothness", "n/a", "n/a (no brunt_N2_composition_term)"
        )
    nz = len(n2)
    if nz < n_cells + 1:
        return CaseCheckResult(
            "diffusion_smoothness",
            "n/a",
            f"n/a (nz={nz} < {n_cells + 1})",
        )

    # (a) MESA 26.4.1 buggy formula (0-based equivalent of Fortran lines 84-91).
    n2_m1 = n2[nz - 1]
    sum_buggy = 0.0
    buggy_terms = 0
    buggy_skipped = 0
    for k in range(nz - 3, nz - 2 - n_cells, -1):
        n2_00 = n2_m1
        n2_p1 = n2_00
        n2_m1 = n2[k]
        if math.isfinite(n2_m1) and math.isfinite(n2_00) and n2_00 != 0.0:
            sum_buggy += abs(0.5 * (n2_m1 + n2_p1) - n2_00) / n2_00
            buggy_terms += 1
        else:
            buggy_skipped += 1
    mesa_buggy = (sum_buggy / n_cells) if buggy_terms > 0 else math.nan

    # (b) Proper centered 2nd difference over innermost n_cells interior cells.
    sum_proper = 0.0
    proper_terms = 0
    proper_skipped = 0
    stop_idx = max(0, nz - 2 - n_cells)
    for k in range(nz - 2, stop_idx, -1):
        left = n2[k - 1]
        mid = n2[k]
        right = n2[k + 1]
        if (
            math.isfinite(left)
            and math.isfinite(mid)
            and math.isfinite(right)
            and mid != 0.0
        ):
            sum_proper += abs(0.5 * (left + right) - mid) / abs(mid)
            proper_terms += 1
        else:
            proper_skipped += 1

    if proper_terms == 0:
        return CaseCheckResult(
            "diffusion_smoothness",
            "n/a",
            "n/a (no finite non-zero brunt_N2_composition_term)",
            {
                "buggy_terms": buggy_terms,
                "buggy_skipped": buggy_skipped,
                "proper_terms": proper_terms,
                "proper_skipped": proper_skipped,
            },
        )

    proper = sum_proper / proper_terms
    proper_pass = proper < limit
    buggy_finite = math.isfinite(mesa_buggy)
    buggy_pass = buggy_finite and mesa_buggy < limit
    passed = proper_pass and buggy_pass
    status = "PASS" if passed else "FAIL"
    proper_v = "PASS" if proper_pass else "FAIL"
    buggy_v = "PASS" if buggy_pass else ("FAIL" if buggy_finite else "n/a")
    buggy_str = f"{mesa_buggy:.2e}" if buggy_finite else "n/a"
    summary = (
        f"{status} (proper={proper:.2e} {proper_v}, "
        f"mesa={buggy_str} {buggy_v} <{limit:g})"
    )
    return CaseCheckResult(
        "diffusion_smoothness",
        status,
        summary,
        {
            "proper_d2": proper,
            "proper_pass": proper_pass,
            "proper_terms": proper_terms,
            "proper_skipped": proper_skipped,
            "mesa_buggy": mesa_buggy if math.isfinite(mesa_buggy) else None,
            "mesa_buggy_pass": buggy_pass,
            "buggy_terms": buggy_terms,
            "buggy_skipped": buggy_skipped,
            "limit": limit,
        },
    )


@dataclasses.dataclass(frozen=True)
class HistoryFileResolution:
    """Result of resolving `history.data` from `case_result.json`."""

    path: pathlib.Path | None
    missing: tuple[str, ...] = ()
    ambiguous: bool = False


def _matches_log_directory(entry: str, log_directory: str) -> bool:
    """Return True if `log_directory` matches dir component(s) of `entry`."""
    target = log_directory.strip().replace("\\", "/").strip("/")
    if not target:
        return False
    target_parts = pathlib.PurePosixPath(target).parts
    dir_parts = pathlib.PurePosixPath(entry.replace("\\", "/")).parts[:-1]
    if not dir_parts or not target_parts or len(target_parts) > len(dir_parts):
        return False
    return dir_parts[-len(target_parts) :] == target_parts


def resolve_history_from_case_result(
    case_dir: pathlib.Path,
    *,
    case: str | None = None,
    log_directory: str | None = None,
) -> HistoryFileResolution:
    """Resolve `history.data` from `case_result.json` `"history_files"`.

    Single listed file: return it if present, otherwise warn loudly to `stderr`
    and report it in `missing`.

    Multiple listed files (multi-part runs such as `1M_pre_ms_to_wd` or
    `ccsn_IIp`): select the unique entry whose directory component(s) match
    `log_directory`. When `log_directory` is `None` or does not uniquely match
    one entry, warn loudly to `stderr` listing all entries and return
    `ambiguous=True` with `path=None` (never silently pick the first).
    """
    prefix = f"{case}: " if case else ""
    meta_path = case_dir / "case_result.json"
    if not meta_path.is_file():
        return HistoryFileResolution(path=None)
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"WARNING: {prefix}failed to parse {meta_path}: {exc}",
            file=sys.stderr,
        )
        return HistoryFileResolution(path=None)
    entries = meta.get("history_files") if isinstance(meta, dict) else None
    if not isinstance(entries, list):
        return HistoryFileResolution(path=None)
    cleaned = [
        raw.strip() for raw in entries if isinstance(raw, str) and raw.strip()
    ]
    if not cleaned:
        return HistoryFileResolution(path=None)

    if len(cleaned) == 1:
        rel = cleaned[0]
        cand = case_dir / rel
        if cand.is_file():
            return HistoryFileResolution(path=cand)
        print(
            f"WARNING: {prefix}case_result.json lists missing history "
            f"file(s) {[rel]} under {case_dir}",
            file=sys.stderr,
        )
        return HistoryFileResolution(path=None, missing=(rel,))

    target = log_directory.strip() if log_directory is not None else ""
    if not target:
        print(
            f"WARNING: {prefix}case_result.json lists {len(cleaned)} history "
            f"files {cleaned} under {case_dir} and no log_directory was "
            f"given; refusing to pick the first",
            file=sys.stderr,
        )
        return HistoryFileResolution(path=None, ambiguous=True)

    matches = [rel for rel in cleaned if _matches_log_directory(rel, target)]
    if len(matches) != 1:
        print(
            f"WARNING: {prefix}log_directory={target!r} matched {len(matches)} "
            f"of {len(cleaned)} listed history files {cleaned} under "
            f"{case_dir}; refusing to pick the first",
            file=sys.stderr,
        )
        return HistoryFileResolution(path=None, ambiguous=True)

    rel = matches[0]
    cand = case_dir / rel
    if cand.is_file():
        return HistoryFileResolution(path=cand)
    print(
        f"WARNING: {prefix}case_result.json lists missing history file(s) "
        f"{[rel]} for log_directory={target!r} under {case_dir}",
        file=sys.stderr,
    )
    return HistoryFileResolution(path=None, missing=(rel,))


def evaluate_case_dir(
    case: str,
    run_dir: pathlib.Path,
    *,
    test_suite_dir: pathlib.Path | None = None,
    finished: bool = True,
    log_directory: str | None = None,
) -> CaseCheckResult:
    """Evaluate the case's own MESA extras check for a saved run directory."""
    if case in STOP_RULE_CASES:
        return CaseCheckResult(case, "none", "— (stop_rule)")
    if case not in CHECKED_CASES:
        return CaseCheckResult(case, "none", "—")
    if not finished:
        return CaseCheckResult(case, "n/a", "n/a (not finished)")

    res = resolve_history_from_case_result(
        run_dir, case=case, log_directory=log_directory
    )
    if res.path is not None:
        hist_path: pathlib.Path | None = res.path
    elif res.ambiguous:
        hist_path = None
    else:
        cand = run_dir / "LOGS" / "history.data"
        if not cand.is_file():
            cand = run_dir / "history.data"
        hist_path = cand
    hist = (
        read_history_columns(hist_path)
        if hist_path is not None and hist_path.is_file()
        else {}
    )

    if case == "hb_2M":
        min_m = _read_inlist_float(
            test_suite_dir, case, "inlist_hb_2M", "x_ctrl(1)", 0.14
        )
        max_m = _read_inlist_float(
            test_suite_dir, case, "inlist_hb_2M", "x_ctrl(2)", 0.25
        )
        return check_hb_2M(hist, min_mass=min_m, max_mass=max_m)

    if case == "hot_cool_wind":
        lim = _read_inlist_float(
            test_suite_dir,
            case,
            "inlist_hot_cool_wind",
            "log_L_upper_limit",
            4.1,
        )
        return check_hot_cool_wind(hist, log_l_upper_limit=lim)

    if case in ("12M_pre_ms_to_core_collapse", "20M_pre_ms_to_core_collapse"):
        lim = _read_inlist_float(
            test_suite_dir,
            case,
            "inlist_to_cc",
            "fe_core_infall_limit",
            1.0e7,
        )
        return check_core_collapse(case, hist, fe_core_infall_limit=lim)

    found = find_end_profile_with_model(run_dir)
    if found is None:
        return CaseCheckResult(case, "n/a", "n/a (no profile)")
    profile_path, prof_model = found
    model_col = hist.get("model_number", [])
    if model_col and math.isfinite(model_col[-1]):
        end_model = round(model_col[-1])
        if abs(prof_model - end_model) > 1:
            return CaseCheckResult(
                case,
                "n/a",
                f"n/a (profile at model {prof_model}, end {end_model})",
                {"profile_model": prof_model, "end_model": end_model},
            )
    profile = read_profile(profile_path)
    if case == "semiconvection":
        return check_semiconvection(profile)
    return check_diffusion_smoothness(profile)
