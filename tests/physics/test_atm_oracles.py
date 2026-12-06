# SPDX-License-Identifier: GPL-3.0-or-later
"""Oracle parity tests for `spyres.atm` against MESA `26.4.1` `libatm.a`."""

from __future__ import annotations

import math
import pathlib
import struct

import numpy as np
import pytest

import spyres
from spyres import _rust, atm, chem, constants

_FORBIDDEN_TOKENS = (
    "/" + "home/",
    "/" + "tmp/",
    "/" + "mnt/",
    "." + "venvs",
    "file" + "://",
    "\u2014",
)
_RUST_ONLY_SECTIONS = frozenset(
    {
        "atm_lib",
        "teff_g",
        "gtv",
        "build_uniform",
        "build_varying",
    }
)
_RUST_ONLY_EDGE_STATUS = frozenset(
    {
        "build_uniform_dlogtau_nan",
        "build_varying_lnp_nan",
    }
)


def _hex_to_f64(tok: str) -> float:
    """Decode an IEEE-754 big-endian hex string (`0x...`) to `float`."""
    raw = int(tok.strip(), 16).to_bytes(8, "big")
    val: float = struct.unpack(">d", raw)[0]
    return val


def _ulp_diff(a: float, b: float) -> int:
    """Compute IEEE-754 ULP distance between two `float` values."""
    ua = int(struct.unpack(">Q", struct.pack(">d", a))[0])
    ub = int(struct.unpack(">Q", struct.pack(">d", b))[0])
    if math.isnan(a) or math.isnan(b):
        return 0 if ua == ub else (1 << 62)
    if a == 0.0 and b == 0.0:
        return 0
    if (ua >> 63) != (ub >> 63):
        return 1 << 62
    return abs(ua - ub)


def _check_zero_ulp(actual: float, expected: float, ctx: str) -> None:
    """Assert IEEE-754 bit-level `0 ULP` parity (or `NaN` vs `NaN`)."""
    ulp = _ulp_diff(actual, expected)
    assert ulp == 0, f"{ctx}: ulp={ulp} actual={actual!r} expected={expected!r}"


def _solar_species_and_xa(
    x: float = 0.70, z: float = 0.02
) -> tuple[list[int], np.ndarray]:
    """Return a 7-isotope solar composition tuple `(chem_id, xa)`."""
    names = ["h1", "he4", "c12", "n14", "o16", "ne20", "mg24"]
    chem_id = [int(chem.get_nuclide_index(n) or 0) for n in names]
    y = 1.0 - (x + z)
    xc = 3.2724592105263235e-3
    xn = 9.5023842105263292e-4
    xo = 8.8218000000000601e-3
    sum6 = x + y + xc + xn + xo
    xa = np.array([x, y, xc, xn, xo, 0.0, 1.0 - sum6], dtype=np.float64)
    return chem_id, xa


def _atm_teff(l_val: float, r_val: float) -> float:
    """Evaluate blackbody `Teff` via `_rust.pow` matching `atm_Teff`."""
    denom = 4.0 * constants.PI * r_val * r_val * constants.BOLTZ_SIGMA
    return float(_rust.pow(l_val / denom, 0.25))


def test_mesa_26_4_1_atm_oracles_match_in_strict_mode() -> None:
    """Verify all `525` rows of MESA 26.4.1 `atm_oracles` in `strict` mode."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    oracles_dir = repo_root / "benchmarks" / "fortran_mesa" / "atm_oracles"
    for rel_name in (
        "Makefile",
        "README.md",
        "gen_atm_oracles.f90",
        "mesa_26_4_1_atm_oracles.tsv",
    ):
        text = (oracles_dir / rel_name).read_text(encoding="utf-8")
        for tok in _FORBIDDEN_TOKENS:
            assert tok not in text, f"Forbidden token {tok!r} in {rel_name}"

    tsv_text = (oracles_dir / "mesa_26_4_1_atm_oracles.tsv").read_text(
        encoding="utf-8"
    )
    for header in (
        "# mesa_version: r26.4.1",
        "# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd",
        "# mesasdk_version: x86_64-linux-26.6.1",
        "# math_backend: CRMATH",
    ):
        assert header in tsv_text

    groups: dict[
        tuple[str, str, str, str, str, str, str], dict[str, float]
    ] = {}
    row_count = 0
    for line in tsv_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("row_id\t"):
            continue
        cols = line.split("\t")
        assert len(cols) == 11, f"Malformed TSV line: {line!r}"
        key = (cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7])
        groups.setdefault(key, {})[cols[8]] = _hex_to_f64(cols[9])
        row_count += 1

    assert row_count == 525
    consumed_rows = 0

    with spyres.numerics_mode_context("strict"):
        for (sec, lbl, x1, x2, x3, x4, x5), outs in groups.items():
            v1, v2, v3, v4, v5 = (
                _hex_to_f64(x1),
                _hex_to_f64(x2),
                _hex_to_f64(x3),
                _hex_to_f64(x4),
                _hex_to_f64(x5),
            )
            if sec == "t_tau_rel":
                rel_id = round(v1)
                if "tau_base" in outs:
                    _check_zero_ulp(
                        atm.get_t_tau_base(rel_id),
                        outs["tau_base"],
                        f"{lbl}.tau_base",
                    )
                else:
                    _check_zero_ulp(
                        atm.eval_t_tau(rel_id, v2, v3),
                        outs["lnT"],
                        f"{lbl}.lnT",
                    )
                    _check_zero_ulp(
                        atm.eval_t_tau_dq_dtau(rel_id, v2),
                        outs["dq_dtau"],
                        f"{lbl}.dq_dtau",
                    )
            elif sec == "e2":
                e2, de2 = _rust.atm_eval_e2(v1)
                _check_zero_ulp(float(e2), outs["e2"], f"{lbl}.e2")
                _check_zero_ulp(float(de2), outs["de2_dx"], f"{lbl}.de2_dx")
            elif sec == "e2_edge":
                assert outs["ierr"] == 0.0
                e2, de2 = _rust.atm_eval_e2(v1)
                _check_zero_ulp(float(e2), outs["e2"], f"{lbl}.e2")
                _check_zero_ulp(float(de2), outs["de2_dx"], f"{lbl}.de2_dx")
            elif sec == "paczynski":
                gradr = atm.eval_paczynski_gradr(
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    constants.LSUN,
                    constants.MSUN,
                    constants.RSUN,
                    constants.STANDARD_CGRAV,
                )
                _check_zero_ulp(gradr, outs["gradr"], f"{lbl}.gradr")
            elif sec == "t_tau_atm":
                p0, rel_name, op_mode = lbl.split(":")
                cid, xa = _solar_species_and_xa(0.70, 0.02)
                kap_g = {
                    "fixed": 0.35 if "solar" in p0 else 0.34,
                    "iterated": 0.50,
                    "varying": 0.40,
                }[op_mode]
                errtol = 1.0e-9 if op_mode == "varying" else 1.0e-6
                res = atm.eval_t_tau_atm(
                    v1,
                    v3,
                    v4,
                    v5,
                    constants.STANDARD_CGRAV,
                    kap_g,
                    v2,
                    rel_name,
                    op_mode,
                    errtol,
                    30,
                    500,
                    False,
                    _atm_teff(v3, v4),
                    chem_id=cid,
                    xa=xa,
                    zbase=0.02,
                )
                got_map = {
                    "lnT": res.ln_t,
                    "dlnT_dL": res.dln_t_dl,
                    "dlnT_dlnR": res.dln_t_dln_r,
                    "dlnT_dlnM": res.dln_t_dln_m,
                    "dlnT_dlnkap": res.dln_t_dln_kap,
                    "lnP": res.ln_p,
                    "dlnP_dL": res.dln_p_dl,
                    "dlnP_dlnR": res.dln_p_dln_r,
                    "dlnP_dlnM": res.dln_p_dln_m,
                    "dlnP_dlnkap": res.dln_p_dln_kap,
                    "kap": res.kap,
                }
                for k, exp_v in outs.items():
                    _check_zero_ulp(got_map[k], exp_v, f"{lbl}.{k}")
            elif sec == "table":
                tid = atm.get_table_id(lbl)
                res = atm.eval_table(
                    v1, v2, v3, constants.STANDARD_CGRAV, tid, v4, False, v5
                )
                got_map = {
                    "lnT": res.ln_t,
                    "dlnT_dL": res.dln_t_dl,
                    "dlnT_dlnR": res.dln_t_dln_r,
                    "dlnT_dlnM": res.dln_t_dln_m,
                    "dlnT_dlnkap": res.dln_t_dln_kap,
                    "lnP": res.ln_p,
                    "dlnP_dL": res.dln_p_dl,
                    "dlnP_dlnR": res.dln_p_dln_r,
                    "dlnP_dlnM": res.dln_p_dln_m,
                    "dlnP_dlnkap": res.dln_p_dln_kap,
                    "kap": res.kap,
                }
                for k, exp_v in outs.items():
                    _check_zero_ulp(got_map[k], exp_v, f"{lbl}.{k}")
            elif sec in ("table_ab", "table_ab_edge"):
                if sec == "table_ab_edge":
                    assert outs["ierr"] == 0.0
                    tid = atm.ATM_TABLE_TAU_100
                    a, b = atm.get_table_alfa_beta(v1, v2, v3, v4, v5, tid)
                else:
                    tid = (
                        atm.ATM_TABLE_PHOTOSPHERE
                        if "photosphere" in lbl
                        else atm.ATM_TABLE_TAU_100
                    )
                    teff = v4 if v4 > 0.0 else _atm_teff(v1, v2)
                    a, b = atm.get_table_alfa_beta(
                        v1, teff, v2, v3, constants.STANDARD_CGRAV, tid
                    )
                _check_zero_ulp(a, outs["alfa"], f"{lbl}.alfa")
                _check_zero_ulp(b, outs["beta"], f"{lbl}.beta")
                if "tau_base" in outs:
                    _check_zero_ulp(
                        atm.get_table_base(tid),
                        outs["tau_base"],
                        f"{lbl}.tau_base",
                    )
            elif sec == "table_blend":
                off_rel = "Eddington" if "edge" in lbl else "solar_Hopf"
                cid, xa = _solar_species_and_xa(0.70, v4)
                res, tbase = atm.eval_table_atm(
                    v1,
                    v2,
                    v3,
                    constants.STANDARD_CGRAV,
                    "WD_tau_25",
                    v4,
                    atm_off_table_option="T_tau",
                    t_tau_relation=off_rel,
                    t_tau_opacity="fixed",
                    kap_guess=v5,
                    pextra_factor=1.0,
                    errtol=1.0e-6,
                    max_iters=0,
                    max_steps=500,
                    skip_partials=False,
                    teff=_atm_teff(v1, v2),
                    chem_id=cid,
                    xa=xa,
                    zbase=v4,
                )
                _check_zero_ulp(tbase, outs["kap"], f"{lbl}.tau_base")
                got_map = {
                    "lnT": res.ln_t,
                    "dlnT_dL": res.dln_t_dl,
                    "dlnT_dlnR": res.dln_t_dln_r,
                    "dlnT_dlnM": res.dln_t_dln_m,
                    "dlnT_dlnkap": res.dln_t_dln_kap,
                    "lnP": res.ln_p,
                    "dlnP_dL": res.dln_p_dl,
                    "dlnP_dlnR": res.dln_p_dln_r,
                    "dlnP_dlnM": res.dln_p_dln_m,
                    "dlnP_dlnkap": res.dln_p_dln_kap,
                }
                for k, exp_v in outs.items():
                    if k != "kap":
                        _check_zero_ulp(got_map[k], exp_v, f"{lbl}.{k}")
            elif sec == "irradiated":
                cid, xa = _solar_species_and_xa(0.70, 0.01)
                irr = atm.eval_irradiated(
                    v1,
                    v2,
                    v3,
                    constants.STANDARD_CGRAV,
                    v4,
                    1.0e6,
                    1.5e-2,
                    4.0e-3,
                    v5,
                    1.0e-6,
                    30,
                    False,
                    chem_id=cid,
                    xa=xa,
                    zbase=0.01,
                    low_t_option="lowT_Freedman11",
                )
                got_map = {
                    "kap": irr.kap,
                    "tau": irr.tau,
                    "lnT": irr.ln_t,
                    "dlnT_dL": irr.dln_t_dl,
                    "dlnT_dlnR": irr.dln_t_dln_r,
                    "dlnT_dlnM": irr.dln_t_dln_m,
                    "dlnT_dlnkap": irr.dln_t_dln_kap,
                }
                for k, exp_v in outs.items():
                    _check_zero_ulp(got_map[k], exp_v, f"{lbl}.{k}")
            elif sec == "edge_status":
                cid, xa = _solar_species_and_xa(0.70, 0.02)
                if lbl in ("table_l_nan", "table_teff_zero", "table_z_neg"):
                    assert outs["ierr"] == 0.0
                    res = atm.eval_table(
                        v1,
                        v2,
                        v3,
                        constants.STANDARD_CGRAV,
                        atm.ATM_TABLE_TAU_100,
                        v4,
                        True,
                        v5,
                    )
                    _check_zero_ulp(res.ln_p, outs["lnP"], f"{lbl}.lnP")
                    _check_zero_ulp(res.ln_t, outs["lnT"], f"{lbl}.lnT")
                elif lbl == "table_cgrav_zero":
                    assert outs["ierr"] == 0.0
                    res = atm.eval_table(
                        v1,
                        v2,
                        v3,
                        v4,
                        atm.ATM_TABLE_TAU_100,
                        0.02,
                        True,
                        v5,
                    )
                    _check_zero_ulp(res.ln_p, outs["lnP"], f"{lbl}.lnP")
                    _check_zero_ulp(res.ln_t, outs["lnT"], f"{lbl}.lnT")
                elif lbl == "uniform_tau_nan":
                    assert outs["ierr"] < 0.0
                    with pytest.raises(ValueError):
                        atm.eval_t_tau_uniform(
                            v1,
                            v2,
                            v3,
                            v4,
                            constants.STANDARD_CGRAV,
                            0.35,
                            1.0,
                            atm.ATM_T_TAU_EDDINGTON,
                            1.0e-4,
                            0,
                            True,
                            v5,
                            chem_id=cid,
                            xa=xa,
                            zbase=0.02,
                        )
                elif lbl == "uniform_errtol_zero":
                    assert outs["ierr"] < 0.0
                    with pytest.raises(ValueError):
                        atm.eval_t_tau_uniform(
                            v1,
                            v2,
                            v3,
                            v4,
                            constants.STANDARD_CGRAV,
                            0.35,
                            1.0,
                            atm.ATM_T_TAU_EDDINGTON,
                            0.0,
                            10,
                            True,
                            v5,
                            chem_id=cid,
                            xa=xa,
                            zbase=0.02,
                        )
                elif lbl == "varying_errtol_zero":
                    assert outs["ierr"] < 0.0
                    with pytest.raises(ValueError):
                        atm.eval_t_tau_varying(
                            v1,
                            v2,
                            v3,
                            v4,
                            constants.STANDARD_CGRAV,
                            atm.ATM_T_TAU_EDDINGTON,
                            0.0,
                            100,
                            True,
                            _atm_teff(v2, v3),
                            chem_id=cid,
                            xa=xa,
                            zbase=0.02,
                        )
                elif lbl == "irr_kapv_zero_gamma_zero":
                    assert outs["ierr"] < 0.0
                    cid_irr, xa_irr = _solar_species_and_xa(0.70, 0.01)
                    with pytest.raises(ValueError):
                        atm.eval_irradiated(
                            v1,
                            v2,
                            v3,
                            constants.STANDARD_CGRAV,
                            v4,
                            v5,
                            0.35,
                            0.0,
                            0.0,
                            1.0e-6,
                            10,
                            True,
                            chem_id=cid_irr,
                            xa=xa_irr,
                            zbase=0.01,
                            low_t_option="lowT_Freedman11",
                        )
                elif lbl in _RUST_ONLY_EDGE_STATUS:
                    # `build_t_tau_*` drivers are Rust-only (`spyres-atm`).
                    assert outs["ierr"] < 0.0
                else:
                    raise AssertionError(f"Unexpected edge_status {lbl!r}")
            elif sec in _RUST_ONLY_SECTIONS:
                # Rust-only `atm_lib`, `teff_g`, `gtv`, and `build_*` rows are
                # verified at 0 ULP in `crates/spyres-atm/tests/atm/`.
                assert outs
            else:
                raise AssertionError(f"Unexpected atm oracle section {sec!r}")
            consumed_rows += len(outs)

    assert consumed_rows == row_count
