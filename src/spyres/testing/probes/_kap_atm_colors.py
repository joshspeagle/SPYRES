# SPDX-License-Identifier: GPL-3.0-or-later
"""Level-2 hex probes for ``kap``, ``atm``, and ``colors``."""

from __future__ import annotations

import math
import pathlib

import numpy as np

from spyres import _rust, chem, colors, constants, kap
from spyres.testing.probes import _hex_helpers


def _eval_kap_case(
    blk: list[dict[str, str]],
    cfg: tuple[str, str, str, bool, bool, float],
) -> list[int]:
    k_opt, co_opt, lt_opt, t2, uzb, eta = cfg
    vals = {
        r["label"]: _hex_helpers.raw_hex_to_float64(r["raw_bits_hex"])
        for r in blk
    }
    out = kap.kap_get_results(
        z=vals["Z"],
        x=vals["X"],
        zbase=vals["Zbase"],
        xc=vals["xc"],
        xn=vals["xn"],
        xo=vals["xo"],
        xne=vals["xne"],
        log_rho=vals["logRho"],
        log_t=vals["logT"],
        lnfree_e=vals["lnfree_e"],
        eta=eta,
        zbar=vals["zbar"],
        kap_option=k_opt,
        kap_co_option=co_opt,
        kap_low_t_option=lt_opt,
        use_type2_opacities=t2,
        use_zbase_for_type1=uzb,
        backend="rust",
    )
    actual = (
        out.log10_kap,
        out.dlnkap_dln_rho,
        out.dlnkap_dln_t,
        out.kap,
        out.kap * out.dlnkap_dln_rho,
        out.kap * out.dlnkap_dln_t,
        out.kap_fracs[kap.I_FRAC_TYPE2],
    )
    return [
        _hex_helpers.ulp_distance(a, blk[11 + j]["raw_bits_hex"])
        for j, a in enumerate(actual)
    ]


def _probe_kap(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "kap")
    cfgs = (
        ("gs98", "gn93_co", "lowT_fa05_gs98", False, False, -10.0),
        ("gs98", "gn93_co", "lowT_fa05_gs98", True, False, -10.0),
        ("a09", "a09_co", "AESOPUS", True, True, -20.0),
    )
    ulps: list[int] = []
    for idx, cfg in enumerate(cfgs):
        ulps.extend(_eval_kap_case(rows[idx * 18 : (idx + 1) * 18], cfg))
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    # 3 blocks x 7 output channels = 21 computed outputs (rows 0..10 inputs).
    return (
        21,
        checked,
        zeros,
        max_u,
        "All 21 gs98, CO-enhanced, and AESOPUS outputs at 0 ULP.",
    )


def _make_atm_test_xa(x: float, z: float) -> np.ndarray:
    y = 1.0 - (x + z)
    xa = np.array(
        [
            x,
            y,
            3.2724592105263235e-03,
            9.5023842105263292e-04,
            8.8218000000000601e-03,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )
    xa[6] = 1.0 - float(np.sum(xa))
    return xa


def _probe_atm(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "atm")
    c_vals = _rust.const_probe_values()
    pi, ln10, boltz_sigma = c_vals[0], c_vals[1], c_vals[2]
    crad, msun, rsun, lsun = c_vals[4], c_vals[8], c_vals[9], c_vals[10]
    clight = c_vals[21]
    cgrav = constants.STANDARD_CGRAV
    ulps: list[int] = []

    t_names = (
        "tau_1m1",
        "tau_1",
        "tau_10",
        "tau_100",
        "WD_tau_25",
        "DB_WD_tau_25",
        "photosphere",
    )
    for idx, tname in enumerate(t_names):
        tid = _rust.atm_get_table_id(tname)
        off = idx * 6
        if tname in ("WD_tau_25", "DB_WD_tau_25"):
            logg = 7.1 if tname == "WD_tau_25" else 8.0
            teff = 5000.0 if tname == "WD_tau_25" else 25000.0
            m = 0.8 * msun
            r = math.sqrt(cgrav * m / float(_rust.exp10(logg)))
            l_val = pi * crad * clight * r * r * teff * teff * teff * teff
        else:
            m, r, l_val = msun, rsun, lsun
            teff = float(
                _rust.pow(l_val / (4.0 * pi * r * r * boltz_sigma), 0.25)
            )
        out = _rust.atm_eval_table(l_val, r, m, cgrav, tid, 0.02, True, teff)
        t_val = float(_rust.crmath_exp(out[0]))
        p_val = float(_rust.crmath_exp(out[5]))
        prad = (crad * (t_val * t_val) * (t_val * t_val)) / 3.0
        ulps.append(
            _hex_helpers.ulp_distance(out[0] / ln10, rows[off]["raw_bits_hex"])
        )
        ulps.append(
            _hex_helpers.ulp_distance(
                float(_rust.log10(p_val)), rows[off + 1]["raw_bits_hex"]
            )
        )
        ulps.append(
            _hex_helpers.ulp_distance(
                float(_rust.log10(p_val - prad)), rows[off + 5]["raw_bits_hex"]
            )
        )

    chem_ids = [
        chem.get_nuclide_index(iso)
        for iso in ("h1", "he4", "c12", "n14", "o16", "ne20", "mg24")
    ]
    xa_sol = _make_atm_test_xa(0.70, 0.02)
    r_s = float(_rust.exp10(float(_rust.log10(rsun))))
    m_s = float(_rust.exp10(float(_rust.log10(msun))))
    teff_s = float(_rust.exp10(float(_rust.log10(5776.0))))
    l_s = pi * crad * clight * r_s * r_s * teff_s * teff_s * teff_s * teff_s
    for v_idx, (rel_name, tau_in) in enumerate(
        (
            ("Eddington", -1.0),
            ("Krishna_Swamy", -1.0),
            ("solar_Hopf", -1.0),
            ("Trampedach_solar", -1.0),
            ("Eddington", 100.0),
        )
    ):
        off = 42 + v_idx * 6
        tid = _rust.atm_get_t_tau_id(rel_name)
        tau_b = _rust.atm_get_t_tau_base(tid) if tau_in < 0.0 else tau_in
        out_v = _rust.atm_eval_t_tau_varying(
            tau_b,
            l_s,
            r_s,
            m_s,
            cgrav,
            tid,
            1.0e-9,
            500,
            True,
            teff_s,
            chem_ids,
            xa_sol,
            0.02,
            "low_t_fa05_gs98",
        )
        t_v = float(_rust.crmath_exp(out_v[0]))
        p_v = float(_rust.crmath_exp(out_v[5]))
        ulps.append(
            _hex_helpers.ulp_distance(
                float(_rust.log10(t_v)), rows[off]["raw_bits_hex"]
            )
        )
        ulps.append(
            _hex_helpers.ulp_distance(
                float(_rust.log10(p_v)), rows[off + 1]["raw_bits_hex"]
            )
        )

    tid_edd = _rust.atm_get_t_tau_id("Eddington")
    m_fix = 1.9892000000000002e32
    r_fix = 6.3556231577545586e10
    l_fix = 2.4015399190199118e32
    teff_fix = float(
        _rust.pow(l_fix / (4.0 * pi * r_fix * r_fix * boltz_sigma), 0.25)
    )
    out_fix = _rust.atm_eval_t_tau_uniform(
        100.0,
        l_fix,
        r_fix,
        m_fix,
        cgrav,
        5.8850802481174469e-02,
        1.0,
        tid_edd,
        1.0e-6,
        0,
        True,
        teff_fix,
        chem_ids,
        xa_sol,
        0.02,
        "low_t_fa05_gs98",
    )
    ulps.append(
        _hex_helpers.ulp_distance(out_fix[5] / ln10, rows[72]["raw_bits_hex"])
    )
    ulps.append(
        _hex_helpers.ulp_distance(out_fix[0] / ln10, rows[73]["raw_bits_hex"])
    )

    out_it = _rust.atm_eval_t_tau_uniform(
        150.0,
        l_s,
        r_s,
        m_s,
        cgrav,
        0.5,
        1.0,
        tid_edd,
        1.0e-6,
        30,
        True,
        teff_s,
        chem_ids,
        xa_sol,
        0.02,
        "low_t_fa05_gs98",
    )
    ulps.append(
        _hex_helpers.ulp_distance(out_it[5] / ln10, rows[75]["raw_bits_hex"])
    )
    ulps.append(
        _hex_helpers.ulp_distance(out_it[0] / ln10, rows[76]["raw_bits_hex"])
    )

    xa_irr = _make_atm_test_xa(0.70, 0.01)
    m_irr = 1.5 * constants.M_JUPITER
    r_irr = math.sqrt(cgrav * m_irr * 10.0 / (1.0e6 * 1.5e-2))
    l_irr = pi * crad * clight * r_irr * r_irr * (900.0**4)
    out_irr = _rust.atm_eval_irradiated(
        l_irr,
        r_irr,
        m_irr,
        cgrav,
        1000.0,
        1.0e6,
        1.5e-2,
        4.0e-3,
        0.0,
        1.0e-6,
        30,
        True,
        chem_ids,
        xa_irr,
        0.01,
        "lowt_freedman11",
    )
    ulps.append(_hex_helpers.ulp_distance(out_irr[0], rows[78]["raw_bits_hex"]))
    ulps.append(_hex_helpers.ulp_distance(out_irr[1], rows[84]["raw_bits_hex"]))
    ulps.append(
        _hex_helpers.ulp_distance(
            float(_rust.crmath_exp(out_irr[2])), rows[88]["raw_bits_hex"]
        )
    )
    ulps.append(
        _hex_helpers.ulp_distance(out_irr[2] / ln10, rows[89]["raw_bits_hex"])
    )

    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        39,
        checked,
        zeros,
        max_u,
        (
            "All 39 computed atm outputs across 7 tables, 5 T(tau) varying, "
            "2 T(tau) uniform, and irradiated atmospheres."
        ),
    )


def _probe_colors(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    rows = _hex_helpers.load_tsv_rows(hex_root, "colors")
    grid = colors.get_builtin_colors_grid()
    ulps: list[int] = []
    cursor = 0

    def _check(expected_label: str, actual: float) -> None:
        nonlocal cursor
        row = rows[cursor]
        if row["label"] != expected_label:
            raise AssertionError(
                f"colors TSV row {cursor} label mismatch: "
                f"{row['label']!r} != {expected_label!r}"
            )
        ulps.append(
            _hex_helpers.ulp_distance(float(actual), row["raw_bits_hex"])
        )
        cursor += 1

    # 0: Flux cube size in MiB (`colors/private/colors_utils.f90:664-668`).
    nt = float(len(grid.teff_grid))
    ng = float(len(grid.logg_grid))
    nm = float(len(grid.meta_grid))
    nlam = float(len(grid.wavelengths))
    cube_mb = (((nt * ng) * nm) * nlam) * 8.0 / (1024.0 * 1024.0)
    _check("colors: flux cube loaded ( x x x ,", cube_mb)

    col_names = _rust.py_colors_column_names()

    def _check_eval(teff: float, log_g: float, feh: float, r_cm: float) -> None:
        vals = _rust.py_colors_eval_colors(
            teff, log_g, feh, r_cm, colors.D_10PC_CM, "Vega", "Hermite"
        )
        for j, cname in enumerate(col_names):
            _check(cname, float(vals[j]))

    # Group 1: representative stellar types.
    for teff, log_g, feh, radius in (
        (5778.0, 4.44, 0.0, constants.RSUN),
        (15000.0, 4.0, 0.0, 5.0 * constants.RSUN),
        (4000.0, 2.0, 0.0, 20.0 * constants.RSUN),
    ):
        _check_eval(teff, log_g, feh, radius)

    # Group 2a: vary [M/H].
    for meta in (-2.0, -1.0, 0.0, 0.5):
        _check("# MH=", meta)
        _check_eval(5778.0, 4.44, meta, constants.RSUN)

    # Group 2b: vary log g.
    for log_g in (1.0, 2.5, 4.0, 5.0):
        _check("# logg=", log_g)
        _check_eval(5778.0, log_g, 0.0, constants.RSUN)

    # Group 2c: vary Teff.
    sweep_teff = (3500.0, 6000.0, 10000.0, 20000.0)
    for teff in sweep_teff:
        _check("# Teff=", teff)
        _check_eval(teff, 4.0, 0.0, constants.RSUN)

    # Group 3a: solar SED sample.
    wav_sed, sed = _rust.py_colors_eval_sed(
        5778.0, 4.44, 0.0, constants.RSUN, colors.D_10PC_CM, "Hermite"
    )
    n_wav = len(wav_sed)
    stride = max(1, n_wav // 20)
    for idx in range(0, n_wav, stride):
        _check("-", float(wav_sed[idx]))
        _check("-", float(sed[idx]))

    # Group 3b: wavelength coverage (`colors/test/src/test_colors.f90:279-339`).
    _check("# wavelength_coverage_sanity  logg=4.0  FeH=0.0  rel_tol=", 5.0e-3)
    wav_min = float(np.min(grid.wavelengths))
    wav_max = float(np.max(grid.wavelengths))
    r_over_d = constants.RSUN / colors.D_10PC_CM
    r_over_d2 = r_over_d * r_over_d
    for teff in sweep_teff:
        vals = _rust.py_colors_eval_colors(
            teff, 4.0, 0.0, constants.RSUN, colors.D_10PC_CM, "Vega", "Hermite"
        )
        local_flux = float(vals[1])
        t2 = teff * teff
        t4 = t2 * t2
        expected_flux = constants.BOLTZ_SIGMA * t4 * r_over_d2
        abs_err = abs(local_flux - expected_flux)
        rel_err = abs_err / expected_flux
        _check("# case: Teff =", teff)
        _check("Wav_min_AA", wav_min)
        _check("Wav_max_AA", wav_max)
        _check("Flux_actual", local_flux)
        _check("Flux_expected", expected_flux)
        _check("Flux_abserr", abs_err)
        _check("Flux_relerr", rel_err)

    if cursor != len(rows):
        raise AssertionError(
            f"Expected all {len(rows)} colors rows, consumed {cursor}"
        )
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (
        len(rows),
        checked,
        zeros,
        max_u,
        (
            "All 234 colors outputs across cube MiB, Groups 1-2, stride SED, "
            "solar SED, and wavelength-coverage bolometric checks."
        ),
    )
