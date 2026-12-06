# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact 64-bit IEEE-754 Python tests against MESA 26.4.1 colors oracles.

Enforces ``>Q`` big-endian uint64 bit equality (including ``-0.0`` vs ``+0.0``
and quiet-NaN sign/payload bits) hermetically without ``$MESA_DIR`` across all
``spyres._rust``-exposed oracle rows from
``benchmarks/fortran_mesa/colors_oracles/mesa_26_4_1_colors_oracles.tsv``.
"""

from __future__ import annotations

import csv
import pathlib
import struct

import numpy as np

import spyres
from spyres import _rust, constants

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_ORACLES_DIR = _REPO_ROOT / "benchmarks" / "fortran_mesa" / "colors_oracles"
_ORACLE_TSV = _ORACLES_DIR / "mesa_26_4_1_colors_oracles.tsv"
_FIXTURES = _ORACLES_DIR / "fixtures"
_D10_ORACLE = 10.0 * 3.0856775814913673e18
_QNAN_POS = struct.unpack(">d", bytes.fromhex("7ff8000000000000"))[0]
_NEG_ZERO = struct.unpack(">d", bytes.fromhex("8000000000000000"))[0]


def _f64_bits(val: float) -> int:
    return int(struct.unpack(">Q", struct.pack(">d", float(val)))[0])


def _load_oracle_rows() -> dict[tuple[str, str, str], int]:
    rows: dict[tuple[str, str, str], int] = {}
    with _ORACLE_TSV.open(encoding="utf-8") as fh:
        filtered = (
            line
            for line in fh
            if line.strip() and not line.lstrip().startswith("#")
        )
        for rec in csv.DictReader(filtered, delimiter="\t"):
            key = (rec["section"], rec["case_label"], rec["out_name"])
            rows[key] = int(rec["raw_bits_hex"], 16)
    return rows


def _load_mini_vega() -> tuple[np.ndarray, np.ndarray]:
    lines = (
        (_FIXTURES / "mini_vega.txt").read_text(encoding="utf-8").splitlines()
    )
    # Unconditional physical line-1 skip matching colors_utils.f90:134.
    waves: list[float] = []
    fluxes: list[float] = []
    for raw in lines[1:]:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = [
            t.replace("d", "e").replace("D", "e")
            for t in line.replace(",", " ").split()
        ]
        if len(toks) >= 2:
            waves.append(float(toks[0]))
            fluxes.append(float(toks[1]))
    return np.asarray(waves, dtype=np.float64), np.asarray(
        fluxes, dtype=np.float64
    )


def _load_mini_b_filter() -> tuple[np.ndarray, np.ndarray]:
    lines = (
        (_FIXTURES / "mini_filters" / "B.dat")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    waves: list[float] = []
    trans: list[float] = []
    # Skip header line ("Wavelength,Transmission") matching parse_filter_text.
    for raw in lines[1:]:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.replace(",", " ").split()
        if len(toks) >= 2:
            waves.append(float(toks[0]))
            trans.append(float(toks[1]))
    return np.asarray(waves, dtype=np.float64), np.asarray(
        trans, dtype=np.float64
    )


def test_python_colors_oracles_exact_64bit_equality() -> None:
    """Verify every Python-exposed colors oracle row at exact uint64 bits."""
    oracles = _load_oracle_rows()
    checked = 0

    def _assert_bits(sec: str, label: str, out: str, actual: float) -> None:
        nonlocal checked
        exp = oracles[(sec, label, out)]
        got = _f64_bits(actual)
        assert got == exp, (
            f"{sec}::{label}::{out}: got 0x{got:016x}, expected 0x{exp:016x}"
        )
        checked += 1

    with spyres.numerics_mode_context("strict"):
        # Finite dilute_flux cases
        for label, f_arr, rad, dist in (
            ("subroutine_solar", [1.0e6], constants.RSUN, _D10_ORACLE),
            ("r_zero", [1.0e6], 0.0, _D10_ORACLE),
            ("neg_zero_flux", [_NEG_ZERO], 1.0, 2.0),
        ):
            out = _rust.py_colors_dilute_flux(
                np.asarray(f_arr, dtype=np.float64), rad, dist
            )
            _assert_bits("dilute_flux", label, "flux", float(out[0]))

        # Trapezoidal & Simpson quadrature
        x5 = np.array([1.0, 2.0, 4.0, 7.0, 11.0], dtype=np.float64)
        y5 = np.array([2.0, 5.0, 3.0, 8.0, 1.0], dtype=np.float64)
        x4 = np.array([1.0, 2.5, 5.0, 9.0], dtype=np.float64)
        y4 = np.array([3.0, 1.5, 4.0, 2.0], dtype=np.float64)
        x2 = np.array([1.0, 3.0], dtype=np.float64)
        y2 = np.array([2.0, 6.0], dtype=np.float64)

        for label, x_a, y_a in (
            ("n5_nonuniform", x5, y5),
            ("n2", x2, y2),
            ("neg_zero_y", x2, np.array([_NEG_ZERO, _NEG_ZERO])),
            ("nan_y", x2, np.array([1.0, _QNAN_POS])),
        ):
            _assert_bits(
                "trap",
                label,
                "integral",
                _rust.py_colors_trapezoidal_integration(x_a, y_a),
            )

        for label, x_a, y_a in (
            ("n5_nonuniform", x5, y5),
            ("n4_nonuniform", x4, y4),
            ("n3_nonuniform", x5[:3], y5[:3]),
            ("n2", x2, y2),
            ("neg_zero_y", x4, np.full(4, _NEG_ZERO)),
            ("nan_y", x4, np.array([1.0, _QNAN_POS, 2.0, 3.0])),
            ("dup_x_0_1", np.array([1.0, 1.0, 2.0, 3.0]), y4),
        ):
            _assert_bits(
                "simpson",
                label,
                "integral",
                _rust.py_colors_simpson_integration(x_a, y_a),
            )

        # interpolate_array edge cases (tiny 1e-31, dummy [-999, 1], NaN, -0.0)
        tin = np.array([1.0e-31, 2.0e-31], dtype=np.float64)
        tyo = np.array([10.0, 20.0], dtype=np.float64)
        txo = np.array([0.5e-31, 1.5e-31, 2.5e-31, _QNAN_POS], dtype=np.float64)
        y_int = _rust.py_colors_interpolate_array(tin, tyo, txo)
        for i, label in enumerate(
            ("tiny_left", "tiny_mid", "tiny_right", "nan_xout")
        ):
            _assert_bits("interp_array", label, "y", float(y_int[i]))

        for label, xi, yi, xo in (
            (
                "dup_x_at_1",
                np.array([0.0, 1.0, 1.0, 2.0]),
                np.array([10.0, 20.0, 30.0, 40.0]),
                np.array([1.0]),
            ),
            (
                "zero_one_mid",
                np.array([0.0, 1.0]),
                np.array([10.0, 20.0]),
                np.array([0.5]),
            ),
            (
                "neg999_one_mid",
                np.array([-999.0, 1.0]),
                np.array([10.0, 20.0]),
                np.array([-500.0]),
            ),
            (
                "nan_y",
                np.array([100.0, 200.0]),
                np.array([10.0, _QNAN_POS]),
                np.array([150.0]),
            ),
            (
                "neg_zero_clamp",
                np.array([100.0, 200.0]),
                np.array([_NEG_ZERO, 1.0]),
                np.array([50.0, 100.0]),
            ),
        ):
            _assert_bits(
                "interp_array",
                label,
                "y",
                float(_rust.py_colors_interpolate_array(xi, yi, xo)[0]),
            )

        # zero_point & calculate_synthetic exact sentinels / values
        vw, vf = _load_mini_vega()
        fw_b, ft_b = _load_mini_b_filter()
        zp_vega_b = _rust.py_colors_compute_vega_zero_point(vw, vf, fw_b, ft_b)
        _assert_bits("zero_point", "vega_mini_B", "zp", zp_vega_b)
        _assert_bits(
            "zero_point",
            "st_mini_B",
            "zp",
            _rust.py_colors_compute_st_zero_point(fw_b, ft_b),
        )
        _assert_bits(
            "zero_point",
            "ab_mini_B",
            "zp",
            _rust.py_colors_compute_ab_zero_point(fw_b, ft_b),
        )

        fw3 = np.array([4000.0, 4500.0, 5000.0])
        ft3z = np.zeros(3)
        _assert_bits(
            "zero_point",
            "st_zero_filter",
            "zp",
            _rust.py_colors_compute_st_zero_point(fw3, ft3z),
        )
        _assert_bits(
            "zero_point",
            "ab_zero_filter",
            "zp",
            _rust.py_colors_compute_ab_zero_point(fw3, ft3z),
        )
        _assert_bits(
            "zero_point",
            "vega_zero_filter",
            "zp",
            _rust.py_colors_compute_vega_zero_point(vw, vf, fw3, ft3z),
        )
        _assert_bits(
            "zero_point",
            "st_nan_trans",
            "zp",
            _rust.py_colors_compute_st_zero_point(
                fw3, np.array([0.5, _QNAN_POS, 0.5])
            ),
        )
        _assert_bits(
            "zero_point",
            "ab_neg_wave",
            "zp",
            _rust.py_colors_compute_ab_zero_point(
                np.array([-10.0, 4500.0, 5000.0]), np.array([0.5, 1.0, 0.5])
            ),
        )
        _assert_bits(
            "zero_point",
            "ab_nan_wave",
            "zp",
            _rust.py_colors_compute_ab_zero_point(
                np.array([_QNAN_POS, 4500.0, 5000.0]), np.array([0.5, 1.0, 0.5])
            ),
        )
        _assert_bits(
            "zero_point",
            "vega_nan_flux",
            "zp",
            _rust.py_colors_compute_vega_zero_point(
                np.array([3000.0, 4500.0, 6000.0]),
                np.array([1.0, _QNAN_POS, 1.0]),
                fw3,
                np.array([0.5, 1.0, 0.5]),
            ),
        )

        w4 = np.array([3500.0, 4200.0, 4800.0, 5500.0])
        f4 = np.array([1.0e-10, 2.0e-10, 1.5e-10, 1.0e-10])
        for label, ww, ff, zp in (
            ("pos_mini_B", w4, f4, zp_vega_b),
            (
                "neg_flux_uncleaned",
                np.array([-100.0, 4200.0, 4800.0, 5500.0]),
                np.array([1.0e-10, -0.5e-10, 2.0e-10, 1.0e-10]),
                zp_vega_b,
            ),
            ("neg_syn_flux_huge", w4, -f4, zp_vega_b),
            ("zero_zp_huge", w4, f4, 0.0),
            ("neg_zero_zp_huge", w4, f4, _NEG_ZERO),
            (
                "nan_flux_huge",
                w4,
                np.array([f4[0], _QNAN_POS, f4[2], f4[3]]),
                zp_vega_b,
            ),
            ("nan_zp_huge", w4, f4, _QNAN_POS),
        ):
            _assert_bits(
                "synthetic",
                label,
                "mag",
                _rust.py_colors_calculate_synthetic(ww, ff, fw_b, ft_b, zp),
            )

        # Kurucz2003all Linear & KNN SEDs + Johnson Vega/AB/ST mags & ZPs
        _, kl = _rust.py_colors_eval_sed(
            5778.0, 4.44, 0.0, constants.RSUN, _D10_ORACLE, "Linear"
        )
        _assert_bits("kurucz_linear", "solar", "f_first", float(kl[0]))
        _assert_bits("kurucz_linear", "solar", "f_400", float(kl[399]))
        _assert_bits("kurucz_linear", "solar", "f_last", float(kl[1198]))

        _, kk = _rust.py_colors_eval_sed(
            5778.0, 4.44, 0.0, constants.RSUN, _D10_ORACLE, "KNN"
        )
        _assert_bits("kurucz_knn", "solar", "f_first", float(kk[0]))
        _assert_bits("kurucz_knn", "solar", "f_400", float(kk[399]))
        _assert_bits("kurucz_knn", "solar", "f_last", float(kk[1198]))

        wav_h, kh = _rust.py_colors_eval_sed(
            5778.0, 4.44, 0.0, constants.RSUN, _D10_ORACLE, "Hermite"
        )
        for idx, fname in enumerate(_rust.py_colors_filter_names()):
            fw, ft, vega_zp, _, _ = _rust.py_colors_filter_curve(idx)
            ab_zp = _rust.py_colors_compute_ab_zero_point(fw, ft)
            st_zp = _rust.py_colors_compute_st_zero_point(fw, ft)
            _assert_bits("mesa_zp", f"johnson_{fname}", "vega_zp", vega_zp)
            _assert_bits("mesa_zp", f"johnson_{fname}", "ab_zp", ab_zp)
            _assert_bits("mesa_zp", f"johnson_{fname}", "st_zp", st_zp)
            for sys_key, zp in (
                ("solar_Vega", vega_zp),
                ("solar_AB", ab_zp),
                ("solar_ST", st_zp),
            ):
                _assert_bits(
                    "kurucz_johnson",
                    sys_key,
                    fname,
                    _rust.py_colors_calculate_synthetic(wav_h, kh, fw, ft, zp),
                )

    assert checked >= 70
