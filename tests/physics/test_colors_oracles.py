# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact 64-bit IEEE-754 Python tests against MESA 26.4.1 colors oracles.

Enforces ``>Q`` big-endian uint64 bit equality (including ``-0.0`` vs ``+0.0``
and quiet-NaN sign/payload bits) hermetically without ``$MESA_DIR`` across all
``spyres._rust``-exposed oracle rows from
``benchmarks/fortran_mesa/colors_oracles/mesa_26_4_1_colors_oracles.tsv``, and
audits all remaining Rust-only rows against
``crates/spyres-colors/tests/colors/colors_oracles.rs`` so 100% of TSV rows
are accounted for by unique index.
"""

from __future__ import annotations

import collections
import csv
import dataclasses
import pathlib
import struct

import numpy as np

import spyres
from spyres import _rust, constants

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_ORACLES_DIR = _REPO_ROOT / "benchmarks" / "fortran_mesa" / "colors_oracles"
_ORACLE_TSV = _ORACLES_DIR / "mesa_26_4_1_colors_oracles.tsv"
_RUST_ORACLE_RS = (
    _REPO_ROOT
    / "crates"
    / "spyres-colors"
    / "tests"
    / "colors"
    / "colors_oracles.rs"
)
_FIXTURES = _ORACLES_DIR / "fixtures"
_D10_ORACLE = 10.0 * 3.0856775814913673e18
_QNAN_POS = struct.unpack(">d", bytes.fromhex("7ff8000000000000"))[0]
_NEG_ZERO = struct.unpack(">d", bytes.fromhex("8000000000000000"))[0]


@dataclasses.dataclass(frozen=True)
class _OracleRow:
    idx: int
    row_id: int
    section: str
    case_label: str
    out_name: str
    in_bits: tuple[int, int, int, int]
    raw_bits: int


def _f64_bits(val: float) -> int:
    return int(struct.unpack(">Q", struct.pack(">d", float(val)))[0])


def _load_oracle_rows() -> list[_OracleRow]:
    rows: list[_OracleRow] = []
    seen_ids: set[int] = set()
    with _ORACLE_TSV.open(encoding="utf-8") as fh:
        filtered = (
            line
            for line in fh
            if line.strip() and not line.lstrip().startswith("#")
        )
        for idx, rec in enumerate(csv.DictReader(filtered, delimiter="\t")):
            row_id = int(rec["row_id"])
            assert row_id == idx + 1, f"unexpected row_id {row_id} at idx {idx}"
            assert row_id not in seen_ids, f"duplicate row_id {row_id}"
            seen_ids.add(row_id)
            rows.append(
                _OracleRow(
                    idx=idx,
                    row_id=row_id,
                    section=rec["section"],
                    case_label=rec["case_label"],
                    out_name=rec["out_name"],
                    in_bits=(
                        int(rec["in1_hex"], 16),
                        int(rec["in2_hex"], 16),
                        int(rec["in3_hex"], 16),
                        int(rec["in4_hex"], 16),
                    ),
                    raw_bits=int(rec["raw_bits_hex"], 16),
                )
            )
    return rows


# Explicit inventory of oracle keys exercised exclusively by the Rust crate
# (`crates/spyres-colors/tests/colors/colors_oracles.rs`) rather than PyO3:
# internal grid/string/loader/stencil/history/Gaia/guard paths. Zero catch-alls.
_RUST_ONLY_COUNTS: dict[tuple[str, str, str], int] = {
    ("dilute_flux", "neg_d", "flux"): 1,
    ("dilute_flux", "d_zero_flux_one", "flux"): 1,
    ("dilute_flux", "d_zero_flux_zero", "flux"): 1,
    ("dilute_flux", "nan_flux", "flux"): 1,
    ("dilute_flux", "nan_r", "flux"): 1,
    ("remove_dat", "simple", "str"): 1,
    ("remove_dat", "trailing_spaces", "str"): 1,
    ("remove_dat", "leading_spaces", "str"): 1,
    ("remove_dat", "multi_dot", "str"): 1,
    ("remove_dat", "no_dot", "str"): 1,
    ("remove_dat", "leading_dot", "str"): 1,
    ("remove_dat", "all_spaces", "str"): 1,
    ("basename", "nested", "str"): 1,
    ("basename", "file_only", "str"): 1,
    ("basename", "trailing_slash", "str"): 1,
    ("basename", "spaces", "str"): 1,
    ("resolve_path", "dot_rel", "str"): 1,
    ("resolve_path", "parent_rel", "str"): 1,
    ("resolve_path", "nonexistent_abs", "str"): 1,
    ("resolve_path", "relative", "str"): 1,
    ("resolve_path", "empty_mesa_dir_rel", "str"): 1,
    ("resolve_path", "empty_mesa_dir_abs", "str"): 1,
    ("find_interval", "below_first", "idx"): 1,
    ("find_interval", "below_first", "t"): 1,
    ("find_interval", "eq_first", "idx"): 1,
    ("find_interval", "eq_first", "t"): 1,
    ("find_interval", "interior_1", "idx"): 1,
    ("find_interval", "interior_1", "t"): 1,
    ("find_interval", "eq_knot_2", "idx"): 1,
    ("find_interval", "eq_knot_2", "t"): 1,
    ("find_interval", "eq_last", "idx"): 1,
    ("find_interval", "eq_last", "t"): 1,
    ("find_interval", "above_last", "idx"): 1,
    ("find_interval", "above_last", "t"): 1,
    ("find_interval", "nan_query", "idx"): 1,
    ("find_interval", "nan_query", "t"): 1,
    ("find_interval", "pinf_query", "idx"): 1,
    ("find_interval", "pinf_query", "t"): 1,
    ("find_interval", "ninf_query", "idx"): 1,
    ("find_interval", "ninf_query", "t"): 1,
    ("find_interval", "dummy_zero", "idx"): 1,
    ("find_interval", "dummy_zero", "t"): 1,
    ("find_interval", "dummy_999", "idx"): 1,
    ("find_interval", "dummy_999", "t"): 1,
    ("find_interval", "dummy_neg999", "idx"): 1,
    ("find_interval", "dummy_neg999", "t"): 1,
    ("find_interval", "tiny_nondummy", "idx"): 1,
    ("find_interval", "tiny_nondummy", "t"): 1,
    ("find_interval", "zero_tiny_nondummy", "idx"): 1,
    ("find_interval", "zero_tiny_nondummy", "t"): 1,
    ("find_interval", "near_neg999_nondummy", "idx"): 1,
    ("find_interval", "near_neg999_nondummy", "t"): 1,
    ("find_interval", "dup_interior", "idx"): 1,
    ("find_interval", "dup_interior", "t"): 1,
    ("find_interval", "empty", "idx"): 1,
    ("find_interval", "empty", "t"): 1,
    ("find_interval", "neg_zero_grid_pos0", "idx"): 1,
    ("find_interval", "neg_zero_grid_pos0", "t"): 1,
    ("find_interval", "single_below", "idx"): 1,
    ("find_interval", "single_below", "t"): 1,
    ("find_interval", "single_eq", "idx"): 1,
    ("find_interval", "single_eq", "t"): 1,
    ("find_interval", "single_above", "idx"): 1,
    ("find_interval", "single_above", "t"): 1,
    ("find_bracket", "below", "idx"): 1,
    ("find_bracket", "interior", "idx"): 1,
    ("find_bracket", "above", "idx"): 1,
    ("find_bracket", "nan_query", "idx"): 1,
    ("find_nearest", "midpoint_tie", "ix"): 1,
    ("find_nearest", "midpoint_tie", "iy"): 1,
    ("find_nearest", "midpoint_tie", "iz"): 1,
    ("find_nearest", "nan_cases", "ix_nan_q"): 1,
    ("find_nearest", "nan_cases", "iy_pnan_g"): 1,
    ("find_nearest", "nan_cases", "iz_allnan_g"): 1,
    ("containing_cell", "mini", "ix"): 1,
    ("containing_cell", "mini", "tx"): 1,
    ("containing_cell", "mini", "iz"): 1,
    ("containing_cell", "mini", "tz"): 1,
    ("interp_lin_int", "tiny_left", "y"): 1,
    ("interp_lin_int", "tiny_mid", "y"): 1,
    ("interp_lin_int", "tiny_right", "y"): 1,
    ("interp_lin_int", "nan_xout", "y"): 1,
    ("interp_lin_int", "dup_x_at_1", "y"): 1,
    ("loaders", "read_strings_count", "n"): 1,
    ("loaders", "read_strings_1", "name"): 1,
    ("loaders", "read_strings_2", "name"): 1,
    ("loaders", "vega_len", "n"): 1,
    ("loaders", "vega_w1", "w1"): 1,
    ("loaders", "vega_f6", "f6"): 1,
    ("loaders", "filter_B_len", "n"): 1,
    ("loaders", "filter_B_t3", "t3"): 1,
    ("loaders", "unique_nt", "nt"): 1,
    ("loaders", "unique_t1", "t1"): 1,
    ("loaders", "unique_m2", "m2"): 1,
    ("loaders", "grid_to_lu_1_1_2", "lu"): 1,
    ("loaders", "load_sed_m01_f2", "f2"): 1,
    ("loaders", "stencil_flux_112_2", "f2"): 1,
    ("loaders", "sed_cached_112_2", "f2"): 1,
    ("trilinear_3d", "interior_pos", "f"): 1,
    ("trilinear_3d", "clamped", "f"): 1,
    ("trilinear_3d", "nan_x", "f"): 1,
    ("trilinear_3d", "neg_corner_tiny", "f"): 1,
    ("trilinear_3d", "nan_corner_tiny", "f"): 1,
    ("trilinear_3d", "all_neg_fallback", "f"): 1,
    ("hermite_3d", "interior", "f"): 1,
    ("hermite_3d", "boundary_cell", "f"): 1,
    ("hermite_3d", "clamped", "f"): 1,
    ("hermite_3d", "nan_x", "f"): 1,
    ("hermite_3d", "nan_corner", "f"): 1,
    ("sed_file_hermite", "mid", "flux"): 5,
    ("sed_file_linear", "mid", "flux"): 5,
    ("sed_file_knn", "mid", "flux"): 5,
    ("sed_file_knn", "exact_hit", "flux"): 5,
    ("sed_cube_linear", "edge_cube", "flux"): 4,
    ("sed_cube_knn", "edge_cube_dummy_m", "flux"): 4,
    ("sed_cube_hermite", "edge_cube_dummy_m", "flux"): 4,
    ("sed_cube_knn", "nan_teff", "flux"): 4,
    ("bolometric", "file_mini_mid", "mag_bol"): 1,
    ("bolometric", "file_mini_mid", "flux_bol"): 1,
    ("bolometric", "file_mini_mid", "interp_rad"): 1,
    ("bolometric", "mini_incomplete_corner", "mag_bol"): 1,
    ("bolometric", "mini_incomplete_corner", "flux_bol"): 1,
    ("bolometric", "mini_incomplete_corner", "interp_rad"): 1,
    ("bolometric", "r_zero_huge_mag", "mag_bol"): 1,
    ("bolometric", "r_zero_huge_mag", "flux_bol"): 1,
    ("interp_radius", "empty_lu", "rad"): 1,
    ("interp_radius", "tiny_teff_dummy_gm", "rad"): 1,
    ("interp_radius", "near_999_nondummy", "rad"): 1,
    ("interp_radius", "single_point", "rad"): 1,
    ("interp_radius", "nan_teff", "rad"): 1,
    ("bolometric", "nan_teff", "mag_bol"): 1,
    ("bolometric", "nan_teff", "flux_bol"): 1,
    ("interp_radius", "partial_nan_lu", "rad"): 1,
    ("bolometric", "neg_flux_cube", "mag_bol"): 1,
    ("bolometric", "neg_flux_cube", "flux_bol"): 1,
    ("synthetic", "pos_mini_B", "ierr"): 1,
    ("synthetic", "csv_err_file_as_dir", "mag"): 1,
    ("synthetic", "csv_err_file_as_dir", "ierr_nonzero"): 1,
    ("history", "mini_ncol", "ncol"): 1,
    ("history", "mini_eval", "ierr"): 1,
    ("history", "mini_eval", "Mag_bol"): 1,
    ("history", "mini_eval", "Flux_bol"): 1,
    ("history", "mini_eval", "Interp_rad"): 1,
    ("history", "mini_eval", "B"): 1,
    ("history", "mini_eval", "U"): 1,
    ("history", "mini_neg_teff", "ierr"): 1,
    ("history", "mini_neg_teff", "Mag_bol"): 1,
    ("history", "mini_neg_teff", "Flux_bol"): 1,
    ("history", "mini_neg_teff", "Interp_rad"): 1,
    ("history", "mini_neg_teff", "B"): 1,
    ("history", "mini_neg_teff", "U"): 1,
    ("history", "mini_csv_err", "ierr_nonzero"): 1,
    ("history", "mini_csv_err", "Mag_bol"): 1,
    ("history", "mini_csv_err", "Flux_bol"): 1,
    ("history", "mini_csv_err", "Interp_rad"): 1,
    ("history", "mini_csv_err", "B"): 1,
    ("history", "mini_csv_err", "U"): 1,
    ("history", "mini_non_last_csv_err", "ierr"): 1,
    ("history", "mini_non_last_csv_err", "Mag_bol"): 1,
    ("history", "mini_non_last_csv_err", "Flux_bol"): 1,
    ("history", "mini_non_last_csv_err", "Interp_rad"): 1,
    ("history", "mini_non_last_csv_err", "B"): 1,
    ("history", "mini_non_last_csv_err", "U"): 1,
    ("history", "mini_last_csv_err", "ierr_nonzero"): 1,
    ("history", "mini_last_csv_err", "Mag_bol"): 1,
    ("history", "mini_last_csv_err", "Flux_bol"): 1,
    ("history", "mini_last_csv_err", "Interp_rad"): 1,
    ("history", "mini_last_csv_err", "B"): 1,
    ("history", "mini_last_csv_err", "U"): 1,
    ("mesa_zp", "gaia_G", "vega_zp"): 1,
    ("mesa_zp", "gaia_G", "ab_zp"): 1,
    ("mesa_zp", "gaia_G", "st_zp"): 1,
    ("mesa_zp", "gaia_Gbp", "vega_zp"): 1,
    ("mesa_zp", "gaia_Gbp", "ab_zp"): 1,
    ("mesa_zp", "gaia_Gbp", "st_zp"): 1,
    ("mesa_zp", "gaia_Grp", "vega_zp"): 1,
    ("mesa_zp", "gaia_Grp", "ab_zp"): 1,
    ("mesa_zp", "gaia_Grp", "st_zp"): 1,
    ("mesa_zp", "gaia_Grvs", "vega_zp"): 1,
    ("mesa_zp", "gaia_Grvs", "ab_zp"): 1,
    ("mesa_zp", "gaia_Grvs", "st_zp"): 1,
    ("kurucz_gaia", "solar_Vega", "G"): 1,
    ("kurucz_gaia", "solar_AB", "G"): 1,
    ("kurucz_gaia", "solar_ST", "G"): 1,
    ("kurucz_gaia", "solar_Vega", "Gbp"): 1,
    ("kurucz_gaia", "solar_AB", "Gbp"): 1,
    ("kurucz_gaia", "solar_ST", "Gbp"): 1,
    ("kurucz_gaia", "solar_Vega", "Grp"): 1,
    ("kurucz_gaia", "solar_AB", "Grp"): 1,
    ("kurucz_gaia", "solar_ST", "Grp"): 1,
    ("kurucz_gaia", "solar_Vega", "Grvs"): 1,
    ("kurucz_gaia", "solar_AB", "Grvs"): 1,
    ("kurucz_gaia", "solar_ST", "Grvs"): 1,
}


def _load_mini_vega() -> tuple[np.ndarray, np.ndarray]:
    lines = (
        (_FIXTURES / "mini_vega.txt").read_text(encoding="utf-8").splitlines()
    )
    waves: list[float] = []
    fluxes: list[float] = []
    for raw in lines[1:]:
        line = raw.strip()
        toks = [
            t.replace("d", "e").replace("D", "e")
            for t in line.replace(",", " ").split()
        ]
        assert len(toks) >= 2, f"malformed mini_vega row: {raw!r}"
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
    for raw in lines[1:]:
        line = raw.strip()
        toks = line.replace(",", " ").split()
        assert len(toks) >= 2, f"malformed B.dat row: {raw!r}"
        waves.append(float(toks[0]))
        trans.append(float(toks[1]))
    return np.asarray(waves, dtype=np.float64), np.asarray(
        trans, dtype=np.float64
    )


def _audit_rust_only_coverage(
    rows: list[_OracleRow],
    queues: dict[tuple[str, str, str], collections.deque[int]],
    consumed: set[int],
) -> set[int]:
    rust_src = _RUST_ORACLE_RS.read_text(encoding="utf-8")
    assert f"assert_eq!(table.rows.len(), {len(rows)}" in rust_src
    assert "table.assert_all_consumed();" in rust_src
    assert '"gaia_{}"' in rust_src and '"kurucz_gaia"' in rust_src

    rust_indices: set[int] = set()
    for key, expected_count in _RUST_ONLY_COUNTS.items():
        q = queues.get(key)
        assert q is not None and len(q) == expected_count, (
            f"Rust-only key {key} expected {expected_count} rows, "
            f"found {0 if q is None else len(q)}"
        )
        sec, label, _ = key
        assert f'"{sec}"' in rust_src, f"missing section {sec!r} in Rust oracle"
        if not label.startswith("gaia_"):
            assert f'"{label}"' in rust_src, (
                f"missing case_label {label!r} for {sec!r} in Rust oracle"
            )
        for _ in range(expected_count):
            idx = q.popleft()
            assert idx not in consumed
            rust_indices.add(idx)

    assert len(consumed & rust_indices) == 0
    assert len(consumed | rust_indices) == len(rows), (
        f"unaccounted oracle rows: {len(rows) - len(consumed | rust_indices)}"
    )
    return rust_indices


def test_python_colors_oracles_exact_64bit_equality() -> None:
    """Verify every Python-exposed colors oracle row and audit 100% of TSV."""
    rows = _load_oracle_rows()
    assert len(rows) == 324, f"expected 324 oracle rows, got {len(rows)}"

    queues: dict[tuple[str, str, str], collections.deque[int]] = (
        collections.defaultdict(collections.deque)
    )
    for r in rows:
        queues[(r.section, r.case_label, r.out_name)].append(r.idx)

    consumed: set[int] = set()

    def _assert_bits(
        sec: str,
        label: str,
        out: str,
        actual: float | int,
        expected_inputs: tuple[float, float, float, float],
        *,
        is_int: bool = False,
    ) -> None:
        key = (sec, label, out)
        q = queues.get(key)
        assert q, f"missing or already consumed oracle key {key}"
        row = rows[q.popleft()]
        for k, inp_val in enumerate(expected_inputs):
            got_in = _f64_bits(inp_val)
            assert got_in == row.in_bits[k], (
                f"row {row.row_id} ({sec}::{label}::{out}) in{k + 1}: "
                f"got 0x{got_in:016x}, expected 0x{row.in_bits[k]:016x}"
            )
        got = int(actual) if is_int else _f64_bits(float(actual))
        assert got == row.raw_bits, (
            f"row {row.row_id} ({sec}::{label}::{out}): "
            f"got 0x{got:016x}, expected 0x{row.raw_bits:016x}"
        )
        consumed.add(row.idx)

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
            _assert_bits(
                "dilute_flux",
                label,
                "flux",
                float(out[0]),
                (f_arr[0], rad, dist, 0.0),
            )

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
                (float(x_a[0]), float(x_a[-1]), float(y_a[0]), float(y_a[-1])),
            )

        for label, x_a, y_a, exp_in in (
            ("n5_nonuniform", x5, y5, (1.0, 11.0, 2.0, 1.0)),
            ("n4_nonuniform", x4, y4, (1.0, 9.0, 3.0, 2.0)),
            ("n3_nonuniform", x5[:3], y5[:3], (1.0, 4.0, 2.0, 3.0)),
            ("n2", x2, y2, (1.0, 3.0, 2.0, 6.0)),
            (
                "neg_zero_y",
                x4,
                np.full(4, _NEG_ZERO),
                (1.0, 9.0, _NEG_ZERO, _NEG_ZERO),
            ),
            (
                "nan_y",
                x4,
                np.array([1.0, _QNAN_POS, 2.0, 3.0]),
                (1.0, 9.0, 1.0, _QNAN_POS),
            ),
            (
                "dup_x_0_1",
                np.array([1.0, 1.0, 2.0, 3.0]),
                y4,
                (1.0, 1.0, 2.0, 3.0),
            ),
        ):
            _assert_bits(
                "simpson",
                label,
                "integral",
                _rust.py_colors_simpson_integration(x_a, y_a),
                exp_in,
            )

        # interpolate_array edge cases (tiny 1e-31, dummy [-999, 1], NaN, -0.0)
        tin = np.array([1.0e-31, 2.0e-31], dtype=np.float64)
        tyo = np.array([10.0, 20.0], dtype=np.float64)
        txo = np.array([0.5e-31, 1.5e-31, 2.5e-31, _QNAN_POS], dtype=np.float64)
        y_int = _rust.py_colors_interpolate_array(tin, tyo, txo)
        for i, label in enumerate(
            ("tiny_left", "tiny_mid", "tiny_right", "nan_xout")
        ):
            _assert_bits(
                "interp_array",
                label,
                "y",
                float(y_int[i]),
                (float(txo[i]), float(tin[0]), float(tin[1]), 0.0),
            )

        for label, xi, yi, xo, exp_in in (
            (
                "dup_x_at_1",
                np.array([0.0, 1.0, 1.0, 2.0]),
                np.array([10.0, 20.0, 30.0, 40.0]),
                np.array([1.0]),
                (1.0, 1.0, 20.0, 30.0),
            ),
            (
                "zero_one_mid",
                np.array([0.0, 1.0]),
                np.array([10.0, 20.0]),
                np.array([0.5]),
                (0.0, 1.0, 0.5, 0.0),
            ),
            (
                "neg999_one_mid",
                np.array([-999.0, 1.0]),
                np.array([10.0, 20.0]),
                np.array([-500.0]),
                (-999.0, 1.0, -500.0, 0.0),
            ),
            (
                "nan_y",
                np.array([100.0, 200.0]),
                np.array([10.0, _QNAN_POS]),
                np.array([150.0]),
                (100.0, 200.0, 150.0, 0.0),
            ),
            (
                "neg_zero_clamp",
                np.array([100.0, 200.0]),
                np.array([_NEG_ZERO, 1.0]),
                np.array([50.0, 100.0]),
                (50.0, 100.0, _NEG_ZERO, 0.0),
            ),
        ):
            _assert_bits(
                "interp_array",
                label,
                "y",
                float(_rust.py_colors_interpolate_array(xi, yi, xo)[0]),
                exp_in,
            )

        # zero_point & calculate_synthetic exact sentinels / values
        vw, vf = _load_mini_vega()
        fw_b, ft_b = _load_mini_b_filter()
        zp_vega_b = _rust.py_colors_compute_vega_zero_point(vw, vf, fw_b, ft_b)
        _assert_bits(
            "zero_point", "vega_mini_B", "zp", zp_vega_b, (0.0, 0.0, 0.0, 0.0)
        )
        _assert_bits(
            "zero_point",
            "st_mini_B",
            "zp",
            _rust.py_colors_compute_st_zero_point(fw_b, ft_b),
            (0.0, 0.0, 0.0, 0.0),
        )
        _assert_bits(
            "zero_point",
            "ab_mini_B",
            "zp",
            _rust.py_colors_compute_ab_zero_point(fw_b, ft_b),
            (0.0, 0.0, 0.0, 0.0),
        )

        fw3 = np.array([4000.0, 4500.0, 5000.0])
        ft3z = np.zeros(3)
        _assert_bits(
            "zero_point",
            "st_zero_filter",
            "zp",
            _rust.py_colors_compute_st_zero_point(fw3, ft3z),
            (0.0, 0.0, 0.0, 0.0),
        )
        _assert_bits(
            "zero_point",
            "ab_zero_filter",
            "zp",
            _rust.py_colors_compute_ab_zero_point(fw3, ft3z),
            (0.0, 0.0, 0.0, 0.0),
        )
        _assert_bits(
            "zero_point",
            "vega_zero_filter",
            "zp",
            _rust.py_colors_compute_vega_zero_point(vw, vf, fw3, ft3z),
            (0.0, 0.0, 0.0, 0.0),
        )
        _assert_bits(
            "zero_point",
            "st_nan_trans",
            "zp",
            _rust.py_colors_compute_st_zero_point(
                fw3, np.array([0.5, _QNAN_POS, 0.5])
            ),
            (_QNAN_POS, 0.0, 0.0, 0.0),
        )
        _assert_bits(
            "zero_point",
            "ab_neg_wave",
            "zp",
            _rust.py_colors_compute_ab_zero_point(
                np.array([-10.0, 4500.0, 5000.0]), np.array([0.5, 1.0, 0.5])
            ),
            (-10.0, 0.0, 0.0, 0.0),
        )
        _assert_bits(
            "zero_point",
            "ab_nan_wave",
            "zp",
            _rust.py_colors_compute_ab_zero_point(
                np.array([_QNAN_POS, 4500.0, 5000.0]),
                np.array([0.5, 1.0, 0.5]),
            ),
            (_QNAN_POS, 0.0, 0.0, 0.0),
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
            (_QNAN_POS, 0.0, 0.0, 0.0),
        )

        w4 = np.array([3500.0, 4200.0, 4800.0, 5500.0])
        f4 = np.array([1.0e-10, 2.0e-10, 1.5e-10, 1.0e-10])
        for label, ww, ff, zp, exp_in in (
            ("pos_mini_B", w4, f4, zp_vega_b, (zp_vega_b, f4[1], 0.0, 0.0)),
            (
                "neg_flux_uncleaned",
                np.array([-100.0, 4200.0, 4800.0, 5500.0]),
                np.array([1.0e-10, -0.5e-10, 2.0e-10, 1.0e-10]),
                zp_vega_b,
                (zp_vega_b, -0.5e-10, -100.0, 0.0),
            ),
            (
                "neg_syn_flux_huge",
                w4,
                -f4,
                zp_vega_b,
                (zp_vega_b, -f4[1], 0.0, 0.0),
            ),
            ("zero_zp_huge", w4, f4, 0.0, (0.0, f4[1], 0.0, 0.0)),
            (
                "neg_zero_zp_huge",
                w4,
                f4,
                _NEG_ZERO,
                (_NEG_ZERO, f4[1], 0.0, 0.0),
            ),
            (
                "nan_flux_huge",
                w4,
                np.array([f4[0], _QNAN_POS, f4[2], f4[3]]),
                zp_vega_b,
                (zp_vega_b, _QNAN_POS, 0.0, 0.0),
            ),
            ("nan_zp_huge", w4, f4, _QNAN_POS, (_QNAN_POS, f4[1], 0.0, 0.0)),
        ):
            _assert_bits(
                "synthetic",
                label,
                "mag",
                _rust.py_colors_calculate_synthetic(ww, ff, fw_b, ft_b, zp),
                exp_in,
            )

        # Built-in grid dimensions via py_colors_builtin_grid
        grid_tuple = _rust.py_colors_builtin_grid()
        _assert_bits(
            "kurucz_cube",
            "dims",
            "nt",
            len(grid_tuple[0]),
            (0.0, 0.0, 0.0, 0.0),
            is_int=True,
        )
        _assert_bits(
            "kurucz_cube",
            "dims",
            "nlam",
            len(grid_tuple[3]),
            (0.0, 0.0, 0.0, 0.0),
            is_int=True,
        )

        # Kurucz2003all Linear/KNN SEDs and eval_colors (solar + gap)
        _, kl = _rust.py_colors_eval_sed(
            5778.0, 4.44, 0.0, constants.RSUN, _D10_ORACLE, "Linear"
        )
        wav_h, kh = _rust.py_colors_eval_sed(
            5778.0, 4.44, 0.0, constants.RSUN, _D10_ORACLE, "Hermite"
        )
        _assert_bits(
            "kurucz_linear",
            "solar",
            "f_first",
            float(kl[0]),
            (5778.0, 4.44, 0.0, float(wav_h[0])),
        )
        _assert_bits(
            "kurucz_linear",
            "solar",
            "f_400",
            float(kl[399]),
            (5778.0, 4.44, 0.0, float(wav_h[399])),
        )
        _assert_bits(
            "kurucz_linear",
            "solar",
            "f_last",
            float(kl[1198]),
            (5778.0, 4.44, 0.0, float(wav_h[1198])),
        )

        _, kk = _rust.py_colors_eval_sed(
            5778.0, 4.44, 0.0, constants.RSUN, _D10_ORACLE, "KNN"
        )
        _assert_bits(
            "kurucz_knn",
            "solar",
            "f_first",
            float(kk[0]),
            (5778.0, 4.44, 0.0, float(wav_h[0])),
        )
        _assert_bits(
            "kurucz_knn",
            "solar",
            "f_400",
            float(kk[399]),
            (5778.0, 4.44, 0.0, float(wav_h[399])),
        )
        _assert_bits(
            "kurucz_knn",
            "solar",
            "f_last",
            float(kk[1198]),
            (5778.0, 4.44, 0.0, float(wav_h[1198])),
        )

        solar_vega = _rust.py_colors_eval_colors(
            5778.0, 4.44, 0.0, constants.RSUN, _D10_ORACLE, "Vega", "Hermite"
        )
        solar_ab = _rust.py_colors_eval_colors(
            5778.0, 4.44, 0.0, constants.RSUN, _D10_ORACLE, "AB", "Hermite"
        )
        solar_st = _rust.py_colors_eval_colors(
            5778.0, 4.44, 0.0, constants.RSUN, _D10_ORACLE, "ST", "Hermite"
        )
        for col_i, col_key in enumerate(("mag_bol", "flux_bol", "interp_rad")):
            _assert_bits(
                "kurucz_bol",
                "solar",
                col_key,
                float(solar_vega[col_i]),
                (5778.0, 4.44, 0.0, constants.RSUN),
            )

        gap_vega = _rust.py_colors_eval_colors(
            20000.0, 2.0, 0.0, constants.RSUN, _D10_ORACLE, "Vega", "Hermite"
        )
        for col_i, col_key in enumerate(("mag_bol", "flux_bol", "interp_rad")):
            _assert_bits(
                "kurucz_incomplete",
                "gap_20k_logg2",
                col_key,
                float(gap_vega[col_i]),
                (20000.0, 2.0, 0.0, constants.RSUN),
            )

        for idx, fname in enumerate(_rust.py_colors_filter_names()):
            fw, ft, vega_zp, _, _ = _rust.py_colors_filter_curve(idx)
            ab_zp = _rust.py_colors_compute_ab_zero_point(fw, ft)
            st_zp = _rust.py_colors_compute_st_zero_point(fw, ft)
            _assert_bits(
                "mesa_zp",
                f"johnson_{fname}",
                "vega_zp",
                vega_zp,
                (0.0, 0.0, 0.0, 0.0),
            )
            _assert_bits(
                "mesa_zp",
                f"johnson_{fname}",
                "ab_zp",
                ab_zp,
                (0.0, 0.0, 0.0, 0.0),
            )
            _assert_bits(
                "mesa_zp",
                f"johnson_{fname}",
                "st_zp",
                st_zp,
                (0.0, 0.0, 0.0, 0.0),
            )
            for sys_key, zp, eval_vec in (
                ("solar_Vega", vega_zp, solar_vega),
                ("solar_AB", ab_zp, solar_ab),
                ("solar_ST", st_zp, solar_st),
            ):
                syn_mag = _rust.py_colors_calculate_synthetic(
                    wav_h, kh, fw, ft, zp
                )
                assert _f64_bits(float(eval_vec[3 + idx])) == _f64_bits(syn_mag)
                _assert_bits(
                    "kurucz_johnson",
                    sys_key,
                    fname,
                    syn_mag,
                    (5778.0, 4.44, 0.0, constants.RSUN),
                )
            _assert_bits(
                "kurucz_incomplete",
                "gap_20k_logg2",
                fname,
                float(gap_vega[3 + idx]),
                (20000.0, 2.0, 0.0, constants.RSUN),
            )

    assert len(consumed) == 103
    _audit_rust_only_coverage(rows, queues, consumed)
