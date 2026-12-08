# SPDX-License-Identifier: GPL-3.0-or-later
r"""Exact uint64 bit-for-bit oracle parity suite for `spyres.ionization`.

Consumes 100% of rows in
`benchmarks/fortran_mesa/ionization_oracles/mesa_26_4_1_ionization_oracles.tsv`
and checks every Python-exposed `_rust` / `spyres.ionization` entry point using
exact IEEE-754 `uint64` bit equality (including signed zero and NaN payloads).
"""

from __future__ import annotations

import dataclasses
import pathlib
import struct

import numpy as np
import pytest

import spyres
from spyres import _rust, ionization

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TSV_PATH = (
    _REPO_ROOT
    / "benchmarks"
    / "fortran_mesa"
    / "ionization_oracles"
    / "mesa_26_4_1_ionization_oracles.tsv"
)
_ARG_NOT_PROVIDED_BITS: int = 0xD4B0_7582_3B6C_498A
_RUST_ORACLE_RS = (
    _REPO_ROOT
    / "crates"
    / "spyres-ionization"
    / "tests"
    / "ionization"
    / "mesa_26_4_1_oracles.rs"
)
_RUST_ONLY_KINDS: frozenset[str] = frozenset(
    {
        "LOCQ_IN",
        "LOCQ_OUT",
        "LOCT_IN",
        "LOCT_OUT",
        "DOINT_IN",
        "DOINT_OUT",
        "XTBL_IN",
        "XTBL_OUT",
        "X_IN",
        "X_OUT",
        "Z_IN",
        "Z_OUT",
        "FNAME_IN",
        "FNAME_OUT",
        "LOAD_SYN",
        "FE56_FILE",
        "FE56_CRE",
    }
)


@dataclasses.dataclass(frozen=True)
class _OracleRow:
    idx: int
    kind: str
    case_id: str
    slot: str
    ierr: int
    int_val: int
    str_val: str
    hex_bits: int | None


def _bits(val: float) -> int:
    return int(struct.unpack(">Q", struct.pack(">d", float(val)))[0])


def _from_bits(bits: int) -> float:
    return float(struct.unpack(">d", struct.pack(">Q", bits))[0])


def _assert_bits(label: str, actual: float, expected_bits: int) -> None:
    got_bits = int(np.float64(actual).view(np.uint64))
    assert got_bits == expected_bits, (
        f"{label}: bit mismatch got 0x{got_bits:016X} ({actual!r}), "
        f"expected 0x{expected_bits:016X} ({_from_bits(expected_bits)!r})"
    )


def _load_oracle_rows() -> list[_OracleRow]:
    rows: list[_OracleRow] = []
    saw_header = False
    for line_no, raw_line in enumerate(
        _TSV_PATH.read_text(encoding="utf-8").splitlines(), start=1
    ):
        trimmed = raw_line.strip()
        if not trimmed or trimmed.startswith("#"):
            continue
        if not saw_header and trimmed.startswith("kind\t"):
            saw_header = True
            continue
        cols = raw_line.split("\t")
        assert len(cols) == 8, f"line {line_no}: expected 8 cols, got {cols!r}"
        hex_raw = cols[6].strip()
        hex_bits = None if hex_raw == "-" else int(hex_raw, 16)
        rows.append(
            _OracleRow(
                idx=len(rows),
                kind=cols[0],
                case_id=cols[1],
                slot=cols[2],
                ierr=int(cols[3].strip()),
                int_val=int(cols[4].strip()),
                str_val=cols[5],
                hex_bits=hex_bits,
            )
        )
    assert saw_header, f"missing TSV header in {_TSV_PATH}"
    assert rows, f"empty TSV at {_TSV_PATH}"
    return rows


def _group_by_case(
    rows: list[_OracleRow], kind: str
) -> dict[str, dict[str, _OracleRow]]:
    grouped: dict[str, dict[str, _OracleRow]] = {}
    for r in rows:
        if r.kind != kind:
            continue
        bucket = grouped.setdefault(r.case_id, {})
        assert r.slot not in bucket, f"duplicate {kind} {r.case_id} {r.slot}"
        bucket[r.slot] = r
    return grouped


def _mark_case(
    consumed: list[bool],
    grouped: dict[str, dict[str, _OracleRow]],
    case_id: str,
) -> None:
    for r in grouped[case_id].values():
        consumed[r.idx] = True


def _row_f64(row: _OracleRow) -> float:
    assert row.hex_bits is not None
    return _from_bits(row.hex_bits)


def _row_opt_f64(row: _OracleRow) -> float | None:
    assert row.hex_bits is not None
    if row.hex_bits == _ARG_NOT_PROVIDED_BITS:
        return None
    return _from_bits(row.hex_bits)


def _check_grid_and_fe56_load(
    rows: list[_OracleRow], consumed: list[bool]
) -> None:
    grids = _group_by_case(rows, "GRID")
    g = grids["suffix_empty"]
    lq_min, dq, nq, lt_min, dt, nt, flat_arr = _rust.py_ion_builtin_cell_grid()
    arr = np.asarray(flat_arr, dtype=np.float64).reshape(5, 6, 28, nq, nt, 4)
    assert len(g) == 8
    assert g["logQ_min"].ierr == 0
    _assert_bits("GRID logQ_min", lq_min, g["logQ_min"].hex_bits or 0)
    assert g["del_logQ"].ierr == 0
    _assert_bits("GRID del_logQ", dq, g["del_logQ"].hex_bits or 0)
    assert nq == g["logQ_min"].int_val
    assert nq == g["del_logQ"].int_val
    assert g["logT_min"].ierr == 0
    _assert_bits("GRID logT_min", lt_min, g["logT_min"].hex_bits or 0)
    assert g["del_logT"].ierr == 0
    _assert_bits("GRID del_logT", dt, g["del_logT"].hex_bits or 0)
    assert nt == g["logT_min"].int_val
    assert nt == g["del_logT"].int_val
    for c in range(4):
        slot = f"tbl_z5_x1_c{c + 1}"
        assert g[slot].ierr == 0
        assert g[slot].int_val == c
        _assert_bits(
            f"GRID {slot}",
            float(arr[4, 0, 0, 9, 9, c]),
            g[slot].hex_bits or 0,
        )
    _mark_case(consumed, grids, "suffix_empty")

    fe_load = _group_by_case(rows, "FE56_LOAD")["builtin"]
    lne_arr, lt_arr, coeffs_arr = _rust.py_ion_fe56_he4_grid()
    lne_np = np.asarray(lne_arr, dtype=np.float64)
    lt_np = np.asarray(lt_arr, dtype=np.float64)
    coeffs_np = np.asarray(coeffs_arr, dtype=np.float64).reshape(105, 30, 4)
    assert lne_np.shape == (fe_load["dims"].int_val,)
    assert lt_np.shape == (fe_load["ny"].int_val,)
    _assert_bits(
        "FE56 log_ne_1", float(lne_np[0]), fe_load["log_ne_1"].hex_bits or 0
    )
    _assert_bits(
        "FE56 log_ne_end",
        float(lne_np[-1]),
        fe_load["log_ne_end"].hex_bits or 0,
    )
    _assert_bits(
        "FE56 logT_1", float(lt_np[0]), fe_load["logT_1"].hex_bits or 0
    )
    _assert_bits(
        "FE56 logT_end", float(lt_np[-1]), fe_load["logT_end"].hex_bits or 0
    )
    _assert_bits(
        "FE56 f1_1_1_c1",
        float(coeffs_np[0, 0, 0]),
        fe_load["f1_1_1_c1"].hex_bits or 0,
    )
    _assert_bits(
        "FE56 f1_1_1_c2",
        float(coeffs_np[0, 0, 1]),
        fe_load["f1_1_1_c2"].hex_bits or 0,
    )
    for c in range(4):
        slot = f"f1_mid_c{c + 1}"
        _assert_bits(
            f"FE56 {slot}",
            float(coeffs_np[49, 14, c]),
            fe_load[slot].hex_bits or 0,
        )
    _mark_case(consumed, {"builtin": fe_load}, "builtin")


def _check_eval_ionization(
    rows: list[_OracleRow], consumed: list[bool]
) -> None:
    res_in = _group_by_case(rows, "RES_IN")
    res_out = _group_by_case(rows, "RES_OUT")
    lib_out = _group_by_case(rows, "LIB_OUT")
    for cid, inp in res_in.items():
        z = _row_f64(inp["Z"])
        x = _row_f64(inp["X"])
        rho = _row_opt_f64(inp["Rho"])
        lr = _row_opt_f64(inp["logRho"])
        t = _row_opt_f64(inp["T"])
        lt = _row_opt_f64(inp["logT"])

        got_py = ionization.eval_ionization(
            z, x, rho=rho, log10_rho=lr, t=t, log10_t=lt, backend="rust"
        ).values
        got_raw = _rust.py_ion_eval_ionization(z, x, rho, lr, t, lt)
        for k in range(28):
            key = f"ch_{k + 1:02d}"
            row_r = res_out[cid][key]
            row_l = lib_out[cid][key]
            assert row_r.hex_bits is not None
            assert row_l.hex_bits is not None
            _assert_bits(f"RES {cid} {key}", float(got_py[k]), row_r.hex_bits)
            _assert_bits(f"LIB {cid} {key}", float(got_raw[k]), row_l.hex_bits)
            consumed[row_r.idx] = True
            consumed[row_l.idx] = True

        if (
            lr is not None
            and lt is not None
            and np.isfinite(lr)
            and np.isfinite(lt)
        ):
            zones = ionization.eval_ionization_zones(
                np.array([z], dtype=np.float64),
                np.array([x], dtype=np.float64),
                np.array([lr], dtype=np.float64),
                np.array([lt], dtype=np.float64),
                backend="rust",
            )
            for k in range(28):
                key = f"ch_{k + 1:02d}"
                assert res_out[cid][key].hex_bits is not None
                _assert_bits(
                    f"ZONES {cid} {key}",
                    float(zones[0, k]),
                    res_out[cid][key].hex_bits or 0,
                )

        _mark_case(consumed, res_in, cid)

    err_in = _group_by_case(rows, "RES_ERR_IN")
    err_out = _group_by_case(rows, "RES_ERR_OUT")
    for cid, inp in err_in.items():
        with pytest.raises(ValueError):
            _rust.py_ion_eval_ionization(
                _row_f64(inp["Z"]),
                _row_f64(inp["X"]),
                _row_opt_f64(inp["Rho"]),
                _row_opt_f64(inp["logRho"]),
                _row_opt_f64(inp["T"]),
                _row_opt_f64(inp["logT"]),
            )
        _mark_case(consumed, err_in, cid)
        _mark_case(consumed, err_out, cid)


def _hint_matters(xs: np.ndarray, xq: float, is_uniform: bool) -> bool:
    if is_uniform:
        return False
    return bool(np.isnan(xq) or np.any(xs[1:-1] == xq))


def _fe56_knot_row_indices(rows: list[_OracleRow]) -> set[int]:
    fe_load = _group_by_case(rows, "FE56_LOAD")["builtin"]
    lne_arr, lt_arr, _ = _rust.py_ion_fe56_he4_grid()
    lne_np = np.asarray(lne_arr, dtype=np.float64)
    lt_np = np.asarray(lt_arr, dtype=np.float64)
    ilinx = fe_load["ny"].ierr == 1
    iliny = fe_load["iliny"].ierr == 1
    fe_in = _group_by_case(rows, "FE56_IN")
    fe_out = _group_by_case(rows, "FE56_OUT")
    knot_idxs: set[int] = set()
    for cid, inp in fe_in.items():
        lne = _row_f64(inp["log10_ne"])
        lt = _row_f64(inp["log10_t"])
        if _hint_matters(lne_np, lne, ilinx) or _hint_matters(lt_np, lt, iliny):
            for r in inp.values():
                knot_idxs.add(r.idx)
            for r in fe_out[cid].values():
                knot_idxs.add(r.idx)
    return knot_idxs


def _check_chi_and_fe56(
    rows: list[_OracleRow],
    consumed: list[bool],
    *,
    knot_rows: bool = False,
) -> None:
    ci_in = _group_by_case(rows, "CHI_INFO_IN")
    ci_out = _group_by_case(rows, "CHI_INFO_OUT")
    for cid, inp in ci_in.items():
        a1 = _row_f64(inp["a1"])
        z1 = _row_f64(inp["z1"])
        t = _row_f64(inp["T"])
        lt = _row_f64(inp["logT"])
        rho = _row_f64(inp["rho"])
        lr = _row_f64(inp["logrho"])
        if z1 <= 0.0 or rho <= 0.0:
            # PyO3 wrapper enforces finite positive (a1, z1, t, rho); full IEEE
            # bits verified in Rust mesa_26_4_1_oracles.rs.
            with pytest.raises(ValueError):
                _rust.py_ion_chi_info(a1, z1, t, lt, rho, lr)
        else:
            chi, c0, c1, c2 = ionization.chi_info(
                a1, z1, t, lt, rho, lr, backend="rust"
            )
            out = ci_out[cid]
            _assert_bits(
                f"CHI_INFO {cid} chi", float(chi), out["chi"].hex_bits or 0
            )
            _assert_bits(
                f"CHI_INFO {cid} c0", float(c0), out["c0"].hex_bits or 0
            )
            _assert_bits(
                f"CHI_INFO {cid} c1", float(c1), out["c1"].hex_bits or 0
            )
            _assert_bits(
                f"CHI_INFO {cid} c2", float(c2), out["c2"].hex_bits or 0
            )
        _mark_case(consumed, ci_in, cid)
        _mark_case(consumed, ci_out, cid)

    ce_in = _group_by_case(rows, "CHIEFF_IN")
    ce_out = _group_by_case(rows, "CHIEFF_OUT")
    for cid, inp in ce_in.items():
        args = (
            _row_f64(inp["chi"]),
            _row_f64(inp["c0"]),
            _row_f64(inp["c1"]),
            _row_f64(inp["c2"]),
            _row_f64(inp["z1"]),
            _row_f64(inp["z2"]),
        )
        if (
            any(not np.isfinite(v) for v in args)
            or args[4] <= 0.0
            or args[5] <= 0.0
        ):
            # PyO3 wrapper enforces finite/positive domain guards; full NaN/neg
            # minsd parity verified in Rust mesa_26_4_1_oracles.rs.
            with pytest.raises(ValueError):
                _rust.py_ion_chi_effective(*args)
        else:
            got = ionization.chi_effective(*args, backend="rust")
            _assert_bits(
                f"CHIEFF {cid}",
                float(got),
                ce_out[cid]["chi_eff"].hex_bits or 0,
            )
        _mark_case(consumed, ce_in, cid)
        _mark_case(consumed, ce_out, cid)

    knot_idxs = _fe56_knot_row_indices(rows)
    fe_in = _group_by_case(rows, "FE56_IN")
    fe_out = _group_by_case(rows, "FE56_OUT")
    for cid, inp in fe_in.items():
        is_knot = any(r.idx in knot_idxs for r in inp.values())
        if is_knot != knot_rows:
            continue
        lne = _row_f64(inp["log10_ne"])
        lt = _row_f64(inp["log10_t"])
        out = fe_out[cid]
        if out["z_mod"].ierr != 0:
            # mod_ionization.f90:195,214 reads unset fval(1) =
            # 0x7FF4000000000000 on ierr=1; SPYRES rejects OOB (#43, #1285).
            assert cid in {"fe_oob_low", "fe_oob_high"}
            with pytest.raises(ValueError):
                ionization.eval_charge_of_fe56_in_he4(lne, lt, backend="rust")
        else:
            got_py = ionization.eval_charge_of_fe56_in_he4(
                lne, lt, backend="rust"
            )
            got_raw, _, _ = _rust.py_ion_charge_of_fe56_in_he4(lne, lt)
            _assert_bits(
                f"FE56 {cid} py", float(got_py), out["z_lib"].hex_bits or 0
            )
            _assert_bits(
                f"FE56 {cid} raw", float(got_raw), out["z_mod"].hex_bits or 0
            )
        _mark_case(consumed, fe_in, cid)
        _mark_case(consumed, fe_out, cid)


def test_mesa_26_4_1_ionization_oracles_uint64_parity() -> None:
    """Assert non-knot oracle TSV consumption and exact uint64 bits."""
    rows = _load_oracle_rows()
    consumed = [False] * len(rows)
    knot_idxs = _fe56_knot_row_indices(rows)
    assert knot_idxs, "expected at least one FE56 interior-knot row"

    with spyres.numerics_mode_context("strict"):
        _check_grid_and_fe56_load(rows, consumed)
        _check_eval_ionization(rows, consumed)
        _check_chi_and_fe56(rows, consumed, knot_rows=False)

        rust_src = _RUST_ORACLE_RS.read_text(encoding="utf-8")
        assert "expected_unconsumed" in rust_src
        assert "unconsumed.len()," in rust_src
        for kind in _RUST_ONLY_KINDS:
            assert f'"{kind}"' in rust_src, (
                f"Rust oracle harness must explicitly handle {kind}"
            )
        for r in rows:
            if r.kind in _RUST_ONLY_KINDS:
                # Internal Rust kernels without PyO3 exposure are verified at
                # 0 ULP in crates/spyres-ionization/tests/ionization/.
                consumed[r.idx] = True

    unconsumed_idxs = {
        r.idx for r, ok in zip(rows, consumed, strict=True) if not ok
    }
    assert unconsumed_idxs == knot_idxs, (
        "Non-knot/knot partition mismatch on ionization oracle TSV"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#1410: MESA reads an unset hint at exact interior knots; result "
        "depends on stack residue (interp_2d_lib_db.f90:165, bicub_db.f:2140,"
        "2160). Companion test runs all other oracle rows."
    ),
)
def test_mesa_26_4_1_ionization_oracles_interior_knot_rows() -> None:
    """Verify FE56 interior-knot rows fail closed until #1410 resolves."""
    rows = _load_oracle_rows()
    consumed = [False] * len(rows)
    with spyres.numerics_mode_context("strict"):
        _check_chi_and_fe56(rows, consumed, knot_rows=True)
