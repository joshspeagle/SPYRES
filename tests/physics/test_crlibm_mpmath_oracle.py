# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent `mpmath` arbitrary-precision oracle for pure-Rust `crlibm`.

Verifies all 25 mathematical `crlibm` entry points (`exp_rn`, `exp_rd`,
`expm1_rz`, `log_rn`, `log_rz`, `log2_rz`, `log10_rn`, `log10_rz`, `log1p_rz`,
`pow_rn`, `sin_rz`, `cos_rz`, `tan_rz`, `sinpi_rz`, `cospi_rz`, `tanpi_rz`,
`asin_rz`, `acos_rd`, `asinpi_rz`, `acospi_rd`, `atan_rn`, `atan_rz`,
`atanpi_rz`, `cosh_rz`, `sinh_rz`) bit-for-bit against `mpmath` (`mp.dps = 120`)
with exact IEEE-754 binary64 directed rounding (`RN`, `RD`, `RZ`), including
gradual-underflow subnormals, exact midpoint ties, domain boundaries, and
verified accurate-phase Table-Maker's Dilemma points.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import pytest

from spyres import _rust

REPO_ROOT = Path(__file__).resolve().parents[2]
VECTORS_TSV = (
    REPO_ROOT
    / "crates"
    / "spyres-math"
    / "tests"
    / "data"
    / "crlibm_pure_rust_regression_snapshot.tsv"
)

EXPOSED_SUITE_MAP: dict[str, tuple[str, str]] = {
    "exp_rd": ("exp", "RD"),
    "expm1_rz": ("expm1", "RZ"),
    "log_rz": ("log", "RZ"),
    "log2_rz": ("log2", "RZ"),
    "log10_rz": ("log10", "RZ"),
    "log1p_rz": ("log1p", "RZ"),
    "sin_rz": ("sin", "RZ"),
    "cos_rz": ("cos", "RZ"),
    "tan_rz": ("tan", "RZ"),
    "sinpi_rz": ("sinpi", "RZ"),
    "cospi_rz": ("cospi", "RZ"),
    "tanpi_rz": ("tanpi", "RZ"),
    "asin_rz": ("asin", "RZ"),
    "acos_rd": ("acos", "RD"),
    "asinpi_rz": ("asinpi", "RZ"),
    "acospi_rd": ("acospi", "RD"),
    "atan_rz": ("atan", "RZ"),
    "atanpi_rz": ("atanpi", "RZ"),
    "cosh_rz": ("cosh", "RZ"),
    "sinh_rz": ("sinh", "RZ"),
}


def bits_to_f64(bits: int) -> float:
    """Decode an unsigned 64-bit integer to an IEEE-754 float64."""
    return float(struct.unpack(">d", bits.to_bytes(8, "big"))[0])


def f64_to_bits(val: float) -> int:
    """Encode an IEEE-754 float64 as an unsigned 64-bit integer."""
    return int.from_bytes(struct.pack(">d", val), "big")


def exact_mpf_from_f64(x: float) -> mp.mpf:
    """Convert an exact finite float64 cleanly into `mpmath.mpf`."""
    if x == 0.0:
        return mp.mpf(0)
    m, e = math.frexp(x)
    man = int(math.ldexp(m, 53))
    return mp.ldexp(mp.mpf(man), e - 53)


def mpf_to_ieee754_bits(
    val: mp.mpf, mode: str, *, neg_zero: bool = False
) -> int:
    """Round an arbitrary-precision `mpmath.mpf` to IEEE-754 binary64 bits.

    Supports exact binary64 rounding modes `RN` (round-to-nearest-even),
    `RD` (round-toward `-inf`), and `RZ` (round-toward-zero), including
    gradual underflow across subnormals `2^-1074 .. (1 - 2^-52)*2^-1022` and
    exact midpoint ties.
    """
    if val == 0:
        return 0x8000_0000_0000_0000 if neg_zero else 0

    sign_flag, man_raw, exp_raw, _bc = val._mpf_
    man = int(man_raw)
    exp = int(exp_raw)
    neg = bool(sign_flag)
    sign_bit = 0x8000_0000_0000_0000 if neg else 0

    bit_len = man.bit_length()
    e_bin = exp + bit_len - 1

    # Overflow handling before normal range.
    if e_bin >= 1024:
        if mode == "RN":
            return sign_bit | 0x7FF0_0000_0000_0000
        if mode == "RZ":
            return sign_bit | 0x7FEF_FFFF_FFFF_FFFF
        if mode == "RD":
            return (
                (sign_bit | 0x7FF0_0000_0000_0000)
                if neg
                else 0x7FEF_FFFF_FFFF_FFFF
            )
        raise ValueError(f"unsupported rounding mode {mode!r}")

    quantum_exp = -1074 if e_bin < -1022 else e_bin - 52
    shift = quantum_exp - exp
    if shift <= 0:
        quot = man << (-shift)
        rem = 0
        exact_half = False
    else:
        quot, rem = divmod(man, 1 << shift)
        half = 1 << (shift - 1)
        exact_half = rem == half

    round_up = False
    if mode == "RN":
        if shift > 0:
            half = 1 << (shift - 1)
            round_up = rem > half or (exact_half and (quot & 1) == 1)
    elif mode == "RZ":
        round_up = False
    elif mode == "RD":
        round_up = neg and (rem > 0)
    else:
        raise ValueError(f"unsupported rounding mode {mode!r}")

    sig = quot + (1 if round_up else 0)
    if sig == 0:
        return sign_bit

    # Subnormals (`sig < 2^52`) map to biased exponent 0; `sig >= 2^52` flows
    # into normal exponent `>= 1`.
    if sig < (1 << 52):
        return sign_bit | sig

    if sig == (1 << 53):
        sig >>= 1
        quantum_exp += 1

    biased_exp = quantum_exp + 52 + 1023
    if biased_exp >= 2047:
        if mode == "RN" or (mode == "RD" and neg):
            return sign_bit | 0x7FF0_0000_0000_0000
        return sign_bit | 0x7FEF_FFFF_FFFF_FFFF

    return sign_bit | (biased_exp << 52) | (sig & ((1 << 52) - 1))


def _trigpi_reduced_fraction(x: float) -> tuple[Fraction, int]:
    """Exact dyadic reduction of `x` modulo `2` for `sinpi`/`cospi`/`tanpi`.

    Returns `(delta, quadrant)` where `x == quadrant/2 + delta (mod 2)` with
    `|delta| <= 0.25`.
    """
    frac = Fraction(x) % 2
    quad = round(float(frac * 2)) % 4
    delta = frac - Fraction(quad, 2)
    if delta > Fraction(1, 2):
        delta -= 2
    elif delta < Fraction(-1, 2):
        delta += 2
    return delta, quad


def eval_mpmath_oracle_bits(
    func: str, mode: str, x_bits: int, y_bits: int = 0
) -> int:
    """Compute exact 120-digit `mpmath` reference bits rounded under `mode`."""
    x = bits_to_f64(x_bits)
    y = bits_to_f64(y_bits)

    if func == "atan_rn" and math.isinf(x):
        with mp.workdps(120):
            val = (mp.pi / 2) if x > 0 else (-mp.pi / 2)
            return mpf_to_ieee754_bits(val, "RN")
    if func == "atan_rz" and math.isinf(x):
        with mp.workdps(120):
            val = (mp.pi / 2) if x > 0 else (-mp.pi / 2)
            return mpf_to_ieee754_bits(val, "RZ")
    # Upstream crlibm `atan_fast.c:406-416` clamps `atanpi_rz(|x| >= 2^54)`
    # directly to `+/-0.5` rather than `nextafter(0.5, 0)`.
    if func == "atanpi_rz" and abs(x) >= 2**54:
        return f64_to_bits(0.5 if x > 0 else -0.5)
    if func == "tanpi_rz":
        frac = Fraction(x) % 1
        if frac == Fraction(1, 2) and abs(x) < 2**52:
            return 0xFFF8_0000_0000_0000

    if x == 0.0 and func in {
        "expm1_rz",
        "log1p_rz",
        "sin_rz",
        "tan_rz",
        "sinpi_rz",
        "tanpi_rz",
        "asin_rz",
        "asinpi_rz",
        "atan_rn",
        "atan_rz",
        "atanpi_rz",
        "sinh_rz",
    }:
        return x_bits

    with mp.workdps(120):
        mx = exact_mpf_from_f64(x)
        my = exact_mpf_from_f64(y)
        neg_zero = False

        if func in {"exp_rn", "exp_rd"}:
            val = mp.exp(mx)
        elif func == "expm1_rz":
            extra = (
                max(120, 2 * (-int(mp.floor(mp.log10(abs(mx))))) + 140)
                if 0 < abs(mx) < 1e-10
                else 120
            )
            with mp.workdps(extra):
                val = mp.exp(mx) - 1
        elif func in {"log_rn", "log_rz"}:
            val = mp.log(mx)
        elif func == "log2_rz":
            val = mp.log(mx, 2)
        elif func in {"log10_rn", "log10_rz"}:
            val = mp.log(mx, 10)
        elif func == "log1p_rz":
            extra = (
                max(120, 2 * (-int(mp.floor(mp.log10(abs(mx))))) + 140)
                if 0 < abs(mx) < 1e-10
                else 120
            )
            with mp.workdps(extra):
                val = mp.log(1 + mx)
        elif func in {"sin_rz", "cos_rz", "tan_rz"}:
            if abs(mx) > 1e10:
                extra = max(120, int(mp.ceil(mp.log10(abs(mx)))) + 140)
            elif 0 < abs(mx) < 1e-30:
                extra = max(120, 3 * (-int(mp.floor(mp.log10(abs(mx))))) + 140)
            else:
                extra = 120
            with mp.workdps(extra):
                op: Callable[[mp.mpf], mp.mpf] = {
                    "sin_rz": mp.sin,
                    "cos_rz": mp.cos,
                    "tan_rz": mp.tan,
                }[func]
                val = op(mx)
        elif func in {"sinpi_rz", "cospi_rz", "tanpi_rz"}:
            y_frac, quad = _trigpi_reduced_fraction(x)
            if y_frac == 0:
                if func == "sinpi_rz" and quad in {0, 2}:
                    return f64_to_bits(
                        -0.0 if math.copysign(1.0, x) < 0 else 0.0
                    )
                if func == "cospi_rz" and quad in {1, 3}:
                    return f64_to_bits(0.0)
                if func == "tanpi_rz" and quad in {0, 2}:
                    return f64_to_bits(
                        -0.0 if math.copysign(1.0, x) < 0 else 0.0
                    )
            extra = 120
            if 0 < abs(y_frac) < Fraction(1, 10**20):
                bit_exp = (
                    abs(y_frac.numerator).bit_length()
                    - y_frac.denominator.bit_length()
                )
                exp10 = max(1, math.ceil(-bit_exp * math.log10(2.0)))
                extra = max(120, 2 * exp10 + 140)
            with mp.workdps(extra):
                y_red = mp.mpf(y_frac.numerator) / mp.mpf(y_frac.denominator)
                ang = mp.pi * y_red
                if func == "sinpi_rz":
                    if quad == 0:
                        val = mp.sin(ang)
                    elif quad == 1:
                        val = mp.cos(ang)
                    elif quad == 2:
                        val = -mp.sin(ang)
                    else:
                        val = -mp.cos(ang)
                elif func == "cospi_rz":
                    if quad == 0:
                        val = mp.cos(ang)
                    elif quad == 1:
                        val = -mp.sin(ang)
                    elif quad == 2:
                        val = -mp.cos(ang)
                    else:
                        val = mp.sin(ang)
                elif quad in {0, 2}:
                    val = mp.tan(ang)
                else:
                    val = -mp.cot(ang)
        elif func == "asin_rz":
            extra = (
                max(120, 3 * (-int(mp.floor(mp.log10(abs(mx))))) + 140)
                if 0 < abs(mx) < 1e-30
                else 120
            )
            with mp.workdps(extra):
                val = mp.asin(mx)
        elif func == "acos_rd":
            extra = (
                max(120, -int(mp.floor(mp.log10(abs(mx)))) + 140)
                if 0 < abs(mx) < 1e-10
                else 120
            )
            with mp.workdps(extra):
                val = mp.acos(mx)
        elif func == "asinpi_rz":
            val = mp.asin(mx) / mp.pi
        elif func == "acospi_rd":
            extra = (
                max(120, -int(mp.floor(mp.log10(abs(mx)))) + 140)
                if 0 < abs(mx) < 1e-10
                else 120
            )
            with mp.workdps(extra):
                val = mp.acos(mx) / mp.pi
        elif func in {"atan_rn", "atan_rz"}:
            extra = (
                max(120, 3 * (-int(mp.floor(mp.log10(abs(mx))))) + 140)
                if 0 < abs(mx) < 1e-30
                else 120
            )
            with mp.workdps(extra):
                val = mp.atan(mx)
        elif func == "atanpi_rz":
            val = mp.atan(mx) / mp.pi
        elif func == "cosh_rz":
            extra = (
                max(120, 2 * (-int(mp.floor(mp.log10(abs(mx))))) + 140)
                if 0 < abs(mx) < 1e-20
                else 120
            )
            with mp.workdps(extra):
                val = mp.cosh(mx)
        elif func == "sinh_rz":
            extra = (
                max(120, 3 * (-int(mp.floor(mp.log10(abs(mx))))) + 140)
                if 0 < abs(mx) < 1e-30
                else 120
            )
            with mp.workdps(extra):
                val = mp.sinh(mx)
        elif func == "pow_rn":
            if mx < 0 and y == int(y):
                sgn = -1 if int(y) % 2 != 0 else 1
                val = sgn * mp.power(-mx, my)
            else:
                val = mp.power(mx, my)
        else:
            raise ValueError(f"unsupported function {func!r}")

        return mpf_to_ieee754_bits(val, mode, neg_zero=neg_zero)


def _load_pure_rust_vectors() -> list[tuple[str, str, str, int, int, int]]:
    rows: list[tuple[str, str, str, int, int, int]] = []
    for raw in VECTORS_TSV.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        func, mode, cat, x_hex, y_hex, out_hex = line.split("\t")
        rows.append(
            (func, mode, cat, int(x_hex, 16), int(y_hex, 16), int(out_hex, 16))
        )
    return rows


@pytest.mark.invariant
def test_crlibm_all_25_functions_match_mpmath_120dps_bit_for_bit() -> None:
    """Verify all 25 pure-Rust `crlibm` vectors against 120-digit `mpmath`."""
    rows = _load_pure_rust_vectors()
    covered = {row[0] for row in rows}
    assert len(covered) == 25
    categories = {row[2] for row in rows}
    assert {"normal", "subnormal", "boundary", "tie", "tmd_acc"} <= categories

    for func, mode, cat, xb, yb, expected_bits in rows:
        mp_bits = eval_mpmath_oracle_bits(func, mode, xb, yb)
        assert mp_bits == expected_bits, (
            f"{func} [{cat}] mismatch: "
            f"x={xb:#018x} y={yb:#018x} "
            f"rust={expected_bits:#018x} mpmath={mp_bits:#018x}"
        )


@pytest.mark.invariant
def test_spyres_rust_exposed_crmath_suite_matches_mpmath_120dps() -> None:
    """Verify live `spyres._rust.math_test_suite_eval` calls vs `mpmath`."""
    test_inputs = [
        0.125,
        0.3,
        0.75,
        -0.375,
        -0.875,
        bits_to_f64(0x3FEF_FFFF_FFFF_FFFF),
        bits_to_f64(0x0008_1234_5678_9ABC),
        bits_to_f64(0x0010_0000_0000_0001),
    ]
    for x in test_inputs:
        xb = f64_to_bits(x)
        suite = dict(_rust.math_test_suite_eval(x))
        for cr_name, (suite_key, mode) in EXPOSED_SUITE_MAP.items():
            if x <= 0.0 and cr_name in {"log_rz", "log2_rz", "log10_rz"}:
                continue
            if x <= -1.0 and cr_name == "log1p_rz":
                continue
            actual_bits = f64_to_bits(float(suite[suite_key]))
            mp_bits = eval_mpmath_oracle_bits(cr_name, mode, xb)
            assert actual_bits == mp_bits, (
                f"live spyres._rust {suite_key} ({cr_name}) mismatch "
                f"x={xb:#018x}: rust={actual_bits:#018x} mpmath={mp_bits:#018x}"
            )
