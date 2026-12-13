# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared IEEE-754 hex codecs, ULP distance, and TSV row helpers for probes."""

from __future__ import annotations

import csv
import math
import pathlib
import struct
from collections.abc import Callable, Sequence

# Tuple: (expected_outputs, checked, zero_ulp_values, max_ulp, note).
ProbeOutcome = tuple[int, int, int, int, str]


ProbeFn = Callable[[pathlib.Path], ProbeOutcome]


def float64_to_raw_hex(value: float) -> str:
    """Encode IEEE-754 double ``value`` as lowercase ``0x`` + 16 hex digits."""
    return "0x" + struct.pack(">d", float(value)).hex()


def raw_hex_to_float64(raw_bits_hex: str) -> float:
    """Decode ``0x<16-hex-digits>`` IEEE-754 big-endian bit pattern."""
    cleaned = raw_bits_hex.strip().lower().removeprefix("0x")
    if len(cleaned) != 16:
        raise ValueError(f"Expected 64-bit hex string, got {raw_bits_hex!r}")
    return float(struct.unpack(">d", bytes.fromhex(cleaned))[0])


def _to_signed_magnitude_bits(bits: int, sign_shift: int) -> int:
    """Convert unsigned IEEE-754 bit pattern to signed magnitude."""
    sign_bit = 1 << sign_shift
    if bits & sign_bit:
        return -(bits ^ sign_bit)
    return bits


def _to_signed_magnitude(bits: int) -> int:
    """Convert IEEE-754 unsigned 64-bit representation to signed magnitude."""
    return _to_signed_magnitude_bits(bits, 63)


def _ulp_distance_ieee(
    act_bits: int,
    ref_bits: int,
    *,
    sign_shift: int,
    exp_mask: int,
    frac_mask: int,
    is_nan: bool,
) -> int:
    """Return 0 only for bit-identical IEEE-754 patterns, else >= 1 ULP."""
    if act_bits == ref_bits:
        return 0
    act_is_nan = (act_bits & exp_mask) == exp_mask and (act_bits & frac_mask)
    ref_is_nan = (ref_bits & exp_mask) == exp_mask and (ref_bits & frac_mask)
    if act_is_nan or ref_is_nan or is_nan:
        return 1 << sign_shift
    dist = abs(
        _to_signed_magnitude_bits(act_bits, sign_shift)
        - _to_signed_magnitude_bits(ref_bits, sign_shift)
    )
    return max(1, dist)


def ulp_distance(actual: float, ref_raw_bits_hex: str) -> int:
    """Compute exact IEEE-754 64-bit ULP distance between ``actual`` and hex."""
    val = float(actual)
    ref_bits = int(ref_raw_bits_hex.strip(), 16)
    act_bits = struct.unpack(">Q", struct.pack(">d", val))[0]
    return _ulp_distance_ieee(
        act_bits,
        ref_bits,
        sign_shift=63,
        exp_mask=0x7FF0_0000_0000_0000,
        frac_mask=0x000F_FFFF_FFFF_FFFF,
        is_nan=math.isnan(val),
    )


def ulp_distance_f32(actual: float, ref_raw_bits_hex: str) -> int:
    """Compute IEEE-754 32-bit ULP distance between ``actual`` and hex."""
    raw = ref_raw_bits_hex.strip()
    digits = raw[2:] if raw.lower().startswith("0x") else raw
    if len(digits) != 8:
        raise ValueError(
            "Expected 8-hex-digit IEEE-754 binary32 literal, "
            f"got {ref_raw_bits_hex!r}"
        )
    ref_bits = int(digits, 16)
    val = float(actual)
    act_bits = struct.unpack(">I", struct.pack(">f", val))[0]
    return _ulp_distance_ieee(
        act_bits,
        ref_bits,
        sign_shift=31,
        exp_mask=0x7F80_0000,
        frac_mask=0x007F_FFFF,
        is_nan=math.isnan(val),
    )


def load_tsv_rows(hex_root: pathlib.Path, module: str) -> list[dict[str, str]]:
    """Read ``<module>/exact_tested_values.tsv`` rows cleanly."""
    tsv_path = hex_root / module / "exact_tested_values.tsv"
    with tsv_path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _summarize_ulps(ulps: Sequence[int]) -> tuple[int, int, int]:
    """Return ``(checked, zero_ulp_count, max_ulp)`` from an ULP sequence."""
    if not ulps:
        return (0, 0, 0)
    return (len(ulps), sum(1 for u in ulps if u == 0), max(ulps))


def compare_hex_suite(
    hex_root: pathlib.Path,
    module: str,
    actual: Sequence[float],
    note: str,
) -> ProbeOutcome:
    """Compare ``actual`` values against ``exact_tested_values.tsv``."""
    rows = load_tsv_rows(hex_root, module)
    if len(actual) != len(rows):
        raise ValueError(
            f"{module}: expected {len(rows)} TSV rows, got {len(actual)} values"
        )
    ulps = [
        ulp_distance_f32(val, row["raw_bits_hex"])
        if row.get("kind") == "f32"
        else ulp_distance(val, row["raw_bits_hex"])
        for val, row in zip(actual, rows, strict=True)
    ]
    checked, zeros, max_u = _summarize_ulps(ulps)
    return (len(rows), checked, zeros, max_u, note)


def _require_chem_id(name: str) -> int:
    from spyres import _rust

    cid = _rust.py_chem_get_nuclide_index(name)
    if cid is None:
        raise KeyError(f"nuclide {name!r} missing from built-in catalog")
    return int(cid)
