# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared IEEE-754 arithmetic and profile-column helpers for `tests.case_extras`
(`#231`).
"""

from __future__ import annotations

import math
import struct
from typing import Any, cast

from spyres.extras.types import FieldReadable


def require_field(model: FieldReadable, key: str) -> Any:
    """Read ``key`` from ``model``, raising ``KeyError`` if absent.

    Uses subscript access when available (preserving ``dict`` and
    ``PreLoadStarState`` ``KeyError`` semantics) and falls back to
    ``FieldReadable.get`` for read-only field views.
    """
    if hasattr(model, "__getitem__"):
        return cast(Any, model)[key]
    return model.get(key)


def get_field(model: FieldReadable, key: str, default: Any = None) -> Any:
    """Read ``key`` from ``model``, returning ``default`` if absent."""
    if hasattr(model, "__getitem__"):
        try:
            return cast(Any, model)[key]
        except KeyError:
            return default
    try:
        return model.get(key)
    except KeyError:
        return default


def fortran_sum(values: Any) -> float:
    """Sum left to right from 0, as gfortran's `sum` and `dot_product` do in
    MESA's build (`-O2 -ftree-vectorize`, `utils/makefile_header:46, 158`):
    without `-ffast-math` gfortran does not reorder floating-point
    reductions, and the x86_64 baseline has no FMA to contract into.

    Python's builtin `sum` of floats is compensated (Neumaier) since 3.12,
    so it can differ from upstream in the last bit.
    """
    acc = 0.0
    for v in values:
        acc = acc + float(v)
    return acc


def fdiv(num: float, den: float) -> float:
    """Divide in IEEE-754 `float64` without raising `ZeroDivisionError`.

    Args:
        num: Dividend (`float64`).
        den: Divisor (`float64`).

    Returns:
        `num / den`, `nan` for `0.0 / 0.0` or `nan` inputs, or signed `inf`
        when `den == 0.0` and `num != 0.0`, matching compiled Fortran `real(dp)`
        division.
    """
    try:
        return num / den
    except ZeroDivisionError:
        if num == 0.0 or math.isnan(num):
            return math.nan
        return math.copysign(math.inf, num) * math.copysign(1.0, den)


def zbar_div_abar_profile_column(
    state: FieldReadable,
) -> list[tuple[str, list[float]]]:
    """Compute the `zbar_div_abar` profile column `(nz,)` (dimensionless).

    Reproduces `data_for_extra_profile_columns` in:
    - `star/test_suite/wd_acc_small_dm/src/run_star_extras.f90:198-214`
    - `star/test_suite/magnetic_braking/src/run_star_extras.f90:251-267`
    - `star/test_suite/wd_aic/src/run_star_extras.f90:214-230`
    - `star/test_suite/hb_2M/src/run_star_extras.f90:202-218`

    Args:
        state: Star snapshot mapping containing `nz`, `zbar` `(nz,)`, and
            `abar` `(nz,)`.

    Returns:
        Single-element list `[("zbar_div_abar", vals)]` with `vals` of shape
        `(nz,)`.
    """
    nz = int(require_field(state, "nz"))
    zbar = require_field(state, "zbar")
    abar = require_field(state, "abar")
    vals = [fdiv(float(zbar[k]), float(abar[k])) for k in range(nz)]
    return [("zbar_div_abar", vals)]


def unformatted_record(values: Any) -> bytes:
    """Return the body of one gfortran unformatted record of ``values``.

    A ``write(iounit)`` of scalars stores them back to back in little-endian
    order: ``real(dp)`` as 8 bytes, default ``integer`` as 4 bytes and
    default ``logical`` as a 4-byte ``1`` or ``0``. The record markers
    around the body are the photo writer's.

    Args:
        values: The scalars in write order; ``bool`` is a logical, ``int`` an
            integer and ``float`` a ``real(dp)``.

    Returns:
        The record body.

    Raises:
        TypeError: If a value is of another type.
    """
    out = bytearray()
    for v in values:
        if isinstance(v, bool):
            out += struct.pack("<i", 1 if v else 0)
        elif isinstance(v, int):
            out += struct.pack("<i", v)
        elif isinstance(v, float):
            out += struct.pack("<d", v)
        else:
            raise TypeError(f"no unformatted layout for {type(v).__name__}")
    return bytes(out)


def unpack_photo_records(
    context: str,
    records: list[bytes],
    fmt: str | None,
) -> tuple[Any, ...]:
    """Validate and unpack little-endian Fortran unformatted photo records.

    Args:
        context: Case/part label for error messages.
        records: Raw record bodies from `other_photo_write`.
        fmt: Little-endian `struct` format string, or `None` when zero records
            are expected.

    Returns:
        Unpacked scalar tuple, or `()` when `fmt is None`.

    Raises:
        ValueError: If record count or record byte length does not match `fmt`.
    """
    if fmt is None:
        if records:
            raise ValueError(
                f"{context}: expected 0 photo records, got {len(records)}"
            )
        return ()
    if len(records) != 1:
        raise ValueError(
            f"{context}: expected 1 photo record, got {len(records)}"
        )
    rec = records[0]
    expected_size = struct.calcsize(fmt)
    if len(rec) != expected_size:
        raise ValueError(
            f"{context}: expected {expected_size}-byte photo record, "
            f"got {len(rec)} bytes"
        )
    return struct.unpack(fmt, rec)


def fortran_e(val: float, width: int, digits: int) -> str:
    """Format as GNU Fortran `Ew.d` output (`0.ddddE+dd`), `w = width`.

    Digits are the correctly rounded decimal expansion. Zero is written
    unsigned (MESA compiles with `-fno-sign-zero`). Without an `Ee` part an
    exponent of magnitude 100 to 999 is written as `+ddd` with no `E`.
    Non-finite values are `NaN`, `Infinity` or `-Infinity`, right-justified,
    and a value that does not fit is `width` asterisks.
    """
    if math.isnan(val):
        return f"{'NaN':>{width}}"
    if math.isinf(val):
        text = "-Infinity" if val < 0.0 else "Infinity"
        return text.rjust(width) if len(text) <= width else "*" * width
    if val == 0.0:
        body = f"0.{'0' * digits}E+00"
        return f"{body:>{width}}"
    sign = "-" if val < 0.0 else ""
    s = f"{abs(val):.{digits - 1}E}"
    mant, exp_str = s.split("E")
    shifted = f"0.{mant.replace('.', '')[:digits]}"
    exp_i = int(exp_str) + 1
    if abs(exp_i) <= 99:
        exp_text = f"E{exp_i:+03d}"
    elif abs(exp_i) <= 999:
        exp_text = f"{exp_i:+04d}"
    else:
        return "*" * width
    body = f"{sign}{shifted}{exp_text}"
    return body.rjust(width) if len(body) <= width else "*" * width
