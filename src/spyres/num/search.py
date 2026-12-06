# SPDX-License-Identifier: GPL-3.0-or-later
"""Compensated summation, binary search, and quadratic interpolation (``num``).

Ports utility solvers from upstream MESA ``num/public/num_lib.f90`` into
``float64`` NumPy/Python, including Knuth ``two_sum``, Neumaier compensated
summation, monotonic ``binary_search``, permutation index sorting
``qsort_index``, ``find0``, ``find0_quadratic``, and ``find_max_quadratic``.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable

import numpy as np
import numpy.typing as npt


def two_sum(a: float, b: float) -> tuple[float, float]:
    """Computes the exact Knuth 2Sum transformation ``(sum, error)``.

    Args:
        a: First scalar summand (dimensionless).
        b: Second scalar summand (dimensionless).

    Returns:
        Tuple ``(s, e)`` such that ``s + e == a + b`` in exact real arithmetic.
    """
    s = float(a + b)
    v = float(s - a)
    e = float((a - (s - v)) + (b - v))
    return s, e


def neumaier_sum(values: npt.ArrayLike) -> float:
    """Evaluates the Neumaier compensated sum of a 1D array in ``float64``.

    Args:
        values: 1D sequence of shape ``(N,)`` (dimensionless).

    Returns:
        Compensated scalar sum in ``float64``.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    total = 0.0
    comp = 0.0
    for x_val in arr:
        x = float(x_val)
        t = total + x
        if abs(total) >= abs(x):
            comp += (total - t) + x
        else:
            comp += (x - t) + total
        total = t
    return float(total + comp)


def _binary_search_1based_impl(
    arr: npt.NDArray[np.float64],
    val: float,
    hint: int,
    le: Callable[[float, float], bool],
    lt: Callable[[float, float], bool],
) -> int:
    """Runs one directional branch matching ``num_binary_search.dek``."""
    n = int(arr.size)
    v0 = float(arr[0])
    vn = float(arr[n - 1])
    if lt(val, v0):
        return 0
    if val == v0:
        return 1
    if le(vn, val):
        return n
    if 0 < hint < n:
        if le(float(arr[hint - 1]), val) and lt(val, float(arr[hint])):
            return hint
    first = 1
    last = n - 1
    loc = -1
    while first <= last:
        mid = (first + last) // 2
        if le(float(arr[mid - 1]), val):
            if lt(val, float(arr[mid])):
                loc = mid
                break
            first = mid + 1
        else:
            last = mid - 1
    return loc


def binary_search_1based(vec: npt.ArrayLike, val: float, hint: int = 0) -> int:
    """1-based monotonic search matching MESA ``binary_search``.

    Mirrors ``num/public/num_binary_search.dek:12-89``: selects decreasing
    when ``vec[n - 1] < vec[0]`` and increasing otherwise (including when an
    endpoint is ``NaN``), checks ``val == vec[0]`` before ``vec[n - 1]`` and
    ``hint``, probes only ``hint`` when ``0 < hint < n``, and returns ``-1``
    when bisection exits without finding an interval (for example on ``NaN``).

    Args:
        vec: 1D knot vector of shape ``(n,)``.
        val: Query value (same physical units as ``vec``).
        hint: 1-based interval hint (probed only when ``0 < hint < n``).

    Returns:
        1-based index in ``1..=n``, ``0`` when ``n == 0`` or ``val`` precedes
        ``vec[0]``, or ``-1`` when bisection exits without a match.
    """
    arr = np.asarray(vec, dtype=np.float64).ravel()
    n = int(arr.size)
    if n <= 1:
        return n
    val_f = float(val)
    if float(arr[n - 1]) < float(arr[0]):
        return _binary_search_1based_impl(
            arr, val_f, hint, operator.ge, operator.gt
        )
    return _binary_search_1based_impl(
        arr, val_f, hint, operator.le, operator.lt
    )


def binary_search(
    vec: npt.ArrayLike,
    val: float,
    hint: int | None = None,
) -> int | None:
    """Locates the 0-based interval index ``k`` in ``vec``.

    Delegates to :func:`binary_search_1based`, mapping ``loc > 0`` to
    ``loc - 1`` and ``loc <= 0`` (``0`` when ``n == 0`` or out of bounds at
    the start, and ``-1`` on ``NaN`` bisection exit) to ``None``.

    Args:
        vec: 1D knot vector of shape ``(n,)``.
        val: Query value (same physical units as ``vec``).
        hint: Optional 0-based interval guess probed directly when
            ``0 <= hint < n - 1`` before falling back to bisection.

    Returns:
        0-based interval index ``k`` or ``None`` when ``loc <= 0``.
    """
    hint_1 = 0 if (hint is None or hint < 0) else hint + 1
    loc = binary_search_1based(vec, val, hint_1)
    return None if loc <= 0 else (loc - 1)


def qsort_index(vals: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Returns 0-based permutation indices sorting ``vals`` ascending.

    Args:
        vals: 1D array of shape ``(n,)`` (dimensionless).

    Returns:
        Integer index array ``idx`` of shape ``(n,)`` such that ``vals[idx]``
        is non-decreasing.
    """
    arr = np.asarray(vals, dtype=np.float64).ravel()
    return np.argsort(arr, kind="mergesort")


def linear_interp(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    x: float,
) -> float:
    """Evaluates linear interpolation between ``(x1, y1)`` and ``(x2, y2)``.

    Args:
        x1: First abscissa.
        y1: First ordinate.
        x2: Second abscissa.
        y2: Second ordinate.
        x: Target evaluation abscissa.

    Returns:
        Interpolated ordinate ``y(x)`` in ``float64``.
    """
    if x2 == x1:
        return 0.5 * (y1 + y2)
    return float(y1 + (y2 - y1) * (x - x1) / (x2 - x1))


def find0(x1: float, y1: float, x2: float, y2: float) -> float:
    """Finds the linear secant root between ``(x1, y1)`` and ``(x2, y2)``.

    Mirrors ``num/public/num_lib.f90:517-534`` verbatim: computes
    ``a = (x1 * y2) - (x2 * y1)`` and ``b = y2 - y1``, falls back to
    ``0.5 * (x1 + x2)`` when ``b == 0.0`` or when ``|a| >= |b| * 1e99`` while
    ``y1`` and ``y2`` do not share a strict sign, performs unbracketed linear
    extrapolation when ``y1 * y2 > 0.0``, and clamps to ``[min(x1, x2),
    max(x1, x2)]`` only when ``y1 * y2 <= 0.0`` (propagating ``NaN``/``Inf``).

    Args:
        x1: First abscissa.
        y1: Function value at ``x1``.
        x2: Second abscissa.
        y2: Function value at ``x2``.

    Returns:
        Secant zero abscissa ``x`` in ``float64``.
    """
    xx1 = float(x1)
    yy1 = float(y1)
    xx2 = float(x2)
    yy2 = float(y2)
    a = (xx1 * yy2) - (xx2 * yy1)
    b = yy2 - yy1
    if (
        abs(a) >= abs(b) * 1.0e99
        and ((yy1 >= 0.0 and yy2 <= 0.0) or (yy1 <= 0.0 and yy2 >= 0.0))
    ) or b == 0.0:
        x = 0.5 * (xx1 + xx2)
    else:
        x = a / b
    if yy1 * yy2 <= 0.0:
        hi = max(xx1, xx2)
        lo = min(xx1, xx2)
        if x > hi:
            x = hi
        if x < lo:
            x = lo
    return float(x)


def _quadratic_divided_diffs(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    x3: float,
    y3: float,
) -> tuple[float, float, float]:
    """Computes Newton divided-difference coefficients ``(dx12, b, c)``."""
    if not (np.isfinite(y1) and np.isfinite(y2) and np.isfinite(y3)):
        raise ValueError("non-finite ordinate in quadratic interpolation")
    if not ((x1 < x2 < x3) or (x1 > x2 > x3)):
        raise ValueError("x1, x2, x3 must be strictly monotonic")
    dx12 = x2 - x1
    b = (y2 - y1) / dx12
    c = ((y3 - y2) / (x3 - x2) - b) / (x3 - x1)
    return dx12, b, c


def find0_quadratic(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    x3: float,
    y3: float,
) -> tuple[float, float]:
    """Finds the root of the quadratic through three monotonic points.

    Args:
        x1: First abscissa (arbitrary units).
        y1: Function value at ``x1`` (arbitrary units).
        x2: Interior abscissa strictly between ``x1`` and ``x3``.
        y2: Function value at ``x2``.
        x3: Third abscissa.
        y3: Function value at ``x3`` (opposite sign to ``y1``).

    Returns:
        Tuple ``(root_x, poly_y)`` at the root inside ``[x1, x3]``.

    Raises:
        ValueError: If abscissas are not strictly monotonic or ``y1, y3`` do
            not bracket zero.
    """
    dx12, b, c = _quadratic_divided_diffs(x1, y1, x2, y2, x3, y3)
    if y1 == 0.0:
        return float(x1), 0.0
    if y2 == 0.0:
        return float(x2), 0.0
    if y3 == 0.0:
        return float(x3), 0.0
    if (y1 > 0.0 and y3 > 0.0) or (y1 < 0.0 and y3 < 0.0):
        raise ValueError("y1 and y3 must bracket zero in find0_quadratic")
    a_q = c
    b_q = b - c * dx12
    c_q = y1
    if abs(a_q) < 1e-15 * abs(b_q):
        if not (math.isfinite(x1) and math.isfinite(x3)):
            raise ValueError("non-finite abscissa in find0_quadratic")
        return find0(x1, y1, x3, y3), 0.0
    disc = b_q * b_q - 4.0 * a_q * c_q
    if disc < 0.0:
        raise ValueError("negative discriminant in find0_quadratic")
    s = float(np.sqrt(disc))
    xmin = min(x1, x3)
    xmax = max(x1, x3)
    for sign in (1.0, -1.0):
        cand = x1 + (-b_q + sign * s) / (2.0 * a_q)
        if xmin - 1e-12 <= cand <= xmax + 1e-12:
            clamped = float(np.clip(cand, xmin, xmax))
            y_cand = float(
                y1 + b * (clamped - x1) + c * (clamped - x1) * (clamped - x2)
            )
            return clamped, y_cand
    raise ValueError("no quadratic root found inside [x1, x3]")


def find_max_quadratic(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    x3: float,
    y3: float,
) -> tuple[float, float, int]:
    """Finds the extremum ``(xmax, ymax, ierr)`` of a 3-point quadratic.

    Mirrors ``find_max_quadratic`` in ``num/public/num_lib.f90:558-578`` in
    upstream's exact expression order and error tests: computes ``dx1``,
    ``dx2``, ``a``, ``b``, ``c``, ``dxmax``, ``xmax``, and ``ymax`` without
    a concavity or finiteness guard, then tests ``ymax < y2``,
    ``y2 < max(y1, y2)`` (deferred upstream bug ``#671``), and strict
    monotonicity of ``(x1, x2, x3)``, returning ``ierr = -1`` when any check
    fails while still returning ``(xmax, ymax)``.

    Args:
        x1: First abscissa (arbitrary units).
        y1: Function value at ``x1`` (arbitrary units).
        x2: Interior abscissa between ``x1`` and ``x3``.
        y2: Function value at ``x2`` (arbitrary units).
        x3: Third abscissa.
        y3: Function value at ``x3``.

    Returns:
        Tuple ``(xmax, ymax, ierr)`` where ``ierr`` is ``0`` on success or
        ``-1`` if any upstream validation check fails.
    """
    ierr = 0
    x1_f = np.float64(x1)
    y1_f = np.float64(y1)
    x2_f = np.float64(x2)
    y2_f = np.float64(y2)
    x3_f = np.float64(x3)
    y3_f = np.float64(y3)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        dx1 = x2_f - x1_f
        dx2 = x3_f - x2_f
        # f(dx) = a + b dx + c dx^2; dx = x - x1
        # (`num/public/num_lib.f90:568-574`)
        a = y1_f
        b = (
            (y2_f - y1_f) / dx1
            + (y2_f - y1_f) / (dx1 + dx2)
            + (dx1 / dx2) * (y2_f - y3_f) / (dx1 + dx2)
        )
        c = (dx2 * y1_f - dx1 * y2_f - dx2 * y2_f + dx1 * y3_f) / (
            dx1 * dx2 * (dx1 + dx2)
        )
        dxmax = -(b / (np.float64(2.0) * c))
        xmax = float(dxmax + x1_f)
        ymax = float(a + dxmax * (b + dxmax * c))
    x1_val = float(x1_f)
    x2_val = float(x2_f)
    x3_val = float(x3_f)
    y2_val = float(y2_f)
    if ymax < y2_val:
        ierr = -1
    # Deferred upstream bug #671: `num/public/num_lib.f90:576` tests
    # `y2 < max(y1, y2)` rather than `y2 < max(y1, y3)`. Reproduce verbatim
    # until v0.1.0.
    if y2_val < float(np.fmax(y1_f, y2_f)):
        ierr = -1
    if not (
        (x1_val < x2_val and x2_val < x3_val)
        or (x1_val > x2_val and x2_val > x3_val)
    ):
        ierr = -1
    return xmax, ymax, ierr


def two_piece_linear_coeffs(
    x: float,
    x0: float,
    x1: float,
    x2: float,
) -> tuple[float, float, float]:
    """Solves for two-piece linear weights ``(a0, a1, a2)`` on ``(x0, x1, x2)``.

    Mirrors ``two_piece_linear_coeffs`` in MESA ``num/public/num_lib.f90``
    (lines 580-613) in upstream's order of operations: the weight of the far
    node on the segment holding ``x`` is computed first and clipped to
    ``[0, 1]``, and the near node takes one minus that weight. A query
    outside ``[x0, x2]`` takes the nearest endpoint's coefficients.

    Args:
        x: Query point (arbitrary units).
        x0: First grid abscissa (arbitrary units).
        x1: Middle grid abscissa (arbitrary units).
        x2: Third grid abscissa (arbitrary units).

    Returns:
        Tuple ``(a0, a1, a2)`` such that
        $f(x) = a_0 f(x_0) + a_1 f(x_1) + a_2 f(x_2)$.

    Raises:
        ValueError: If ``(x0, x1, x2)`` is not strictly monotonic, or if
            ``x`` is NaN (upstream leaves the coefficients unset).
    """
    if x0 < x1 < x2:
        if x <= x0:
            return 1.0, 0.0, 0.0
        if x >= x2:
            return 0.0, 0.0, 1.0
        if x <= x1:
            a1 = min(1.0, max(0.0, (x - x0) / (x1 - x0)))
            return 1.0 - a1, a1, 0.0
        if x < x2:
            a2 = min(1.0, max(0.0, (x - x1) / (x2 - x1)))
            return 0.0, 1.0 - a2, a2
    elif x0 > x1 > x2:
        if x >= x0:
            return 1.0, 0.0, 0.0
        if x <= x2:
            return 0.0, 0.0, 1.0
        if x >= x1:
            a1 = min(1.0, max(0.0, (x - x0) / (x1 - x0)))
            return 1.0 - a1, a1, 0.0
        if x > x2:
            a2 = min(1.0, max(0.0, (x - x1) / (x2 - x1)))
            return 0.0, 1.0 - a2, a2
    else:
        raise ValueError("(x0, x1, x2) not strictly monotonic")
    raise ValueError("x is NaN; upstream leaves the coefficients unset")
