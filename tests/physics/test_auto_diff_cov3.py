# SPDX-License-Identifier: GPL-3.0-or-later
"""Closed-form analytical oracle tests for ``spyres.auto_diff`` operations."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from spyres.auto_diff import AutoDiffReal2VarOrder2, DualOrder1
from spyres.auto_diff.base import AutoDiffBase


def test_order2_unary_elementary_methods_match_closed_form_derivatives() -> (
    None
):
    """All 32 unary methods on ``AutoDiffReal2VarOrder2`` match calculus."""
    x_val = 0.45
    y_val = 0.25
    x = AutoDiffReal2VarOrder2(jnp.asarray(x_val), 1.0, 0.0, 0.0, 0.0, 0.0)

    eps = 1e-12
    cases: list[tuple[str, AutoDiffReal2VarOrder2, float, float, float]] = [
        ("sign", x.sign(), 1.0, 0.0, 0.0),
        (
            "abs",
            AutoDiffReal2VarOrder2(
                jnp.asarray(-x_val), 1.0, 0.0, 0.0, 0.0, 0.0
            ).abs(),
            x_val,
            -1.0,
            0.0,
        ),
        (
            "safe_sqrt",
            x.safe_sqrt(),
            math.sqrt(x_val),
            0.5 / math.sqrt(x_val),
            -0.25 / (x_val * math.sqrt(x_val)),
        ),
        (
            "expm1",
            x.expm1(),
            math.expm1(x_val),
            math.exp(x_val),
            math.exp(x_val),
        ),
        (
            "log1p",
            x.log1p(),
            math.log1p(x_val),
            1.0 / (1.0 + x_val),
            -1.0 / (1.0 + x_val) ** 2,
        ),
        (
            "log10",
            x.log10(),
            math.log10(x_val),
            1.0 / (x_val * math.log(10.0)),
            -1.0 / (x_val**2 * math.log(10.0)),
        ),
        (
            "safe_log10",
            x.safe_log10(),
            math.log10(x_val),
            1.0 / (x_val * math.log(10.0)),
            -1.0 / (x_val**2 * math.log(10.0)),
        ),
        (
            "log2",
            x.log2(),
            math.log2(x_val),
            1.0 / (x_val * math.log(2.0)),
            -1.0 / (x_val**2 * math.log(2.0)),
        ),
        ("sin", x.sin(), math.sin(x_val), math.cos(x_val), -math.sin(x_val)),
        ("cos", x.cos(), math.cos(x_val), -math.sin(x_val), -math.cos(x_val)),
        (
            "tan",
            x.tan(),
            math.tan(x_val),
            1.0 / math.cos(x_val) ** 2,
            2.0 * math.tan(x_val) / math.cos(x_val) ** 2,
        ),
        (
            "sinpi",
            x.sinpi(),
            math.sin(math.pi * x_val),
            math.pi * math.cos(math.pi * x_val),
            -(math.pi**2) * math.sin(math.pi * x_val),
        ),
        (
            "cospi",
            x.cospi(),
            math.cos(math.pi * x_val),
            -math.pi * math.sin(math.pi * x_val),
            -(math.pi**2) * math.cos(math.pi * x_val),
        ),
        (
            "tanpi",
            x.tanpi(),
            math.tan(math.pi * x_val),
            math.pi / math.cos(math.pi * x_val) ** 2,
            2.0
            * math.pi**2
            * math.tan(math.pi * x_val)
            / math.cos(math.pi * x_val) ** 2,
        ),
        (
            "sinh",
            x.sinh(),
            math.sinh(x_val),
            math.cosh(x_val),
            math.sinh(x_val),
        ),
        (
            "cosh",
            x.cosh(),
            math.cosh(x_val),
            math.sinh(x_val),
            math.cosh(x_val),
        ),
        (
            "tanh",
            x.tanh(),
            math.tanh(x_val),
            1.0 / math.cosh(x_val) ** 2,
            -2.0 * math.tanh(x_val) / math.cosh(x_val) ** 2,
        ),
        (
            "asin",
            x.asin(),
            math.asin(x_val),
            1.0 / math.sqrt(1.0 - x_val**2),
            x_val / (1.0 - x_val**2) ** 1.5,
        ),
        (
            "acos",
            x.acos(),
            math.acos(x_val),
            -1.0 / math.sqrt(1.0 - x_val**2),
            -x_val / (1.0 - x_val**2) ** 1.5,
        ),
        (
            "atan",
            x.atan(),
            math.atan(x_val),
            1.0 / (1.0 + x_val**2),
            -2.0 * x_val / (1.0 + x_val**2) ** 2,
        ),
        (
            "asinpi",
            x.asinpi(),
            math.asin(x_val) / math.pi,
            1.0 / (math.pi * math.sqrt(1.0 - x_val**2)),
            x_val / (math.pi * (1.0 - x_val**2) ** 1.5),
        ),
        (
            "acospi",
            x.acospi(),
            math.acos(x_val) / math.pi,
            -1.0 / (math.pi * math.sqrt(1.0 - x_val**2)),
            -x_val / (math.pi * (1.0 - x_val**2) ** 1.5),
        ),
        (
            "atanpi",
            x.atanpi(),
            math.atan(x_val) / math.pi,
            1.0 / (math.pi * (1.0 + x_val**2)),
            -2.0 * x_val / (math.pi * (1.0 + x_val**2) ** 2),
        ),
        (
            "asinh",
            x.asinh(),
            math.asinh(x_val),
            1.0 / math.sqrt(1.0 + x_val**2),
            -x_val / (1.0 + x_val**2) ** 1.5,
        ),
        (
            "atanh",
            x.atanh(),
            math.atanh(x_val),
            1.0 / (1.0 - x_val**2),
            2.0 * x_val / (1.0 - x_val**2) ** 2,
        ),
        ("pow2", x.pow2(), x_val**2, 2.0 * x_val, 2.0),
        ("pow3", x.pow3(), x_val**3, 3.0 * x_val**2, 6.0 * x_val),
        ("pow4", x.pow4(), x_val**4, 4.0 * x_val**3, 12.0 * x_val**2),
        ("pow5", x.pow5(), x_val**5, 5.0 * x_val**4, 20.0 * x_val**3),
        ("pow6", x.pow6(), x_val**6, 6.0 * x_val**5, 30.0 * x_val**4),
        ("pow7", x.pow7(), x_val**7, 7.0 * x_val**6, 42.0 * x_val**5),
        ("pow8", x.pow8(), x_val**8, 8.0 * x_val**7, 56.0 * x_val**6),
        ("powi", x.powi(3), x_val**3, 3.0 * x_val**2, 6.0 * x_val),
        (
            "rpow",
            2.0**x,
            2.0**x_val,
            (2.0**x_val) * math.log(2.0),
            (2.0**x_val) * math.log(2.0) ** 2,
        ),
    ]
    for name, out, ev, ed1, ed2 in cases:
        np.testing.assert_allclose(
            float(out.val), ev, rtol=eps, atol=eps, err_msg=name
        )
        np.testing.assert_allclose(
            float(out.d1val1), ed1, rtol=eps, atol=eps, err_msg=name
        )
        np.testing.assert_allclose(
            float(out.d2val1), ed2, rtol=eps, atol=eps, err_msg=name
        )

    xc = AutoDiffReal2VarOrder2(jnp.asarray(1.5), 1.0, 0.0, 0.0, 0.0, 0.0)
    ac = xc.acosh()
    np.testing.assert_allclose(float(ac.val), math.acosh(1.5), rtol=eps)
    np.testing.assert_allclose(
        float(ac.d1val1), 1.0 / math.sqrt(1.5**2 - 1.0), rtol=eps
    )
    np.testing.assert_allclose(
        float(ac.d2val1), -1.5 / (1.5**2 - 1.0) ** 1.5, rtol=eps
    )

    zero = AutoDiffReal2VarOrder2(jnp.asarray(0.0), 1.0, 0.0, 0.0, 0.0, 0.0)
    assert float(zero.safe_sqrt().val) == 0.0
    assert float(zero.safe_log().d1val1) == 0.0
    assert float(zero.safe_log10().d1val1) == 0.0

    # Mixed binary arithmetic, power, max/min/dim, differentiate_{1,2}
    y = AutoDiffReal2VarOrder2(jnp.asarray(y_val), 0.0, 1.0, 0.0, 0.0, 0.0)
    prod = (x * y) / (x + y) + (3.0 - x) - (y + 2.0) * 1.5
    d1 = prod.differentiate_1()
    d2 = prod.differentiate_2()
    assert float(d1.val) == pytest.approx(float(prod.d1val1))
    assert float(d2.val) == pytest.approx(float(prod.d1val2))
    assert float((x.pow(y)).val) == pytest.approx(x_val**y_val)
    assert float((x**2.5).val) == pytest.approx(x_val**2.5)
    assert float(x.max(y).val) == x_val
    assert float(x.max(0.1).val) == x_val
    assert float(x.min(y).val) == y_val
    assert float(x.min(1.0).val) == x_val
    assert float(x.dim(y).val) == pytest.approx(x_val - y_val)
    assert float((2.0 / y).val) == pytest.approx(2.0 / y_val)
    assert float((x / 2.0).val) == pytest.approx(x_val / 2.0)
    assert float((2.0 * x).val) == pytest.approx(2.0 * x_val)
    assert (x > y) and not (x == y) and (y < x) and (y <= x) and (x >= y)
    assert (
        float(abs(DualOrder1(jnp.asarray(-3.0), jnp.asarray([1.0]))).val) == 3.0
    )
    with pytest.raises(NotImplementedError):
        AutoDiffBase().apply_unary(lambda z: (z, z, z))
