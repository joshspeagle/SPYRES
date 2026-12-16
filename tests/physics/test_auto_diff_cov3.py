# SPDX-License-Identifier: GPL-3.0-or-later
"""Single-condition oracle tests for ``spyres.auto_diff`` operations."""

from __future__ import annotations

import math
from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
import pytest

from spyres.auto_diff import AutoDiffReal2VarOrder2, DualOrder1
from spyres.auto_diff.base import AutoDiffBase

_X_VAL = 0.45
_Y_VAL = 0.25


def _x_order2(val: float = _X_VAL) -> AutoDiffReal2VarOrder2:
    """Return seeded order-2 autodiff variable along first coordinate."""
    return AutoDiffReal2VarOrder2(jnp.asarray(val), 1.0, 0.0, 0.0, 0.0, 0.0)


def _y_order2(val: float = _Y_VAL) -> AutoDiffReal2VarOrder2:
    """Return seeded order-2 autodiff variable along second coordinate."""
    return AutoDiffReal2VarOrder2(jnp.asarray(val), 0.0, 1.0, 0.0, 0.0, 0.0)


_UNARY_ORACLES: list[
    tuple[
        str,
        Callable[[float], tuple[AutoDiffReal2VarOrder2, float, float, float]],
    ]
] = [
    ("sign", lambda v: (_x_order2(v).sign(), 1.0, 0.0, 0.0)),
    (
        "abs",
        lambda v: (
            AutoDiffReal2VarOrder2(
                jnp.asarray(-v), 1.0, 0.0, 0.0, 0.0, 0.0
            ).abs(),
            v,
            -1.0,
            0.0,
        ),
    ),
    (
        "safe_sqrt",
        lambda v: (
            _x_order2(v).safe_sqrt(),
            math.sqrt(v),
            0.5 / math.sqrt(v),
            -0.25 / (v * math.sqrt(v)),
        ),
    ),
    (
        "expm1",
        lambda v: (
            _x_order2(v).expm1(),
            math.expm1(v),
            math.exp(v),
            math.exp(v),
        ),
    ),
    (
        "log1p",
        lambda v: (
            _x_order2(v).log1p(),
            math.log1p(v),
            1.0 / (1.0 + v),
            -1.0 / (1.0 + v) ** 2,
        ),
    ),
    (
        "log10",
        lambda v: (
            _x_order2(v).log10(),
            math.log10(v),
            1.0 / (v * math.log(10.0)),
            -1.0 / (v**2 * math.log(10.0)),
        ),
    ),
    (
        "safe_log10",
        lambda v: (
            _x_order2(v).safe_log10(),
            math.log10(v),
            1.0 / (v * math.log(10.0)),
            -1.0 / (v**2 * math.log(10.0)),
        ),
    ),
    (
        "log2",
        lambda v: (
            _x_order2(v).log2(),
            math.log2(v),
            1.0 / (v * math.log(2.0)),
            -1.0 / (v**2 * math.log(2.0)),
        ),
    ),
    (
        "sin",
        lambda v: (_x_order2(v).sin(), math.sin(v), math.cos(v), -math.sin(v)),
    ),
    (
        "cos",
        lambda v: (_x_order2(v).cos(), math.cos(v), -math.sin(v), -math.cos(v)),
    ),
    (
        "tan",
        lambda v: (
            _x_order2(v).tan(),
            math.tan(v),
            1.0 / math.cos(v) ** 2,
            2.0 * math.tan(v) / math.cos(v) ** 2,
        ),
    ),
    (
        "sinpi",
        lambda v: (
            _x_order2(v).sinpi(),
            math.sin(math.pi * v),
            math.pi * math.cos(math.pi * v),
            -(math.pi**2) * math.sin(math.pi * v),
        ),
    ),
    (
        "cospi",
        lambda v: (
            _x_order2(v).cospi(),
            math.cos(math.pi * v),
            -math.pi * math.sin(math.pi * v),
            -(math.pi**2) * math.cos(math.pi * v),
        ),
    ),
    (
        "tanpi",
        lambda v: (
            _x_order2(v).tanpi(),
            math.tan(math.pi * v),
            math.pi / math.cos(math.pi * v) ** 2,
            2.0
            * math.pi**2
            * math.tan(math.pi * v)
            / math.cos(math.pi * v) ** 2,
        ),
    ),
    (
        "sinh",
        lambda v: (
            _x_order2(v).sinh(),
            math.sinh(v),
            math.cosh(v),
            math.sinh(v),
        ),
    ),
    (
        "cosh",
        lambda v: (
            _x_order2(v).cosh(),
            math.cosh(v),
            math.sinh(v),
            math.cosh(v),
        ),
    ),
    (
        "tanh",
        lambda v: (
            _x_order2(v).tanh(),
            math.tanh(v),
            1.0 / math.cosh(v) ** 2,
            -2.0 * math.tanh(v) / math.cosh(v) ** 2,
        ),
    ),
    (
        "asin",
        lambda v: (
            _x_order2(v).asin(),
            math.asin(v),
            1.0 / math.sqrt(1.0 - v**2),
            v / (1.0 - v**2) ** 1.5,
        ),
    ),
    (
        "acos",
        lambda v: (
            _x_order2(v).acos(),
            math.acos(v),
            -1.0 / math.sqrt(1.0 - v**2),
            -v / (1.0 - v**2) ** 1.5,
        ),
    ),
    (
        "atan",
        lambda v: (
            _x_order2(v).atan(),
            math.atan(v),
            1.0 / (1.0 + v**2),
            -2.0 * v / (1.0 + v**2) ** 2,
        ),
    ),
    (
        "asinpi",
        lambda v: (
            _x_order2(v).asinpi(),
            math.asin(v) / math.pi,
            1.0 / (math.pi * math.sqrt(1.0 - v**2)),
            v / (math.pi * (1.0 - v**2) ** 1.5),
        ),
    ),
    (
        "acospi",
        lambda v: (
            _x_order2(v).acospi(),
            math.acos(v) / math.pi,
            -1.0 / (math.pi * math.sqrt(1.0 - v**2)),
            -v / (math.pi * (1.0 - v**2) ** 1.5),
        ),
    ),
    (
        "atanpi",
        lambda v: (
            _x_order2(v).atanpi(),
            math.atan(v) / math.pi,
            1.0 / (math.pi * (1.0 + v**2)),
            -2.0 * v / (math.pi * (1.0 + v**2) ** 2),
        ),
    ),
    (
        "asinh",
        lambda v: (
            _x_order2(v).asinh(),
            math.asinh(v),
            1.0 / math.sqrt(1.0 + v**2),
            -v / (1.0 + v**2) ** 1.5,
        ),
    ),
    (
        "atanh",
        lambda v: (
            _x_order2(v).atanh(),
            math.atanh(v),
            1.0 / (1.0 - v**2),
            2.0 * v / (1.0 - v**2) ** 2,
        ),
    ),
    ("pow2", lambda v: (_x_order2(v).pow2(), v**2, 2.0 * v, 2.0)),
    ("pow3", lambda v: (_x_order2(v).pow3(), v**3, 3.0 * v**2, 6.0 * v)),
    ("pow4", lambda v: (_x_order2(v).pow4(), v**4, 4.0 * v**3, 12.0 * v**2)),
    ("pow5", lambda v: (_x_order2(v).pow5(), v**5, 5.0 * v**4, 20.0 * v**3)),
    ("pow6", lambda v: (_x_order2(v).pow6(), v**6, 6.0 * v**5, 30.0 * v**4)),
    ("pow7", lambda v: (_x_order2(v).pow7(), v**7, 7.0 * v**6, 42.0 * v**5)),
    ("pow8", lambda v: (_x_order2(v).pow8(), v**8, 8.0 * v**7, 56.0 * v**6)),
    ("powi", lambda v: (_x_order2(v).powi(3), v**3, 3.0 * v**2, 6.0 * v)),
    (
        "rpow",
        lambda v: (
            2.0 ** _x_order2(v),
            2.0**v,
            (2.0**v) * math.log(2.0),
            (2.0**v) * math.log(2.0) ** 2,
        ),
    ),
]


@pytest.mark.parametrize(
    ("name", "fn"), _UNARY_ORACLES, ids=[n for n, _ in _UNARY_ORACLES]
)
def test_order2_unary_op_matches_closed_form_derivatives(
    name: str,
    fn: Callable[[float], tuple[AutoDiffReal2VarOrder2, float, float, float]],
) -> None:
    """Each unary method matches analytical val, d1, and d2."""
    out, ev, ed1, ed2 = fn(_X_VAL)
    np.testing.assert_allclose(
        float(out.val), ev, rtol=1e-12, atol=1e-12, err_msg=name
    )
    np.testing.assert_allclose(
        float(out.d1val1), ed1, rtol=1e-12, atol=1e-12, err_msg=name
    )
    np.testing.assert_allclose(
        float(out.d2val1), ed2, rtol=1e-12, atol=1e-12, err_msg=name
    )


def test_order2_acosh_matches_closed_form_derivatives() -> None:
    """acosh on x = 1.5 > 1 matches exact value and derivatives."""
    xc = _x_order2(1.5)
    ac = xc.acosh()
    np.testing.assert_allclose(float(ac.val), math.acosh(1.5), rtol=1e-12)
    np.testing.assert_allclose(
        float(ac.d1val1), 1.0 / math.sqrt(1.5**2 - 1.0), rtol=1e-12
    )
    np.testing.assert_allclose(
        float(ac.d2val1), -1.5 / (1.5**2 - 1.0) ** 1.5, rtol=1e-12
    )


def test_order2_safe_functions_at_zero_return_finite_zero_derivatives() -> None:
    """safe_sqrt, safe_log, and safe_log10 clamp derivatives at x = 0."""
    zero = _x_order2(0.0)
    assert float(zero.safe_sqrt().val) == 0.0
    assert float(zero.safe_log().d1val1) == 0.0
    assert float(zero.safe_log10().d1val1) == 0.0


def test_order2_differentiate_extracts_first_and_second_partials() -> None:
    """differentiate_1 and differentiate_2 return the respective partials."""
    x, y = _x_order2(), _y_order2()
    expr = (x * y) / (x + y) + (3.0 - x) - (y + 2.0) * 1.5
    assert float(expr.differentiate_1().val) == pytest.approx(
        float(expr.d1val1)
    )
    assert float(expr.differentiate_2().val) == pytest.approx(
        float(expr.d1val2)
    )


def test_order2_binary_power_and_scalar_arithmetic_match_exact_values() -> None:
    """Binary pow, scalar rtruediv, truediv, and rmul match exact formulas."""
    x, y = _x_order2(), _y_order2()
    assert float((x.pow(y)).val) == pytest.approx(_X_VAL**_Y_VAL)
    assert float((x**2.5).val) == pytest.approx(_X_VAL**2.5)
    assert float((2.0 / y).val) == pytest.approx(2.0 / _Y_VAL)
    assert float((x / 2.0).val) == pytest.approx(_X_VAL / 2.0)
    assert float((2.0 * x).val) == pytest.approx(2.0 * _X_VAL)


def test_order2_max_min_dim_and_ordering_operators() -> None:
    """max, min, dim, and comparison operators satisfy ordering rules."""
    x, y = _x_order2(), _y_order2()
    assert float(x.max(y).val) == _X_VAL
    assert float(x.max(0.1).val) == _X_VAL
    assert float(x.min(y).val) == _Y_VAL
    assert float(x.min(1.0).val) == _X_VAL
    assert float(x.dim(y).val) == pytest.approx(_X_VAL - _Y_VAL)
    assert (x > y) and not (x == y) and (y < x) and (y <= x) and (x >= y)


def test_dual_order1_abs_negates_negative_scalar() -> None:
    """abs on negative DualOrder1 flips value to positive magnitude."""
    assert (
        float(abs(DualOrder1(jnp.asarray(-3.0), jnp.asarray([1.0]))).val) == 3.0
    )


def test_auto_diff_base_apply_unary_raises_not_implemented() -> None:
    """Base abstract AutoDiffBase.apply_unary raises NotImplementedError."""
    with pytest.raises(NotImplementedError):
        AutoDiffBase().apply_unary(lambda z: (z, z, z))
