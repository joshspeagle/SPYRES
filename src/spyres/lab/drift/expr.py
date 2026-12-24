# SPDX-License-Identifier: GPL-3.0-or-later
"""Safe arithmetic expressions over history columns or observable values.

Science-target notes name quantities either as a bare history column
(``star_age``) or as a small arithmetic expression (``log10(surface_o16)``,
``he_core_mass_at_onset - he_core_mass_min``). This module parses such an
expression with :mod:`ast` and evaluates it over a mapping of names to
``float64`` arrays or scalars. Only numeric constants, names, the binary
operators ``+ - * / **``, unary ``+ -`` and the functions in
:data:`FUNCTIONS` are accepted; anything else is rejected when the note is
loaded, so a note can never execute code.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping

import numpy as np
import numpy.typing as npt

__all__ = ["FUNCTIONS", "ExpressionError", "evaluate", "names_in"]

type _Value = npt.NDArray[np.float64] | float

FUNCTIONS: dict[str, Callable[[npt.NDArray[np.float64]], object]] = {
    "log10": np.log10,
    "pow10": lambda x: np.power(10.0, x),
    "abs": np.abs,
}
"""Functions a note expression may call, each applied element-wise."""


class ExpressionError(ValueError):
    """Raised when an expression is not in the accepted subset."""


_BINOPS: dict[type[ast.operator], Callable[[_Value, _Value], object]] = {
    ast.Add: lambda a, b: np.add(a, b),
    ast.Sub: lambda a, b: np.subtract(a, b),
    ast.Mult: lambda a, b: np.multiply(a, b),
    ast.Div: lambda a, b: np.divide(a, b),
    ast.Pow: lambda a, b: np.power(a, b),
}


def _parse(text: str) -> ast.expr:
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"cannot parse expression {text!r}") from exc
    _check(tree.body, text)
    return tree.body


def _check(node: ast.expr, text: str) -> None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float)
        ):
            raise ExpressionError(f"non-numeric constant in {text!r}")
        return
    if isinstance(node, ast.Name):
        return
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BINOPS:
            raise ExpressionError(f"operator not allowed in {text!r}")
        _check(node.left, text)
        _check(node.right, text)
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise ExpressionError(f"unary operator not allowed in {text!r}")
        _check(node.operand, text)
        return
    if isinstance(node, ast.Call):
        if (
            not isinstance(node.func, ast.Name)
            or node.func.id not in FUNCTIONS
            or len(node.args) != 1
            or node.keywords
        ):
            raise ExpressionError(
                f"only {sorted(FUNCTIONS)} with one argument may be called "
                f"in {text!r}"
            )
        _check(node.args[0], text)
        return
    raise ExpressionError(f"construct not allowed in {text!r}")


def names_in(text: str) -> frozenset[str]:
    """Return the variable names an expression reads.

    Args:
        text: Expression in the accepted subset.

    Returns:
        Names other than the allowed function names.

    Raises:
        ExpressionError: If ``text`` is not in the accepted subset.
    """
    root = _parse(text)
    # A called function is also an ast.Name node; exclude the call targets.
    calls = {
        id(n.func)
        for n in ast.walk(root)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    return frozenset(
        n.id
        for n in ast.walk(root)
        if isinstance(n, ast.Name) and id(n) not in calls
    )


def _eval(node: ast.expr, env: Mapping[str, _Value]) -> _Value:
    if isinstance(node, ast.Constant):
        assert isinstance(node.value, (int, float))  # checked by _check
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise KeyError(node.id)
        return env[node.id]
    if isinstance(node, ast.BinOp):
        res = _BINOPS[type(node.op)](
            _eval(node.left, env), _eval(node.right, env)
        )
        return _as_value(res)
    if isinstance(node, ast.UnaryOp):
        val = _eval(node.operand, env)
        return (
            _as_value(np.negative(val))
            if isinstance(node.op, ast.USub)
            else val
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        arg = np.asarray(_eval(node.args[0], env), dtype=np.float64)
        return _as_value(FUNCTIONS[node.func.id](arg))
    raise ExpressionError("construct not allowed")  # pragma: no cover


def _as_value(res: object) -> _Value:
    arr = np.asarray(res, dtype=np.float64)
    if arr.ndim == 0:
        return float(arr)
    return arr


def evaluate(text: str, env: Mapping[str, _Value]) -> _Value:
    """Evaluate an expression over named arrays or scalars.

    Floating-point warnings (``log10`` of zero, division by zero) are
    silenced; the caller decides what a non-finite result means.

    Args:
        text: Expression in the accepted subset.
        env: Mapping from name to a ``float64`` array of shape ``(n_rows,)``
            or a Python ``float``.

    Returns:
        A ``float64`` array of shape ``(n_rows,)`` when any operand is an
        array, otherwise a ``float``.

    Raises:
        ExpressionError: If ``text`` is not in the accepted subset.
        KeyError: If a name is missing from ``env``; the key is the name.
    """
    root = _parse(text)
    with np.errstate(all="ignore"):
        return _eval(root, env)
