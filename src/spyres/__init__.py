# SPDX-License-Identifier: GPL-3.0-or-later
"""SPYRES: Modular stellar astrophysics in Safe Rust and Python/JAX.

This package provides the Python and JAX (`float64`) implementation of MESA's
foundational numerics, microphysics, and stellar evolution modules. Importing
`spyres` enables 64-bit floating-point precision in JAX (`jax_enable_x64`) so
that thermodynamic, spline, and linear-algebra calculations maintain IEEE-754
double precision by default.
"""

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING, Any


def _validate_env_numerics_mode() -> None:
    """Validate optional ``SPYRES_NUMERICS_MODE`` without importing JAX."""
    raw = os.environ.get("SPYRES_NUMERICS_MODE")
    if raw is None or not raw.strip():
        return
    norm = raw.strip().lower()
    if norm not in ("strict", "fast"):
        raise ValueError(
            f"SPYRES_NUMERICS_MODE must be 'strict' or 'fast', got {raw!r}"
        )


def enable_float64() -> bool:
    """Enable 64-bit IEEE-754 floating-point precision in JAX.

    Returns:
        True once `jax_enable_x64` has been configured.

    Examples:
        >>> import spyres
        >>> spyres.enable_float64()
        True
    """
    import jax

    jax.config.update("jax_enable_x64", True)
    return bool(jax.config.jax_enable_x64)


__version__: str = "0.1.0"
_RUST_ONLY_WORKER: bool = os.environ.get("SPYRES_WORKER_RUST_ONLY") == "1"

_SUBMODULES: frozenset[str] = frozenset(
    {
        "_dispatch",
        "_rust",
        "astero",
        "atm",
        "auto_diff",
        "bench",
        "binary",
        "chem",
        "colors",
        "constants",
        "data",
        "eos",
        "extras",
        "interp_1d",
        "interp_2d",
        "ionization",
        "kap",
        "math",
        "mtx",
        "net",
        "neu",
        "num",
        "plotting",
        "rates",
        "schema",
        "star",
        "testing",
        "turb",
        "utils",
    }
)

_DISPATCH_EXPORTS: frozenset[str] = frozenset(
    {
        "Backend",
        "NumericsMode",
        "get_numerics_mode",
        "numerics_mode_context",
        "resolve_backend",
        "set_numerics_mode",
    }
)

if TYPE_CHECKING:
    from spyres import _dispatch as _dispatch
    from spyres import (
        _rust,
        astero,
        atm,
        auto_diff,
        bench,
        binary,
        chem,
        colors,
        constants,
        data,
        eos,
        extras,
        interp_1d,
        interp_2d,
        ionization,
        kap,
        math,
        mtx,
        net,
        neu,
        num,
        plotting,
        rates,
        schema,
        star,
        testing,
        turb,
        utils,
    )
    from spyres._dispatch import (
        Backend,
        NumericsMode,
        get_numerics_mode,
        numerics_mode_context,
        resolve_backend,
        set_numerics_mode,
    )

_validate_env_numerics_mode()

if _RUST_ONLY_WORKER:
    _X64_ENABLED: bool = False
    __all__: list[str] = ["__version__", "_rust", "enable_float64"]
else:
    _X64_ENABLED = enable_float64()
    __all__ = [
        "Backend",
        "NumericsMode",
        "__version__",
        "_rust",
        "astero",
        "atm",
        "auto_diff",
        "bench",
        "binary",
        "chem",
        "colors",
        "constants",
        "data",
        "enable_float64",
        "eos",
        "extras",
        "get_numerics_mode",
        "interp_1d",
        "interp_2d",
        "ionization",
        "kap",
        "math",
        "mtx",
        "net",
        "neu",
        "num",
        "numerics_mode_context",
        "plotting",
        "rates",
        "resolve_backend",
        "schema",
        "set_numerics_mode",
        "star",
        "testing",
        "turb",
        "utils",
    ]


def __getattr__(name: str) -> Any:
    """Lazily resolve ``spyres`` submodules and dispatch helpers (PEP 562)."""
    if _RUST_ONLY_WORKER and name != "_rust":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    if name in _DISPATCH_EXPORTS:
        dispatch = importlib.import_module(f"{__name__}._dispatch")
        globals()["_dispatch"] = dispatch
        val = getattr(dispatch, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return the full public symbol table without eager submodule loads."""
    extra = set() if _RUST_ONLY_WORKER else {"_dispatch"}
    return sorted(set(globals()) | set(__all__) | extra)
