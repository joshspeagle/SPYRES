# SPDX-License-Identifier: GPL-3.0-or-later
"""Verification, comparison, dashboard, and inventory tooling for SPYRES."""

from __future__ import annotations

import importlib
from typing import Any

__all__: list[str] = [
    "compare",
    "dashboard",
    "harness",
    "inventory",
    "probes",
]

_DEV_ONLY_SUBPACKAGES: frozenset[str] = frozenset(
    {"dashboard", "inventory", "probes"}
)


def __getattr__(name: str) -> Any:
    """Resolve optional testing subpackages, failing cleanly if omitted."""
    if name in __all__:
        target = f"{__name__}.{name}"
        try:
            return importlib.import_module(target)
        except ModuleNotFoundError as exc:
            if name in _DEV_ONLY_SUBPACKAGES and exc.name in {
                target,
                "spyres.testing.dashboard",
                "spyres.testing.inventory",
                "spyres.testing.probes",
            }:
                raise ImportError(
                    f"{target} requires the [dev] extra and a SPYRES "
                    "source checkout"
                ) from exc
            raise
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
