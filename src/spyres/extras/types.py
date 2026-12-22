# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared types and read-only field view protocol for ``spyres.extras``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

SuiteName = Literal["star", "binary", "astero"]

# Return values accepted by PyO3 directive/update adapters.
ControlUpdates = Mapping[str, object] | None
StarDirective = str | Mapping[str, object] | tuple[str, object] | None
BinaryAction = str | Mapping[str, object] | tuple[str, object] | None
TimestepLimitResult = (
    float | str | Mapping[str, object] | tuple[str, object] | None
)
AdjustMdotResult = float | Mapping[str, object] | None
RspBuildResult = int | str | tuple[str, str] | None
RspLinearResult = bool | Mapping[str, object] | None
AfterEvolveResult = str | Mapping[str, object] | None
RateFactorResult = Mapping[str, float] | Sequence[float] | None
HistoryColumn = tuple[str, float]
ProfileColumn = tuple[str, list[float]]
PhotoRecords = list[bytes]


@runtime_checkable
class FieldReadable(Protocol):
    """Read-only view exposing MESA ``26.4.1`` state fields by name.

    Matches the generic ``StarFieldView.get`` and ``BinaryFieldView.get``
    bindings introduced under ``#1832``. Writes stay on explicit, recorded
    return dictionaries or control-override APIs rather than field mutation.
    """

    def get(self, name: str) -> object:
        """Return the read-only value of a MESA ``26.4.1`` field.

        Args:
            name: Bare or scoped MESA field name (for example ``"teff"`` or
                ``"star:log_surface_radius"``).

        Returns:
            Immutable Python scalar, tuple, or read-only ``float64`` NumPy
            array with upstream MESA units (CGS unless the field name carries
            solar units).

        Raises:
            KeyError: If ``name`` is not in the field catalog.
            ValueError: If ``name`` is catalogued but unavailable on this
                state snapshot.
        """
        ...
