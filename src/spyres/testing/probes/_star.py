# SPDX-License-Identifier: GPL-3.0-or-later
"""Level-2 hex probe for ``star`` (``#1887``; Refs ``#140``)."""

from __future__ import annotations

import pathlib

from spyres import _rust
from spyres.data import fetch
from spyres.testing.probes import _hex_helpers


def _probe_star(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    """Evaluate all 386 ``star/test`` console outputs at 0 ULP."""
    inputs_dir = str(fetch.resolve_mesa_test_inputs_dir())
    actual = _rust.star_test_suite_values(inputs_dir)
    return _hex_helpers.compare_hex_suite(
        hex_root,
        "star",
        actual,
        "All 386 star/test console outputs at 0 ULP.",
    )
