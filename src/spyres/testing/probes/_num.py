# SPDX-License-Identifier: GPL-3.0-or-later
"""Level-2 hex probe for ``num``."""

from __future__ import annotations

import pathlib

from spyres import _rust
from spyres.testing.probes import _hex_helpers


def _probe_num(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    """Evaluate all 570 ``num/test`` outputs against the hex TSV."""
    return _hex_helpers.compare_hex_suite(
        hex_root,
        "num",
        _rust.num_test_suite_values(),
        (
            "All 570 num test_suite rows at 0 ULP (312 computed "
            "solver/root/sort/integrate outputs, 58 binary_search/Brent "
            "endpoint echoes/bounds, 200 upstream reference literals)."
        ),
    )
