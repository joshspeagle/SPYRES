# SPDX-License-Identifier: GPL-3.0-or-later
"""Level-2 hex probes for ``gyre`` and ``adipls``."""

from __future__ import annotations

import pathlib

from spyres import _rust
from spyres.data import fetch
from spyres.testing.probes import _hex_helpers


def _eval_test_suite_probe(
    hex_root: pathlib.Path,
    module: str,
    actual: list[float],
    note: str,
) -> _hex_helpers.ProbeOutcome:
    """Compare compiled test-suite outputs against ``module`` hex."""
    rows = _hex_helpers.load_tsv_rows(hex_root, module)
    ulps = [
        _hex_helpers.ulp_distance(val, row["raw_bits_hex"])
        for val, row in zip(actual, rows, strict=True)
    ]
    checked, zeros, max_u = _hex_helpers._summarize_ulps(ulps)
    return (len(rows), checked, zeros, max_u, note)


def _probe_gyre(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    """Evaluate all 136 ``gyre/test`` eigenmode values at 0 ULP."""
    inputs_dir = str(fetch.resolve_mesa_test_inputs_dir())
    actual = _rust.gyre_test_suite_values(inputs_dir)
    return _eval_test_suite_probe(
        hex_root,
        "gyre",
        actual,
        "All 136 test_gyre.f90 freq('UHZ') and E_norm() outputs at 0 ULP.",
    )


def _probe_adipls(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    """Evaluate all 92 ``adipls/test`` set-obs values at 0 ULP."""
    inputs_dir = str(fetch.resolve_mesa_test_inputs_dir())
    actual = _rust.adipls_test_suite_values(inputs_dir)
    return _eval_test_suite_probe(
        hex_root,
        "adipls",
        actual,
        "All 92 adipls/test set-obs.d 16 nu and inertia outputs at 0 ULP.",
    )
