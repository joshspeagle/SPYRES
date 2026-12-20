# SPDX-License-Identifier: GPL-3.0-or-later
"""Module-level IEEE-754 hex probes and summary gates."""

from __future__ import annotations

DEV_PROBE_SYMBOLS: tuple[str, ...] = (
    "adipls_test_suite_values",
    "auto_diff_test_suite_values",
    "compare_fast_vs_strict_vectors",
    "const_probe_values",
    "gyre_test_suite_values",
    "interp_1d_test_suite_values",
    "interp_2d_test_suite_values",
    "math_test_suite_eval",
    "measure_dispatch_overhead_ns",
    "mtx_dgemv",
    "num_test_suite_values",
    "star_test_suite_values",
    "strict_math_vectors_sha256",
)


def require_dev_probes(rust_mod: object | None = None) -> None:
    """Ensure ``spyres._rust`` was compiled with ``--features dev-probes``.

    Kept lazy (never executed at package import time) so pure-Python registry
    and dashboard tooling can import ``spyres.testing.probes.module_hex_gate``
    without loading ``spyres._rust``.

    Args:
        rust_mod: Optional ``spyres._rust`` module substitute for unit tests.

    Raises:
        ImportError: If one or more ``dev-probes`` bindings are missing.
    """
    if rust_mod is None:
        from spyres import _rust as rust_mod
    missing = [
        name for name in DEV_PROBE_SYMBOLS if not hasattr(rust_mod, name)
    ]
    if missing:
        joined = ", ".join(missing)
        raise ImportError(
            "spyres.testing.probes requires spyres._rust built with "
            f"--features dev-probes (missing bindings: {joined})"
        )
