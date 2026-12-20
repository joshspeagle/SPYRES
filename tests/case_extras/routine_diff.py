# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream extras routines that differ from the template or skeleton.

A MESA test case's `src/run_star_extras.f90` (and, for binaries,
`src/run_binary_extras.f90`) starts from a template and adds case logic. This
module delegates routine splitting and custom-routine detection to
`spyres.migrate.extras_analyzer` so the generator of `extras_routines.toml` and
the migration analyzer share a single implementation (`#148`, `#1829`).

A case inside a MESA tree (`<root>/<suite>/test_suite/<case>`) is judged
against that tree. A relocated case directory is judged against the MESA
test-input bundle resolved by `spyres.testing.harness.runner_paths`, so moving
a case never changes its custom routines.
"""

from __future__ import annotations

import pathlib

from spyres.migrate import extras_analyzer

SKELETON_FRACTION = extras_analyzer.SKELETON_FRACTION
EXTRAS_FILES = extras_analyzer.EXTRAS_FILES
split_routines = extras_analyzer.split_routines


def _reference_root(case_path: pathlib.Path, suite: str) -> pathlib.Path:
    """Return the MESA root holding templates and the suite's cases."""
    if len(case_path.parents) > 2:
        root = case_path.parents[2]
        if (root / suite / "work" / "src").is_dir() and case_path.parent == (
            root / suite / "test_suite"
        ):
            return root
    from spyres.testing.harness.runner_paths import resolve_mesa_test_root

    return pathlib.Path(resolve_mesa_test_root(None))


def custom_routines(
    suite: str, case_dir: pathlib.Path | str
) -> dict[str, tuple[str, ...]]:
    """Return the custom routines of a case's upstream extras files.

    Args:
        suite: Suite identifier (`"star"`, `"binary"`, or `"astero"`).
        case_dir: Case directory. Inside a MESA tree
            (`<root>/<suite>/test_suite/<case>`) the templates and skeleton
            come from that `<root>`; otherwise from the configured MESA
            test-input bundle.

    Returns:
        Sorted custom routine names keyed by extras file name, for every
        extras file the case has.
    """
    case_path = pathlib.Path(case_dir)
    root = _reference_root(case_path, suite)
    return extras_analyzer.custom_routines(suite, case_path, mesa_dir=root)
