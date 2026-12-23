#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate or check the routine-level port table (#611).

Generates ``routine_table.{md,json}`` and ``oracle_provenance.{md,json}``
from ``benchmarks/dashboard/routine_inventory.json`` and the per-module
fragments under ``benchmarks/dashboard/``. With ``--check`` the reports are
regenerated in memory, validated, and asserted untracked in git (#1279);
with ``--output-dir`` they are written to the given staging directory (CI
``audit-renders`` or local inspection). No MESA source is needed.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spyres.testing.inventory import (  # noqa: E402
    check_uncommitted_outputs,
    routine_table,
)


def main(argv: list[str] | None = None) -> int:
    """Write staged/local previews or validate in-memory outputs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=pathlib.Path, default=REPO_ROOT)
    ap.add_argument("--check", action="store_true")
    ap.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        help="Optional directory for generated .md/.json renders.",
    )
    ns = ap.parse_args(argv)
    root: pathlib.Path = ns.repo_root
    expected, table = routine_table.build_outputs_and_table(root)
    rc = check_uncommitted_outputs(
        expected,
        repo_root=root,
        check=ns.check,
        output_dir=ns.output_dir,
    )
    if ns.check:
        stale_items = routine_table.stale_reach_summary(table)
        if stale_items:
            print(
                "ERROR: stale reach rows detected in routine table:",
                file=sys.stderr,
            )
            for item in stale_items:
                print(f"  - {item}", file=sys.stderr)
            return 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
