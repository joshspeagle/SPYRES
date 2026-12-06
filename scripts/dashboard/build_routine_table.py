#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate or check the routine-level port table (#611).

Generates ``notes/audit/routine_table.{md,json}`` and
``notes/audit/oracle_provenance.{md,json}`` from
``benchmarks/dashboard/routine_inventory.json`` and the per-module fragments
under ``benchmarks/dashboard/``. With ``--check`` the reports are regenerated
in memory, validated, and checked to be untracked in git (#1279). No MESA
source is needed.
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
    """Write local previews or validate in-memory routine table outputs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=pathlib.Path, default=REPO_ROOT)
    ap.add_argument("--check", action="store_true")
    ns = ap.parse_args(argv)
    root: pathlib.Path = ns.repo_root
    expected = routine_table.render_outputs(root)
    return check_uncommitted_outputs(expected, repo_root=root, check=ns.check)


if __name__ == "__main__":
    raise SystemExit(main())
