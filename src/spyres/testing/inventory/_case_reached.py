# SPDX-License-Identifier: GPL-3.0-or-later
"""Case-reached level of the routine table (MESA census, `#174`).

A fully mapped routine is *case-reached* when MESA ``26.4.1`` executed at
least one of its lines in a test case that SPYRES reproduces bit for bit:
the case's verdict in the committed baseline of the history harness is a
strict ``pass``. The MESA side comes from the gcov census of the cases
(`#1520`): ``benchmarks/dashboard/reach/case_reached.toml``, written by
``benchmarks/fortran_mesa/coverage/oracle_reach.py case-reached``, lists
for each census routine key the cases that executed it.

This is MESA-side evidence only. It shows that MESA ran the routine in a
case whose full history SPYRES reproduces exactly; it does not show that
the Rust counterpart ran. Rust line coverage of the strict nightly is the
planned cross-check (`#1666`).

The level fails closed: no routine is case-reached when the map is absent
(``missing``), was generated from a census other than the committed
``census.toml`` or lists cases that do not hash to its recorded case set
(``stale``), or the census has not finished every target case
(``census_incomplete``).
"""

from __future__ import annotations

import hashlib
import pathlib
import tomllib
from typing import Any

from spyres.testing.inventory import _oracle_reach

CASE_REACHED_RELPATH = f"{_oracle_reach.REACH_RELDIR}/case_reached.toml"
BASELINE_RELPATH = "benchmarks/history_harness/baseline_run_26_4_1.json"
STATES = ("current", "missing", "stale", "census_incomplete")


def _case_set_sha256(ids: list[str]) -> str:
    """Return the census hash of a case set (as ``oracle_reach.py``)."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def strict_pass_cases(repo_root: pathlib.Path) -> set[str]:
    """Return the ``<suite>/<case>`` ids whose baseline verdict is ``pass``.

    Args:
        repo_root: Repository root.

    Returns:
        Case ids with a strict, bit-identical full-history pass in the
        committed baseline (`#143`).
    """
    from spyres.testing.harness import report_inventory

    hh = repo_root / "benchmarks" / "history_harness"
    _, _, records = report_inventory.build_manifest_inventory_records(
        manifest_path=hh / "case_manifest.toml",
        known_gaps_path=hh / "known_gaps.toml",
        baseline_json_path=repo_root / BASELINE_RELPATH,
    )
    return {f"{r.suite}/{r.case}" for r in records if r.verdict == "pass"}


def load(repo_root: pathlib.Path) -> dict[str, Any]:
    """Load the case-reached map and judge it against the committed census.

    Args:
        repo_root: Repository root.

    Returns:
        ``{"state": one of STATES, "cases": [case ids], "masks": {census
        key: bitmask}}``; ``masks`` is empty unless the state is
        ``current``. A map whose ``taken_unit`` is not body statements
        (``_oracle_reach.TAKEN_UNIT``) is ``stale``.
    """
    path = repo_root / CASE_REACHED_RELPATH
    if not path.is_file():
        return {"state": "missing", "cases": [], "masks": {}}
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    cases = [str(c) for c in raw["census"]["cases"]]
    census = _oracle_reach.load_census(repo_root)
    recorded = str(raw["census"]["case_set_sha256"])
    if (
        recorded != census["measured_sha256"]
        or raw["census"].get("taken_unit") != _oracle_reach.TAKEN_UNIT
        or _case_set_sha256(cases) != recorded
        or len(set(cases)) != len(cases)
    ):
        return {"state": "stale", "cases": cases, "masks": {}}
    if not _oracle_reach.census_complete(census):
        return {"state": "census_incomplete", "cases": cases, "masks": {}}
    masks = {str(k): int(str(v), 16) for k, v in raw["routines"].items()}
    return {"state": "current", "cases": cases, "masks": masks}


def reached_keys(
    repo_root: pathlib.Path, pass_cases: set[str] | None = None
) -> tuple[str, dict[str, int], int]:
    """Return the census keys reached by a strict-pass case.

    Args:
        repo_root: Repository root.
        pass_cases: Strict-pass case ids; read from the committed baseline
            (`strict_pass_cases`) when ``None``.

    Returns:
        ``(state, {census key: number of strict-pass cases that executed
        it}, number of census cases that are strict passes)``. Keys no
        strict-pass case executed are left out; every count is zero unless
        the state is ``current``.
    """
    data = load(repo_root)
    if data["state"] != "current":
        return data["state"], {}, 0
    if pass_cases is None:
        pass_cases = strict_pass_cases(repo_root)
    pass_mask = sum(
        1 << i for i, c in enumerate(data["cases"]) if c in pass_cases
    )
    out = {
        k: (m & pass_mask).bit_count()
        for k, m in data["masks"].items()
        if m & pass_mask
    }
    return "current", out, pass_mask.bit_count()
