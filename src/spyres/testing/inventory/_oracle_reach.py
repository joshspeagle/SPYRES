# SPDX-License-Identifier: GPL-3.0-or-later
"""Reach gate for exact-oracle credit (`#1520`).

A routine counts as ``oracle_exact`` only when its oracle rows are shown to
reach every line the MESA ``26.4.1`` gcov census says the cases execute in it.
The evidence is a committed reach report per module,
``benchmarks/dashboard/reach/<module>.toml``, written by
``benchmarks/fortran_mesa/coverage/oracle_reach.py``. A routine is *demoted*
(reported as ``oracle_exact_unreached``, not counted exact) when:

* no report has an entry for it (``missing``);
* its entry lists case-taken lines that no measured source reaches
  (``unreached``);
* its entry is stale: the exact references that credit it in the taxonomy
  differ from the ones the entry was measured with, or a measured source's
  reference file no longer has the recorded SHA-256 (``stale``).

The census each report was judged against (case count and case-set hash) is
published in the routine table header. Whether the census has grown since is
checked by ``oracle_reach.py check``, which needs the local census.
"""

from __future__ import annotations

import hashlib
import pathlib
import tomllib
from collections.abc import Callable
from typing import Any

REACH_RELDIR = "benchmarks/dashboard/reach"


def load_reports(repo_root: pathlib.Path) -> list[dict[str, Any]]:
    """Return every parsed reach report (empty when none are committed)."""
    root = repo_root / REACH_RELDIR
    if not root.is_dir():
        return []
    out = []
    for path in sorted(root.glob("*.toml")):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        data["_module"] = path.stem
        out.append(data)
    return out


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def demotions(
    repo_root: pathlib.Path,
    exact_ids: set[str],
    exact_refs: Callable[[], dict[str, set[str]]],
) -> dict[str, str]:
    """Return ``{routine id: reason}`` for exact ids that fail the reach gate.

    Args:
        repo_root: Repository root.
        exact_ids: Verified exact-oracle routine ids.
        exact_refs: Returns, for each routine id, the ``reference`` strings of
            the ``precision = "exact"`` taxonomy entries that list it (called
            only when a reach entry exists to be compared).

    Returns:
        A mapping from each demoted id to ``missing``, ``unreached`` or
        ``stale``.
    """
    entries: dict[str, dict[str, Any]] = {}
    source_sha: dict[str, str] = {}
    for rep in load_reports(repo_root):
        for src in rep.get("source", []):
            source_sha[src["reference"]] = src["reference_sha256"]
        for ent in rep.get("routine", []):
            entries[ent["id"]] = ent
    out: dict[str, str] = {}
    refs = exact_refs() if entries else {}
    for rid in sorted(exact_ids):
        ent = entries.get(rid)
        if ent is None:
            out[rid] = "missing"
            continue
        measured = set(ent["sources"])
        listed = measured | set(ent["unmeasured_sources"])
        stale = listed != refs.get(rid, set())
        for ref in measured:
            if ":" in ref:  # bundle member: pinned by the MESA tag, no file
                continue
            path = repo_root / ref
            stale = stale or (
                not path.is_file() or _sha(path) != source_sha.get(ref)
            )
        if stale:
            out[rid] = "stale"
        elif (
            ent["unreached_count"] != len(ent["unreached"])
            or ent["unreached_count"]
        ):
            out[rid] = "unreached"
    return out


def census_summary(repo_root: pathlib.Path) -> list[dict[str, Any]]:
    """Return the census each report was judged against, for the header."""
    return [
        {
            "module": rep["_module"],
            "cases": rep["census"]["cases"],
            "case_set_sha256": rep["census"]["case_set_sha256"],
        }
        for rep in load_reports(repo_root)
    ]
