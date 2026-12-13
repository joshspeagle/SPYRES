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
  differ from the ones the entry was measured with, a measured source's
  reference file no longer has the recorded SHA-256, or the report was
  judged against a census other than the committed one (``stale``);
* no source has measured reach, for example a replay or checksum reference
  with no Fortran driver (``unmeasured``);
* the census (``benchmarks/dashboard/reach/census.toml``) does not cover
  every case of the target set, the case manifest, so no routine has yet
  been judged against all the cases (``census_incomplete``, provisional).

``census.toml`` is written by ``oracle_reach.py census`` and lists the target
case ids, the finished ones and a hash of them; each report records the same
hash, so a report measured on a different census is stale in CI.
"""

from __future__ import annotations

import hashlib
import pathlib
import tomllib
from collections.abc import Callable
from typing import Any

REACH_RELDIR = "benchmarks/dashboard/reach"
# Files of the reach directory that are not per-module reach reports.
NOT_REPORTS = ("census.toml", "case_reached.toml")
# Unit of every committed case-taken line set (`#174`): census hits on body
# statements only, never on a routine's header, closing ``end``, ``use``
# lines or declarations. A report or map in another unit is stale.
TAKEN_UNIT = "body_statements"


def load_reports(repo_root: pathlib.Path) -> list[dict[str, Any]]:
    """Return every parsed reach report (empty when none are committed)."""
    root = repo_root / REACH_RELDIR
    if not root.is_dir():
        return []
    out = []
    for path in sorted(root.glob("*.toml")):
        if path.name in NOT_REPORTS:
            continue
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        data["_module"] = path.stem
        out.append(data)
    return out


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


CENSUS_RELPATH = f"{REACH_RELDIR}/census.toml"
REASONS = (
    "missing",
    "stale",
    "unmeasured",
    "unreached",
    "census_incomplete",
)


def load_census(repo_root: pathlib.Path) -> dict[str, Any]:
    """Return the committed census summary (empty target when absent)."""
    path = repo_root / CENSUS_RELPATH
    if not path.is_file():
        return {
            "target": [],
            "measured": [],
            "measured_sha256": "",
            "missing": [],
            "provenance": [],
        }
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    data: dict[str, Any] = dict(raw["census"])
    data["missing"] = sorted(set(data["target"]) - set(data["measured"]))
    data["provenance"] = list(raw.get("provenance", ()))
    return data


def census_complete(census: dict[str, Any]) -> bool:
    """True when every case of the target set has a finished gcov run."""
    return bool(census["target"]) and not census["missing"]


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
        A mapping from each demoted id to one of ``REASONS``, tested in this
        order: ``missing`` (no reach entry), ``stale`` (source list, a
        reference SHA-256, or the report's census differs from the committed
        ones, or its case-taken unit is not body statements),
        ``unmeasured`` (no source has measured reach, so no oracle row is
        shown to reach the routine at all), ``unreached`` (case-taken
        lines no source reaches), ``census_incomplete`` (the entry is fine
        but the census it was judged against does not yet cover every case
        of the target set; the id is provisional until it does).
    """
    entries: dict[str, list[tuple[str, str | None, dict[str, Any]]]] = {}
    source_shas: dict[str, set[str]] = {}
    for rep in load_reports(repo_root):
        for src in rep.get("source", []):
            source_shas.setdefault(src["reference"], set()).add(
                src["reference_sha256"]
            )
        csha = rep["census"]["case_set_sha256"]
        unit = rep["census"].get("taken_unit")
        for ent in rep.get("routine", []):
            entries.setdefault(ent["id"], []).append((csha, unit, ent))
    census = load_census(repo_root)
    complete = census_complete(census)
    out: dict[str, str] = {}
    refs = exact_refs() if entries else {}
    for rid in sorted(exact_ids):
        items = entries.get(rid)
        if not items:
            out[rid] = "missing"
            continue
        measured = set().union(*(e["sources"] for *_, e in items))
        unmeasured = set().union(*(e["unmeasured_sources"] for *_, e in items))
        listed = measured | unmeasured
        stale = listed != refs.get(rid, set())
        stale = stale or any(
            csha != census["measured_sha256"] or unit != TAKEN_UNIT
            for csha, unit, _ in items
        )
        for ref in measured:
            if ":" in ref:  # bundle member: pinned by the MESA tag, no file
                continue
            path = repo_root / ref
            stale = stale or (
                not path.is_file() or source_shas.get(ref) != {_sha(path)}
            )
        if stale:
            out[rid] = "stale"
        elif not measured:
            out[rid] = "unmeasured"
        else:
            bad_count = any(
                e["unreached_count"] != len(e["unreached"]) for *_, e in items
            )
            unreached = set.intersection(
                *(set(e["unreached"]) for *_, e in items)
            )
            if bad_count or unreached:
                out[rid] = "unreached"
            elif not complete:
                out[rid] = "census_incomplete"
    return out


def zero_taken_ids(repo_root: pathlib.Path) -> set[str]:
    """Ids whose entry shows no case-taken line (credited with nothing to
    reach)."""
    return {
        ent["id"]
        for rep in load_reports(repo_root)
        for ent in rep.get("routine", [])
        if ent["case_taken_count"] == 0
    }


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
