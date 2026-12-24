# SPDX-License-Identifier: GPL-3.0-or-later
"""Read what a frozen-engine run reports about itself (``I0.4``, ``#2214``).

Three sources, all read after the run, none requiring changes to the
engine:

- **History files** (``LOGS/history.data`` and friends, MESA format): one
  row per step when the run records every step, which ``spyres trace``
  does unless ``--respect-intervals`` is passed. :func:`history_totals`
  totals the work columns: rows (steps), ``num_iters`` (Newton iterations
  of the accepted try, per step; summed), ``num_retries`` (cumulative
  over the run; last value), ``num_zones`` (mean and maximum) and the
  zone-iterations ``sum(num_zones * num_iters)``, the cost model's unit.
- **The ``show_times`` table**: the ported MESA component timers print a
  table of self-times (s) per bucket (``eos``, ``net``, ``matrix``, ...) at
  the end of a run when the inlist sets ``first_model_for_timing``.
  :func:`parse_show_times` reads every such table from the captured
  standard output.
- **The run summary line** ``runtime (minutes), retries, steps``, printed
  once per stage; :func:`parse_run_summaries` reads them all.
"""

from __future__ import annotations

import math
import pathlib
import re
from typing import Any

#: Integer header lines of the ``show_times`` table.
SHOW_TIMES_COUNTS = (
    "nz",
    "nvar_total",
    "total_num_solver_iterations",
    "timing_num_get_eos_calls",
    "timing_num_solve_eos_calls",
    "timing_num_get_kap_calls",
    "threads",
)

_COUNT_RE = re.compile(r"^\s*(?P<key>[A-Za-z_][\w .+-]*?)\s+(?P<n>-?\d+)\s*$")
_BUCKET_RE = re.compile(
    r"^\s*(?P<name>[a-z][a-z0-9_]*)\s+(?P<s>-?\d+\.\d{3}|\*{9})"
    r"\s*(?P<f>-?\d+\.\d{3}|\*{9})\s*$"
)
_SUMMARY_RE = re.compile(
    r"runtime \(minutes\), retries, steps\s+(?P<min>\S+)\s+(?P<retries>\d+)"
    r"\s+(?P<steps>\d+)"
)


def read_history(path: pathlib.Path) -> tuple[list[str], list[list[str]]]:
    """Read the column names and data rows of a MESA history file.

    The layout is: column numbers, header names, header values, a blank
    line, column numbers, column names, then one row per line.

    Args:
        path: The history file.

    Returns:
        ``(column names, rows of string tokens)``.

    Raises:
        ValueError: If the file is shorter than the six header lines or a
            row has the wrong number of tokens.
    """
    lines = path.read_text().splitlines()
    if len(lines) < 6:
        raise ValueError(f"{path}: not a MESA history file")
    names = lines[5].split()
    rows = []
    for i, line in enumerate(lines[6:], start=7):
        tokens = line.split()
        if not tokens:
            continue
        if len(tokens) != len(names):
            raise ValueError(
                f"{path}:{i}: {len(tokens)} values for {len(names)} columns"
            )
        rows.append(tokens)
    return names, rows


def _number(token: str) -> float:
    return float(token.replace("D", "E").replace("d", "e"))


def history_totals(path: pathlib.Path) -> dict[str, Any]:
    """Total the work columns of one history file.

    Args:
        path: The history file.

    Returns:
        ``rows``, ``first_model`` and ``last_model`` always, plus, when
        the columns exist, ``iterations`` (sum of ``num_iters``),
        ``retries`` (last ``num_retries``), ``mean_zones`` and
        ``max_zones`` (of ``num_zones``) and ``zone_iterations``.
    """
    names, rows = read_history(path)
    col = {n: i for i, n in enumerate(names)}

    def values(name: str) -> list[float] | None:
        if name not in col or not rows:
            return None
        return [_number(r[col[name]]) for r in rows]

    models = values("model_number")
    out: dict[str, Any] = {
        "rows": len(rows),
        "first_model": int(models[0]) if models else None,
        "last_model": int(models[-1]) if models else None,
    }
    iters = values("num_iters")
    zones = values("num_zones")
    retries = values("num_retries")
    if iters is not None:
        out["iterations"] = int(math.fsum(iters))
    if retries is not None:
        out["retries"] = int(retries[-1])
    if zones is not None:
        out["mean_zones"] = math.fsum(zones) / len(zones)
        out["max_zones"] = int(max(zones))
    if iters is not None and zones is not None:
        out["zone_iterations"] = int(
            math.fsum(z * n for z, n in zip(zones, iters, strict=True))
        )
    return out


def find_histories(out_dir: pathlib.Path) -> list[pathlib.Path]:
    """Return the history files a run wrote, primary file first.

    Per-stage snapshots under ``stage_logs/`` are left out, as the
    upstream-history harness does. The primary file is
    ``LOGS/history.data`` when present, then ``binary_history.data``.

    Args:
        out_dir: The run's output directory.

    Returns:
        Paths sorted with the primary file first, then by path.
    """
    found = [
        p
        for pattern in ("history.data", "binary_history.data")
        for p in out_dir.rglob(pattern)
        if "stage_logs" not in p.relative_to(out_dir).parts
    ]

    def rank(p: pathlib.Path) -> tuple[int, str]:
        rel = p.relative_to(out_dir).as_posix()
        if rel == "LOGS/history.data":
            return (0, rel)
        return (1 if p.name == "binary_history.data" else 2, rel)

    return sorted(set(found), key=rank)


def parse_show_times(text: str) -> list[dict[str, Any]]:
    """Read every ``show_times`` table from a run's standard output.

    Args:
        text: Captured standard output.

    Returns:
        One ``{"counts": {...}, "seconds": {...}, "fractions": {...}}`` per
        table, in output order. ``seconds`` maps bucket name to self-time
        (s), including ``total``; overflowed fields (asterisks) are left
        out.
    """
    tables: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in text.splitlines():
        m = _COUNT_RE.match(line)
        if m:
            key = m["key"].strip()
            if key == "nz":
                cur = {"counts": {}, "seconds": {}, "fractions": {}}
                tables.append(cur)
            if cur is not None and (
                key in SHOW_TIMES_COUNTS or key.endswith(" species")
            ):
                cur["counts"][key] = int(m["n"])
            continue
        b = _BUCKET_RE.match(line)
        if cur is not None and b and not b["s"].startswith("*"):
            cur["seconds"][b["name"]] = float(b["s"])
            if not b["f"].startswith("*"):
                cur["fractions"][b["name"]] = float(b["f"])
    return tables


def sum_show_times(tables: list[dict[str, Any]]) -> dict[str, float]:
    """Sum bucket self-times (s) over several ``show_times`` tables."""
    total: dict[str, float] = {}
    for t in tables:
        for name, s in t["seconds"].items():
            total[name] = total.get(name, 0.0) + s
    return total


def parse_run_summaries(text: str) -> list[dict[str, Any]]:
    """Read every ``runtime (minutes), retries, steps`` line.

    Args:
        text: Captured standard output.

    Returns:
        One ``{"minutes", "retries", "steps"}`` per line, in order.
    """
    return [
        {
            "minutes": float(m["min"]),
            "retries": int(m["retries"]),
            "steps": int(m["steps"]),
        }
        for m in _SUMMARY_RE.finditer(text)
    ]


__all__ = [
    "SHOW_TIMES_COUNTS",
    "find_histories",
    "history_totals",
    "parse_run_summaries",
    "parse_show_times",
    "read_history",
    "sum_show_times",
]
