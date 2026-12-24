# SPDX-License-Identifier: GPL-3.0-or-later
"""Timing records (``spyres-lab-time/1``) as JSON and Markdown (``I0.4``).

A record holds the host description and one entry per timing series (see
:func:`spyres.lab.timing.harness.time_series`). The JSON is the complete
record; the Markdown is a summary for reading. Records are local working
files: they hold machine paths and are not committed.
"""

from __future__ import annotations

import json
import os
import pathlib
import platform
from typing import Any

from spyres.lab import ledger as lg

#: Schema tag of a timing record.
SCHEMA = "spyres-lab-time/1"


def host_info() -> dict[str, Any]:
    """Describe the machine without naming it.

    Returns:
        CPU model, CPU count, total memory (MiB), OS and kernel release.
    """
    model = None
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem = None
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem = float(line.split()[1]) / 1024.0
                break
    except OSError:
        pass
    return {
        "cpu_model": model,
        "cpu_count": os.cpu_count(),
        "mem_total_mib": mem,
        "system": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
    }


def make_record(series: list[dict[str, Any]]) -> dict[str, Any]:
    """Wrap timing series into a record.

    Args:
        series: Series records from ``time_series``.

    Returns:
        The record.
    """
    return {
        "schema": SCHEMA,
        "created_at": lg.utc_now(),
        "git_commit": lg.current_git_commit(),
        "host": host_info(),
        "series": series,
    }


def _fmt(x: Any, spec: str = ".3f") -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return format(x, spec)
    return str(x)


def _series_md(s: dict[str, Any]) -> list[str]:
    out = [
        f"## `{s['suite']}/{s['case']}` at {s['threads']} thread(s)",
        "",
    ]
    if s["refused"]:
        reasons = "; ".join(s["refusal"]["busy_reasons"])
        out += [
            f"Refused before repeat {s['refusal']['repeat']}: the machine "
            f"is busy ({reasons}). Pass `--allow-busy` to time anyway.",
            "",
        ]
    if s.get("error"):
        out += [f"Stopped: {s['error']}.", ""]
    if s["runs"]:
        out += [
            "| Repeat | Status | Wall (s) | CPU (s) | Peak RSS (MiB) "
            "| Steps | Iterations | Retries | Load (1 min) |",
            "| --: | :-- | --: | --: | --: | --: | --: | --: | --: |",
        ]
        for r in s["runs"]:
            m, c = r["metrics"], r["cost"] or {}
            out.append(
                f"| {m['repeat']} | {r['exit_status']} | "
                f"{_fmt(m.get('wall_s'))} | {_fmt(m.get('cpu_s'))} | "
                f"{_fmt(_mib(m.get('peak_rss_kib')), '.0f')} | "
                f"{_fmt(c.get('steps'))} | {_fmt(c.get('iterations'))} | "
                f"{_fmt(c.get('retries'))} | "
                f"{_fmt(m['load']['loadavg'][0], '.2f')} |"
            )
        out.append("")
    wall = s["spread"]["wall_s"]
    if wall is not None:
        cv = wall["cv"]
        out += [
            f"Wall time over {wall['n']} run(s): mean "
            f"{_fmt(wall['mean'])} s, standard deviation "
            f"{_fmt(wall['sd'])} s, coefficient of variation "
            f"{'n/a' if cv is None else f'{100.0 * cv:.2f}%'}. "
            f"Repeatable (CV < 5%): {_fmt(s['repeatable'])}.",
            "",
        ]
    timers = [
        r["metrics"]["timers"] for r in s["runs"] if r["metrics"]["timers"]
    ]
    if timers:
        names = sorted(timers[0], key=lambda k: -timers[0][k])
        out += [
            "Component self-times from `show_times` (s), per run:",
            "",
            "| Bucket | "
            + " | ".join(str(i) for i in range(len(timers)))
            + " |",
            "| :-- |" + " --: |" * len(timers),
        ]
        for n in names:
            vals = " | ".join(_fmt(t.get(n)) for t in timers)
            out.append(f"| {n} | {vals} |")
        out.append("")
    return out


def _mib(kib: Any) -> float | None:
    return None if kib is None else float(kib) / 1024.0


def render_markdown(record: dict[str, Any]) -> str:
    """Render a record as a Markdown summary.

    Args:
        record: The record from :func:`make_record`.

    Returns:
        Markdown text.
    """
    h = record["host"]
    lines = [
        "# Frozen-engine timing",
        "",
        f"Recorded {record['created_at']} at commit "
        f"`{record['git_commit']}` on {h['cpu_model']} "
        f"({h['cpu_count']} CPUs). Times are measured from outside the "
        "engine process.",
        "",
    ]
    for s in record["series"]:
        lines += _series_md(s)
    return "\n".join(lines)


def write_record(
    record: dict[str, Any],
    json_path: pathlib.Path | None,
    md_path: pathlib.Path | None,
) -> None:
    """Write the record as JSON and/or Markdown.

    Args:
        record: The record.
        json_path: JSON destination, or None.
        md_path: Markdown destination, or None.
    """
    if json_path is not None:
        json_path.write_text(
            json.dumps(record, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    if md_path is not None:
        md_path.write_text(render_markdown(record), encoding="utf-8")


__all__ = [
    "SCHEMA",
    "host_info",
    "make_record",
    "render_markdown",
    "write_record",
]
