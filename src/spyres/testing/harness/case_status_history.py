# SPDX-License-Identifier: GPL-3.0-or-later
"""Each harness case's verdict over the committed baseline's history.

The committed baseline ``benchmarks/history_harness/baseline_run_26_4_1.json``
is rewritten by every rebaseline, so its git history holds each case's
verdict at each rebaseline. :func:`build_history` reads that history,
keeping only the commits that changed at least one verdict, and
:func:`render_markdown` turns it and the runtime tracker
``case_timings.toml`` into ``docs/benchmarks/case-status-history.md``.

Nothing is stored besides the page: the history is read from git each time,
so it needs a clone with the baseline's full history, and a shallow clone is
refused (:class:`ShallowCloneError`). The page is not committed: the MkDocs
hook (``scripts/docs/mkdocs_hooks.py``) renders it in every full-history site
build (``#1179``), so no rebaseline has a manual step.
"""

from __future__ import annotations

import itertools
import json
import pathlib
import re
import subprocess
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "BASELINE_REL",
    "TIMINGS_REL",
    "ShallowCloneError",
    "baseline_verdicts",
    "build_history",
    "entry_verdicts",
    "render_markdown",
    "verdict_symbol",
]

BASELINE_REL = pathlib.Path(
    "benchmarks/history_harness/baseline_run_26_4_1.json"
)
TIMINGS_REL = pathlib.Path("benchmarks/history_harness/case_timings.toml")

#: Timeline symbol of each verdict class, by verdict prefix, in legend order.
_SYMBOLS: tuple[tuple[str, str, str], ...] = (
    ("pass (history only)", "H", "`pass (history only)`"),
    ("pass", "P", "`pass`"),
    ("declared gap", "G", "declared gap"),
    ("scaffolding", "S", "pulsation scaffolding"),
    ("fail", "F", "failure (undeclared)"),
    ("inconclusive", "I", "inconclusive (cut off)"),
    ("untested", "U", "untested"),
    ("no reference yet", "N", "no MESA reference yet"),
)
_ABSENT = "."


def verdict_symbol(verdict: str | None) -> str:
    """Return the one-letter timeline symbol of ``verdict``.

    Args:
        verdict: A baseline row's verdict, or ``None`` when the case had no
            row in that baseline.

    Returns:
        The symbol of the first verdict class whose name starts the verdict,
        ``"?"`` for an unknown verdict, ``"."`` for no row.
    """
    if verdict is None:
        return _ABSENT
    for prefix, sym, _ in _SYMBOLS:
        if verdict.startswith(prefix):
            return sym
    return "?"


def baseline_verdicts(payload: Mapping[str, Any]) -> dict[str, str]:
    """Return ``{"suite/case": verdict}`` of a baseline payload."""
    return {
        f"{row['suite']}/{row['case']}": str(row["verdict"])
        for row in payload.get("cases", ())
    }


def _git(repo_root: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


class ShallowCloneError(RuntimeError):
    """The clone lacks the history the page is built from."""


def build_history(repo_root: pathlib.Path) -> dict[str, Any]:
    """Read the verdict history of the committed baseline from git.

    Args:
        repo_root: Repository root, a clone with full history.

    Returns:
        ``{"baseline": path, "entries": [...]}``, oldest entry first. Each
        entry has ``commit`` (12-character hash), ``date`` (author date,
        ``YYYY-MM-DD``), ``ref`` (the ``(#N)`` issue or pull request the
        commit's subject ends with, or ``None``) and ``changes``, the
        verdicts that differ from the previous entry's
        (every verdict for the first entry; ``None`` for a case that lost
        its row). A
        commit is kept only when it changed at least one verdict.

    Raises:
        ShallowCloneError: ``repo_root`` is a shallow clone, whose history
            of the baseline is cut short.
        ValueError: A commit's baseline is not valid JSON with ``suite``,
            ``case`` and ``verdict`` in every row.
        subprocess.CalledProcessError: ``git`` failed (no repository, or a
            commit that deleted the baseline).
    """
    if _git(repo_root, "rev-parse", "--is-shallow-repository").strip() != (
        "false"
    ):
        raise ShallowCloneError(
            f"{repo_root} is a shallow clone; the status history needs the "
            "full history of the baseline (fetch-depth: 0, or "
            "git fetch --unshallow)"
        )
    log = _git(
        repo_root,
        "log",
        "--reverse",
        "--format=%H%x09%ad%x09%s",
        "--date=short",
        "--",
        BASELINE_REL.as_posix(),
    )
    entries: list[dict[str, Any]] = []
    last: dict[str, str] = {}
    for line in log.splitlines():
        sha, date, subject = line.split("\t", 2)
        text = _git(repo_root, "show", f"{sha}:{BASELINE_REL.as_posix()}")
        try:
            verdicts = baseline_verdicts(json.loads(text))
        except (json.JSONDecodeError, KeyError, TypeError) as err:
            raise ValueError(
                f"{BASELINE_REL.as_posix()} at commit {sha[:12]} is not a "
                f"readable baseline: {err}"
            ) from err
        if verdicts == last:
            continue
        entries.append(
            {
                "commit": sha[:12],
                "date": date,
                "ref": _ref_number(subject),
                "changes": _changes(last, verdicts),
            }
        )
        last = verdicts
    return {"baseline": BASELINE_REL.as_posix(), "entries": entries}


_PR_RE = re.compile(r"\(#(\d+)\)\s*$")


def _ref_number(subject: str) -> int | None:
    """Return the ``(#N)`` number a commit subject ends with."""
    m = _PR_RE.search(subject)
    return int(m.group(1)) if m else None


def _changes(
    old: Mapping[str, str], new: Mapping[str, str]
) -> dict[str, str | None]:
    keys = sorted(set(old) | set(new))
    return {k: new.get(k) for k in keys if old.get(k) != new.get(k)}


def entry_verdicts(history: Mapping[str, Any]) -> list[dict[str, str]]:
    """Return the full verdict map after each history entry, oldest first."""
    out: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    for entry in history.get("entries", ()):
        cur = dict(cur)
        for key, verdict in entry["changes"].items():
            if verdict is None:
                cur.pop(key, None)
            else:
                cur[key] = str(verdict)
        out.append(cur)
    return out


def _timings(path: pathlib.Path) -> dict[str, Mapping[str, Any]]:
    """Read the runtime tracker rows by ``suite/case``.

    Raises:
        FileNotFoundError: ``path`` is missing; the page shows its times.
    """
    if not path.is_file():
        raise FileNotFoundError(f"runtime tracker {path} not found")
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return {f"{r['suite']}/{r['case']}": r for r in raw.get("cases", ())}


def _fmt_wall(row: Mapping[str, Any] | None, side: str) -> str:
    if row is None or row.get(f"{side}_wall_sec") is None:
        return "-"
    wall = f"{float(row[f'{side}_wall_sec']):,.0f}"
    # A run that did not finish gives only a lower bound on its time.
    done = row.get(f"{side}_completed", row.get(f"{side}_status") == "ok")
    return wall if done else f">= {wall}"


def _md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_markdown(
    history: Mapping[str, Any],
    timings_path: pathlib.Path,
    *,
    banner: str,
    blob_url: str,
) -> str:
    """Render the per-case status history page.

    Args:
        history: History from :func:`build_history`.
        timings_path: ``case_timings.toml`` (runtime tracker).
        banner: Generated-file comment for the first line.
        blob_url: URL prefix of repository files (``.../blob/main``).

    Returns:
        The Markdown page, ending with a newline.
    """
    entries: Sequence[Mapping[str, Any]] = history.get("entries", ())
    states = entry_verdicts(history)
    timings = _timings(timings_path)
    labels: list[str] = sorted(
        {k for st in states for k in st} | set(timings),
        key=lambda k: (k.split("/")[0], k.split("/")[1].lower()),
    )
    lines = [
        banner,
        "# Per-Case Status History",
        "",
        "Each harness case's verdict at each rebaseline of the committed "
        f"[`{BASELINE_REL.name}`]({blob_url}/{BASELINE_REL.as_posix()}), "
        "read from its git history; the dashboard refresh regenerates this "
        "page after every merge to `main`. A commit appears only when it "
        "changed at least one verdict. Beside "
        "each history are the case's wall times from the runtime tracker "
        f"[`{TIMINGS_REL.name}`]({blob_url}/{TIMINGS_REL.as_posix()}): "
        "MESA `26.4.1` on the reference machine and "
        "SPYRES in strict mode on the campaign runners; `>=` marks a run "
        "that did not finish, whose time is a lower bound.",
        "",
        "Timeline symbols, oldest rebaseline first: "
        + ", ".join(f"`{sym}` {name}" for _, sym, name in _SYMBOLS)
        + f", `{_ABSENT}` no row in that baseline.",
        "",
        "## Rebaselines",
        "",
        "| # | Commit | Date | Issue or PR | Passes | Verdicts changed |",
        "| --: | :-- | :-- | :-- | --: | --: |",
    ]
    for idx, (e, st) in enumerate(zip(entries, states, strict=True), 1):
        repo = blob_url.rsplit("/blob/", 1)[0]
        commit = f"[`{e['commit'][:8]}`]({repo}/commit/{e['commit']})"
        passes = sum(1 for v in st.values() if verdict_symbol(v) == "P")
        ref = (
            f"[#{e['ref']}]({repo}/issues/{e['ref']})"
            if e.get("ref") is not None
            else "-"
        )
        lines.append(
            f"| {idx} | {commit} | {e.get('date') or '-'} | {ref} | "
            f"{passes} | {len(e['changes'])} |"
        )
    lines += [
        "",
        "## Cases",
        "",
        "`Changes` counts the rebaselines at which the verdict changed.",
        "",
        "| Suite | Case | Current verdict | Timeline | Changes | "
        "MESA wall (s) | SPYRES wall (s) |",
        "| :-- | :-- | :-- | :-- | --: | --: | --: |",
    ]
    for label in labels:
        suite, case = label.split("/", 1)
        seq = [st.get(label) for st in states]
        changes = sum(1 for a, b in itertools.pairwise(seq) if a != b)
        current = seq[-1] if seq else None
        timeline = "".join(verdict_symbol(v) for v in seq)
        row = timings.get(label)
        lines.append(
            f"| `{suite}` | `{case}` | {_md(current) if current else '-'} | "
            f"`{timeline or '-'}` | {changes} | {_fmt_wall(row, 'mesa')} | "
            f"{_fmt_wall(row, 'flex')} |"
        )
    return "\n".join(lines) + "\n"
