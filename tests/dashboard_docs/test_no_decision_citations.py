# SPDX-License-Identifier: GPL-3.0-or-later
"""Tracked text files cite GitHub issues, not decision-log numbers.

Decision rationale lives in the maintainers' local decision log and in the
issues that carry each change. Code, documentation, and rules cite the issue
number. This module fails when a tracked text file still points at a numbered
decision entry, at the removed decision file, or at a whole-repository audit
finding identifier.
"""

from __future__ import annotations

import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

# Built from pieces so that this file does not match its own patterns.
_WORD = "DECI" + "SIONS"
_NUMBERED = re.compile(_WORD + r"[ `]*-?#\d")
_FILE = re.compile(_WORD + r"\.md")
_AUDIT_ID = re.compile(r"\b[TCFNG][1-4]-\d+[a-z]?\b")

# Mirrors of GitHub data that keep issue titles verbatim.
_EXEMPT: frozenset[str] = frozenset(
    {
        "tests/dashboard_docs/test_no_decision_citations.py",
        "benchmarks/dashboard/github_snapshot.json",
    }
)


def _tracked_text_files() -> list[tuple[str, str]]:
    """Return `(relative path, text)` for every tracked UTF-8 text file.

    Returns:
        Pairs for tracked files that decode as UTF-8, excluding the
        exempt paths.

    Raises:
        subprocess.CalledProcessError: If `git ls-files` fails.
    """
    raw = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    out: list[tuple[str, str]] = []
    for rel in filter(None, raw.split("\0")):
        path = REPO_ROOT / rel
        if rel in _EXEMPT or not path.is_file() or path.is_symlink():
            continue
        try:
            out.append((rel, path.read_text(encoding="utf-8")))
        except UnicodeDecodeError:
            continue
    return out


def _offences(pattern: re.Pattern[str]) -> list[str]:
    """List `path:line` locations whose text matches `pattern`.

    Args:
        pattern: Regular expression searched on every line.

    Returns:
        Sorted `path:line` strings, one per offending line.
    """
    hits: list[str] = []
    for rel, text in _tracked_text_files():
        for lno, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                hits.append(f"{rel}:{lno}")
    return sorted(hits)


def test_no_numbered_decision_citations_in_tracked_files() -> None:
    """No tracked text file cites a numbered decision entry."""
    hits = _offences(_NUMBERED)
    assert not hits, f"Cite the GitHub issue instead, at: {hits[:20]}"


def test_no_references_to_the_removed_decision_file() -> None:
    """No tracked text file links the removed decision file."""
    hits = _offences(_FILE)
    assert not hits, f"The decision file is no longer tracked: {hits[:20]}"


def test_no_audit_finding_identifiers_in_tracked_files() -> None:
    """No tracked text file cites an audit finding identifier."""
    hits = _offences(_AUDIT_ID)
    assert not hits, f"Cite the GitHub issue instead, at: {hits[:20]}"
