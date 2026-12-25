#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Require a green verification campaign for a final release tag (``#2241``).

The gate passes when a green ``campaign.yml`` run exists either

1. on the tagged commit itself, or
2. on an ancestor of it, if every file changed since is a test, a document,
   a version number, or a record listed in this module.

Everything not listed, including an unreadable or unparsable version file,
requires a new campaign. The release workflow and this script are listed
because they build and check the release without being a campaign input; a
release candidate tag exercises them.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any

CAMPAIGN_GATE_JOB = "Bijective Known-Gaps & Level-2 Module Hex Gates"

ALLOWED_FILES = frozenset(
    {
        ".github/workflows/release.yml",
        "CHANGELOG.md",
        "CITATION.cff",
        "CLAUDE.md",
        "README.md",
        "RELEASING.md",
        "scripts/ci/release_campaign_gate.py",
    }
)
ALLOWED_DIRS = (".claude/rules", "benchmarks/dashboard", "docs", "notes")
# Case hooks and test code that campaigns run or read.
CAMPAIGN_INPUT_DIRS = ("tests/case_extras", "tests/fixtures")
VERSION_FILES = frozenset(
    {"Cargo.lock", "Cargo.toml", "pyproject.toml", "src/spyres/__init__.py"}
)

_VERSION_LINE = {
    "Cargo.toml": re.compile(r'(?m)^version = "[^"]*"$'),
    "pyproject.toml": re.compile(r'(?m)^version = "[^"]*"$'),
    "src/spyres/__init__.py": re.compile(r'(?m)^__version__: str = "[^"]*"$'),
}


def _is_under(path: str, directory: str) -> bool:
    return PurePosixPath(path).is_relative_to(directory)


def is_test_or_document(path: str) -> bool:
    """Return whether ``path`` can change without a new campaign.

    Args:
        path: Repository-relative POSIX path.

    Returns:
        ``True`` for listed documents, records, and test-only files.
    """
    if any(_is_under(path, d) for d in CAMPAIGN_INPUT_DIRS):
        return False
    if path in ALLOWED_FILES or any(_is_under(path, d) for d in ALLOWED_DIRS):
        return True
    parts = PurePosixPath(path).parts
    if parts[0] == "tests":
        return True
    return len(parts) > 3 and parts[0] == "crates" and parts[2] == "tests"


def _lock_without_workspace_versions(text: str) -> dict[str, Any]:
    lock = tomllib.loads(text)
    for package in lock.get("package", []):
        if "source" not in package:
            package["version"] = "*"
    return lock


def only_version_changed(path: str, old: str, new: str) -> bool:
    """Return whether two texts of a version file differ only in the version.

    Args:
        path: One of :data:`VERSION_FILES`.
        old: Text at the campaign commit.
        new: Text at the tagged commit.

    Returns:
        ``True`` if nothing but the workspace version differs.
    """
    if path == "Cargo.lock":
        try:
            return _lock_without_workspace_versions(
                old
            ) == _lock_without_workspace_versions(new)
        except (tomllib.TOMLDecodeError, KeyError, TypeError):
            return False
    pattern = _VERSION_LINE[path]
    if len(pattern.findall(old)) != 1 or len(pattern.findall(new)) != 1:
        return False
    return pattern.sub("VERSION", old) == pattern.sub("VERSION", new)


def blocking_changes(
    paths: list[str],
    read_old: Callable[[str], str | None],
    read_new: Callable[[str], str | None],
) -> list[str]:
    """List the changed files that require a new campaign.

    Args:
        paths: Changed repository-relative paths.
        read_old: Returns a file's text at the campaign commit, or ``None``.
        read_new: Returns a file's text at the tagged commit, or ``None``.

    Returns:
        Sorted paths that are neither listed nor a pure version change.
    """
    blocking = []
    for path in paths:
        if is_test_or_document(path):
            continue
        if path in VERSION_FILES:
            old, new = read_old(path), read_new(path)
            if (
                old is not None
                and new is not None
                and only_version_changed(path, old, new)
            ):
                continue
        blocking.append(path)
    return sorted(blocking)


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True)


def _show(commit: str) -> Callable[[str], str | None]:
    def read(path: str) -> str | None:
        try:
            return _git("show", f"{commit}:{path}")
        except (subprocess.CalledProcessError, UnicodeDecodeError):
            return None

    return read


def _is_ancestor(commit: str, sha: str) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, sha],
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


def _gh_json(endpoint: str) -> dict[str, Any]:
    out = subprocess.check_output(["gh", "api", endpoint], text=True)
    data: dict[str, Any] = json.loads(out)
    return data


def _has_green_gate_job(repo: str, run_id: int) -> bool:
    jobs = _gh_json(
        f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100"
    ).get("jobs", [])
    return any(
        j.get("name") == CAMPAIGN_GATE_JOB
        and j.get("status") == "completed"
        and j.get("conclusion") == "success"
        for j in jobs
    )


def find_campaign(repo: str, sha: str) -> tuple[dict[str, Any] | None, str]:
    """Find a green campaign run that covers ``sha``.

    Args:
        repo: ``owner/name`` of the repository.
        sha: Full SHA of the tagged commit.

    Returns:
        The run and how it covers the commit, or ``None`` and the reasons
        why no run does.
    """
    base = f"repos/{repo}/actions/workflows/campaign.yml/runs"
    exact = _gh_json(f"{base}?head_sha={sha}&per_page=20")["workflow_runs"]
    recent = _gh_json(f"{base}?status=success&per_page=50")["workflow_runs"]
    reasons = []
    for run in [*exact, *recent]:
        head = str(run["head_sha"])
        if run.get("status") != "completed" or (
            run.get("conclusion") != "success"
        ):
            continue
        if head != sha:
            if not _is_ancestor(head, sha):
                continue
            changed = _git(
                "diff", "--name-only", "--no-renames", "-z", head, sha
            )
            paths = [p for p in changed.split("\0") if p]
            blocking = blocking_changes(paths, _show(head), _show(sha))
            if blocking:
                reasons.append(
                    f"run {run['id']} on {head[:9]}: {len(blocking)} changed "
                    f"file(s) need a new campaign, e.g. {blocking[:5]}"
                )
                continue
            how = (
                f"on ancestor {head}; {len(paths)} file(s) changed since, "
                "all tests, documents, version numbers or listed records"
            )
        else:
            how = "on the tagged commit"
        if _has_green_gate_job(repo, int(run["id"])):
            return run, how
        reasons.append(f"run {run['id']}: no passing {CAMPAIGN_GATE_JOB!r}")
    if not reasons:
        return None, "no green campaign on an ancestor"
    more = f"; and {len(reasons) - 3} older run(s)" if len(reasons) > 3 else ""
    return None, "; ".join(reasons[:3]) + more


def main(argv: list[str] | None = None) -> int:
    """Run the gate and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--sha", required=True)
    args = parser.parse_args(argv)
    run, detail = find_campaign(args.repo, args.sha)
    if run is None:
        print(
            f"::error::No green campaign.yml run covers {args.sha}: {detail}",
            file=sys.stderr,
        )
        return 1
    print(f"Green campaign run {run['id']} ({run['html_url']}) {detail}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
