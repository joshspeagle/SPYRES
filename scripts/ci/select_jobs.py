#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Decide which CI job groups a pull request needs from its changed paths.

The rule is conservative. Every job group runs unless every changed file
falls into one of three narrow classes whose effect is known:

- documentation: ``docs/``, ``notes/``, top-level ``*.md``, ``mkdocs.yml``,
  and the rule files under ``.claude/`` and ``.agents/``;
- Python tests: ``*.py`` files under ``tests/`` (not ``tests/fixtures/``,
  which Rust tests also read);
- Rust tests: files under ``crates/<crate>/tests/``.

Rust library source (``crates/<crate>/src/``, except the PyO3 bridge) runs
the Rust and engine groups but not the Python suites (#682). A
change to anything else (Python library code, the bridge, build files,
``benchmarks/``, ``scripts/``, workflows, fixtures) runs every group, and so
does every pull request from a ``train-*`` branch. A push to ``main`` and a
manual run also run every group, so a job skipped on a pull request still
runs on ``main`` after the merge.

In addition, ``frozen_gates`` becomes ``true`` on any pull request that
touches the shared workspace (``Cargo.toml``, ``Cargo.lock``,
``rust-toolchain.toml``, ``clippy.toml``, ``.clippy.toml``,
``pyproject.toml``, ``build.rs``, ``.cargo/``), the freeze-gate wiring
(``.github/workflows/ci.yml``, ``scripts/ci/select_jobs.py``,
``scripts/ci/check_freeze.py``),
``.claude/rules/verification-and-governance.md``, any crate manifest or
``build.rs``, ``crates/spyres-math/tests/math/routing_governance.rs``, or
any non-test file of a frozen or shared crate listed in
``.claude/rules/verification-and-governance.md`` (``#2209``), as well as on
``train-*`` branches, ``tier=t1`` dispatches, and empty PR diffs.

The ``docs`` job (lint, type checks, generated-page checks, the freeze guard,
the known-gaps gate and the documentation build) always runs and is not
listed here.
"""

from __future__ import annotations

import argparse
import fnmatch
import functools
import pathlib
import re
import sys
from collections.abc import Collection
from pathlib import PurePosixPath

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RULES_RELPATH = pathlib.Path(".claude/rules/verification-and-governance.md")
FROZEN_GOVERNANCE_TEST = "crates/spyres-math/tests/math/routing_governance.rs"
GROUPS = ("rust", "python", "engine_runs", "frozen_gates")

_DOC_GLOBS = (
    "docs/*",
    "notes/*",
    "*.md",
    "mkdocs.yml",
    ".claude/*",
    ".agents/*",
    "LICENSE",
    "CITATION.cff",
)
_WORKSPACE_FILES = frozenset(
    {
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "clippy.toml",
        ".clippy.toml",
        "pyproject.toml",
        "build.rs",
        ".github/workflows/ci.yml",
        "scripts/ci/select_jobs.py",
        "scripts/ci/check_freeze.py",
    }
)
_CRATE_NAME_RE = re.compile(r"`(spyres-[a-z0-9-]+)`")


def _normalize_posix(path: str) -> str:
    parts = [p for p in PurePosixPath(path).parts if p not in ("", ".")]
    return "/".join(parts)


def parse_crate_lists(
    rules_text: str,
) -> tuple[frozenset[str], frozenset[str]]:
    """Parse frozen and shared crate names from the governance rules text.

    Args:
        rules_text: Contents of ``verification-and-governance.md``.

    Returns:
        Tuple ``(frozen_crates, shared_crates)``.

    Raises:
        ValueError: If either crate list is missing, empty, or overlapping.
    """
    for line in rules_text.splitlines():
        if not line.startswith("- **Frozen crates**"):
            continue
        if "Their sources" not in line or "Shared crates" not in line:
            raise ValueError(
                "Frozen crates bullet missing 'Their sources' or "
                "'Shared crates' delimiter"
            )
        frozen_part = line.split("Their sources", 1)[0]
        shared_part = line.split("Shared crates", 1)[1].split(".", 1)[0]
        frozen = frozenset(_CRATE_NAME_RE.findall(frozen_part))
        shared = frozenset(_CRATE_NAME_RE.findall(shared_part))
        if not frozen:
            raise ValueError("Frozen crates bullet lists zero frozen crates")
        if not shared:
            raise ValueError("Frozen crates bullet lists zero shared crates")
        overlap = sorted(frozen & shared)
        if overlap:
            raise ValueError(
                f"Crates listed as both frozen and shared: {overlap}"
            )
        return frozen, shared
    raise ValueError(
        "No '- **Frozen crates**' bullet found in governance rules"
    )


@functools.lru_cache(maxsize=1)
def _default_crate_lists() -> tuple[frozenset[str], frozenset[str]]:
    rules_path = REPO_ROOT / RULES_RELPATH
    return parse_crate_lists(rules_path.read_text(encoding="utf-8"))


def triggers_frozen_gates(
    path: str,
    *,
    frozen_crates: Collection[str],
    shared_crates: Collection[str],
) -> bool:
    """Return whether changing ``path`` requires running all frozen gates.

    Args:
        path: Repository-relative POSIX path.
        frozen_crates: Names of the frozen crates.
        shared_crates: Names of the shared crates.

    Returns:
        ``True`` when the change can affect frozen-engine behaviour or build.
    """
    norm = _normalize_posix(path)
    if norm in _WORKSPACE_FILES or norm.startswith(".cargo/"):
        return True
    if norm == RULES_RELPATH.as_posix():
        return True
    if norm == FROZEN_GOVERNANCE_TEST:
        return True
    parts = norm.split("/")
    if parts[0] != "crates":
        return False
    if parts[-1] == "build.rs":
        return True
    if len(parts) == 3 and parts[2] == "Cargo.toml":
        return True
    if len(parts) >= 3 and parts[1] in (
        set(frozen_crates) | set(shared_crates)
    ):
        return parts[2] != "tests"
    return False


def classify(path: str) -> str:
    """Return ``docs``, ``py_tests``, ``rust_tests``, ``rust_src`` or ``other``.

    ``rust_src`` is Rust library source outside the PyO3 bridge
    (``crates/<crate>/src/**.rs`` for every crate but ``spyres-py``).
    """
    parts = path.split("/")
    if (
        len(parts) >= 4
        and parts[0] == "crates"
        and parts[2] == "tests"
        and path.endswith(".rs")
    ):
        return "rust_tests"
    if (
        len(parts) >= 4
        and parts[0] == "crates"
        and parts[1] != "spyres-py"
        and parts[2] == "src"
        and path.endswith(".rs")
    ):
        return "rust_src"
    if (
        parts[0] == "tests"
        and path.endswith(".py")
        and not path.startswith("tests/fixtures/")
    ):
        return "py_tests"
    if "/" not in path and path.endswith(".md"):
        return "docs"
    if any(fnmatch.fnmatch(path, g) for g in _DOC_GLOBS if g != "*.md"):
        return "docs"
    return "other"


def select(
    paths: list[str],
    event: str,
    train: bool = False,
    *,
    tier: str = "t0",
    frozen_crates: Collection[str] | None = None,
    shared_crates: Collection[str] | None = None,
) -> dict[str, bool]:
    """Return which job groups must run.

    Args:
        paths: Changed files, relative to the repository root.
        event: The GitHub event name (``pull_request``, ``push``, ...).
        train: Whether the head branch starts with ``train-``.
        tier: Dispatch tier (``t0`` or ``t1``).
        frozen_crates: Optional frozen crate override for unit tests.
        shared_crates: Optional shared crate override for unit tests.

    Returns:
        A mapping from each name in ``GROUPS`` to whether it runs.
        ``rust`` is Clippy, rustdoc and the Rust test shards; ``python`` is
        the Python shards (which include the end-to-end files) and the
        harness unit suite; ``engine_runs`` is the history-harness subset and
        the Linux strict-determinism job; ``frozen_gates`` enables the full
        frozen-engine T1 gate set (macOS bit-identity, star/STELLA macOS
        oracles, T1 canary, prefix canary, and CLI restart checks).
    """
    if frozen_crates is None or shared_crates is None:
        default_frozen, default_shared = _default_crate_lists()
        if frozen_crates is None:
            frozen_crates = default_frozen
        if shared_crates is None:
            shared_crates = default_shared

    frozen_gates = (
        train
        or (tier == "t1")
        or (
            event == "pull_request"
            and (
                not paths
                or any(
                    triggers_frozen_gates(
                        p,
                        frozen_crates=frozen_crates,
                        shared_crates=shared_crates,
                    )
                    for p in paths
                )
            )
        )
    )
    if frozen_gates:
        return dict.fromkeys(GROUPS, True)

    base_all = {
        "rust": True,
        "python": True,
        "engine_runs": True,
        "frozen_gates": False,
    }
    if event != "pull_request" or not paths:
        return base_all
    classes = {classify(p) for p in paths}
    if "other" in classes:
        return base_all
    # #682: a pull request that changes only Rust library source
    # (no Python, bridge, build or data files) skips the Python suites. They
    # run on every train pull request (T1) and every push to main, where a
    # Rust change that breaks a Python test is caught before and after merge.
    return {
        "rust": bool(classes & {"rust_tests", "rust_src"}),
        "python": "py_tests" in classes,
        "engine_runs": "rust_src" in classes,
        "frozen_gates": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", required=True)
    parser.add_argument(
        "--head-ref",
        default="",
        help="Pull request head branch; a 'train-*' branch runs every group.",
    )
    parser.add_argument(
        "--tier",
        default="t0",
        help="Dispatch tier ('t0' or 't1'; 't1' enables frozen_gates).",
    )
    parser.add_argument(
        "--paths-file",
        required=True,
        help="File with one changed path per line ('-' for standard input).",
    )
    ns = parser.parse_args(argv)
    if ns.paths_file == "-":
        text = sys.stdin.read()
    else:
        with open(ns.paths_file, encoding="utf-8") as fh:
            text = fh.read()
    paths = [ln.strip() for ln in text.splitlines() if ln.strip()]
    train = ns.head_ref.startswith("train-")
    for group, run in select(paths, ns.event, train, tier=ns.tier).items():
        print(f"{group}={'true' if run else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
