# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared pytest configuration for SPYRES test suites."""

from __future__ import annotations

import gc
import os
import pathlib
import re
import shutil
import sys
import tempfile
from collections.abc import Generator, Iterator
from typing import Any

import hypothesis
import jax
import pytest

import spyres
from spyres.data import fetch
from spyres.testing.harness import gap_markers

# Enforce strict zero-skip verification by default unless explicitly opted out.
os.environ.setdefault("SPYRES_REQUIRE_ZERO_SKIPS", "1")

# Pin pytest invocations to an isolated session-scoped rates cache directory so
# Rust/Python E2E calls never read or mutate the user's ~/.cache (#1656).
_PYTEST_RATES_CACHE_DIR = pathlib.Path(
    tempfile.mkdtemp(prefix="spyres_pytest_rates_cache_")
)
os.environ["SPYRES_RATES_CACHE"] = str(_PYTEST_RATES_CACHE_DIR)

# Disable per-example timing deadlines so first-call JAX JIT compilation or
# parallel pytest-xdist worker initialization never triggers FlakyFailure.
hypothesis.settings.register_profile(
    "spyres_ci",
    deadline=None,
)
hypothesis.settings.load_profile("spyres_ci")

_SKIPPED_NODEIDS: list[str] = []
_ISSUE_LINK_RE = re.compile(r"#[1-9][0-9]*\b")
_LINUX_MAPS_PATH: str = "/proc/self/maps"
_JAX_CACHE_VMA_LIMIT: int = 24_000
_WHEEL_TESTS_DIR: pathlib.Path = (
    pathlib.Path(__file__).resolve().parent / "wheel"
)
_WHEEL_PATH_ENV: str = "SPYRES_WHEEL_PATH"


def _wheel_tests_explicitly_requested(config: pytest.Config) -> bool:
    """Return whether the caller explicitly targeted ``tests/wheel``."""
    raw_args: object = getattr(config.option, "file_or_dir", None)
    if not isinstance(raw_args, (list, tuple)) or not raw_args:
        return False
    root = pathlib.Path(str(config.invocation_params.dir))
    for raw in raw_args:
        target = str(raw).split("::", 1)[0]
        if not target:
            continue
        resolved = (root / target).resolve()
        if resolved == _WHEEL_TESTS_DIR or resolved.is_relative_to(
            _WHEEL_TESTS_DIR
        ):
            return True
    return False


def pytest_ignore_collect(
    collection_path: pathlib.Path, config: pytest.Config
) -> bool | None:
    """Skip wheel smoke collection unless wheel path or target is explicit.

    Plain ``pytest`` invocations without ``SPYRES_WHEEL_PATH`` would error
    during collection inside ``tests/wheel/`` when ``_resolve_wheel_path()``
    requires a built wheel artifact, while CI's ``wheel-smoke`` job sets
    ``SPYRES_WHEEL_PATH`` and explicit ``pytest tests/wheel/...`` targets still
    collect normally without emitting test-level skips.
    """
    resolved = collection_path.resolve()
    is_wheel_path = resolved == _WHEEL_TESTS_DIR or resolved.is_relative_to(
        _WHEEL_TESTS_DIR
    )
    if not is_wheel_path:
        return None
    if os.environ.get(_WHEEL_PATH_ENV, "").strip():
        return None
    if _wheel_tests_explicitly_requested(config):
        return None
    return True


def pytest_report_header(config: pytest.Config) -> list[str]:
    """Print pinned upstream reference and wheel collection notice in header."""
    ref = fetch.load_upstream_reference()
    lines = [f"spyres upstream reference: {ref.summary_line()}"]
    if not os.environ.get(
        _WHEEL_PATH_ENV, ""
    ).strip() and not _wheel_tests_explicitly_requested(config):
        lines.append(
            "spyres tests/wheel ignored during default collection "
            "(set SPYRES_WHEEL_PATH or target tests/wheel explicitly)"
        )
    return lines


def _vma_count_exceeds(limit: int) -> bool:
    """Return whether the Linux process VMA count reaches `limit`."""
    if sys.platform != "linux":
        return False
    try:
        with open(_LINUX_MAPS_PATH, encoding="ascii") as maps_file:
            for idx, _ in enumerate(maps_file, start=1):
                if idx >= limit:
                    return True
    except OSError:
        return False
    return False


def pytest_runtest_teardown(
    item: pytest.Item, nextitem: pytest.Item | None
) -> None:
    """Reclaim XLA CPU executable `mmap` sections at module boundaries."""
    switching_module = nextitem is None or nextitem.path != item.path
    if switching_module or _vma_count_exceeds(_JAX_CACHE_VMA_LIMIT):
        jax.clear_caches()
        gc.collect()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[object]
) -> Generator[None, Any, None]:
    """Record unauthorized skips or unlinked/non-strict xfails during execution.

    Under `CLAUDE.md`, bare skips and imperative `pytest.xfail(...)` calls are
    forbidden in zero-skip CI mode; only `@pytest.mark.xfail(strict=True,
    reason="... #NNN ...")` linked to an open `#<number>` issue is permitted.
    """
    del call
    outcome = yield
    report: pytest.TestReport = outcome.get_result()
    if not report.skipped:
        return
    xfail_mark = item.get_closest_marker("xfail")
    if (
        hasattr(report, "wasxfail")
        and xfail_mark is not None
        and xfail_mark.kwargs.get("strict", True) is True
        and _ISSUE_LINK_RE.search(str(report.wasxfail)) is not None
    ):
        return
    if report.nodeid not in _SKIPPED_NODEIDS:
        _SKIPPED_NODEIDS.append(report.nodeid)


def pytest_sessionfinish(
    session: pytest.Session, exitstatus: int | pytest.ExitCode
) -> None:
    """Clean up the session rates cache and fail on zero-skip violations."""
    del exitstatus
    shutil.rmtree(_PYTEST_RATES_CACHE_DIR, ignore_errors=True)
    if gap_markers.require_zero_skips_enabled() and _SKIPPED_NODEIDS:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter,
) -> None:
    """Report unexpected skips when zero-skip CI enforcement is active."""
    if gap_markers.require_zero_skips_enabled() and _SKIPPED_NODEIDS:
        terminalreporter.write_sep(
            "!",
            f"SPYRES_REQUIRE_ZERO_SKIPS=1 violated by "
            f"{len(_SKIPPED_NODEIDS)} skipped test(s)",
        )
        for nodeid in _SKIPPED_NODEIDS:
            terminalreporter.write_line(f"  SKIPPED: {nodeid}")


@pytest.fixture(autouse=True)
def _enforce_strict_numerics_mode_default() -> Iterator[None]:
    """Ensure every test starts and exits in ``numerics_mode == 'strict'``."""
    with spyres.numerics_mode_context("strict"):
        yield
