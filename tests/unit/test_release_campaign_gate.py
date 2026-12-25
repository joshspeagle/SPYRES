# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``scripts/ci/release_campaign_gate.py`` (#2241)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from typing import Any

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "release_campaign_gate.py"
SHA = "a" * 40
OLD = "b" * 40


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_release_campaign_gate_mod", _SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


GATE = _load_module()

LOCK = """version = 4

[[package]]
name = "serde"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "spyres-star"
version = "{version}"
dependencies = ["serde"]
"""


@pytest.mark.parametrize(
    "path",
    [
        "CHANGELOG.md",
        "docs/guides/a.md",
        "notes/releases/v0.2.0.md",
        "tests/unit/test_smoke.py",
        "crates/spyres-star/tests/solver.rs",
        "benchmarks/dashboard/coverage_summary.json",
    ],
)
def test_tests_and_documents_need_no_new_campaign(path: str) -> None:
    """Listed documents, records and test-only files are accepted."""
    assert GATE.is_test_or_document(path)


@pytest.mark.parametrize(
    "path",
    [
        "crates/spyres-star/src/solver.rs",
        "crates/spyres-star/src/unit_tests/solver.rs",
        "crates/spyres-star/Cargo.toml",
        "crates/tests/src.rs",
        "src/spyres/testing/harness/runner.py",
        "src/spyres/data/bundles.toml",
        "tests/case_extras/__init__.py",
        "tests/fixtures/a.json",
        "benchmarks/history_harness/known_gaps.toml",
        ".github/workflows/campaign.yml",
        "scripts/ci/pytest_shard.py",
        "rust-toolchain.toml",
        "docs2/a.md",
        "new_file",
    ],
)
def test_engine_harness_and_unlisted_files_need_a_new_campaign(
    path: str,
) -> None:
    """Anything not listed blocks the reuse of a campaign."""
    assert not GATE.is_test_or_document(path)


@pytest.mark.parametrize(
    ("path", "template", "other"),
    [
        (
            "Cargo.toml",
            '[workspace.package]\nversion = "{v}"\n[profile.dev]\nlto = 1\n',
            ("lto = 1", "lto = 2"),
        ),
        (
            "pyproject.toml",
            '[project]\nversion = "{v}"\ndependencies = ["numpy"]\n',
            ("numpy", "scipy"),
        ),
        (
            "src/spyres/__init__.py",
            '__version__: str = "{v}"\nX = 1\n',
            ("X = 1", "X = 2"),
        ),
    ],
)
def test_version_files_may_change_only_in_the_version(
    path: str, template: str, other: tuple[str, str]
) -> None:
    """A version bump passes; any further change in the file does not."""
    old = template.replace("{v}", "0.1.0")
    new = template.replace("{v}", "0.2.0")
    assert GATE.only_version_changed(path, old, new)
    assert not GATE.only_version_changed(path, old, new.replace(*other))


def test_lock_file_may_change_only_in_workspace_versions() -> None:
    """A changed dependency version in ``Cargo.lock`` needs a campaign."""
    old, new = LOCK.format(version="0.1.0"), LOCK.format(version="0.2.0")
    assert GATE.only_version_changed("Cargo.lock", old, new)
    assert not GATE.only_version_changed(
        "Cargo.lock", old, new.replace('"1.0.0"', '"1.0.1"')
    )
    assert not GATE.only_version_changed("Cargo.lock", old, "not toml [")


def test_unreadable_version_file_needs_a_new_campaign() -> None:
    """A version file that was added or removed cannot be classified."""
    assert GATE.blocking_changes(
        ["Cargo.toml", "CHANGELOG.md"], lambda _: None, lambda _: "x"
    ) == ["Cargo.toml"]


def _patch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    head: str,
    changed: list[str],
    conclusion: str = "success",
    ancestor: bool = True,
    gate_job: str = "success",
) -> None:
    run = {
        "id": 7,
        "head_sha": head,
        "status": "completed",
        "conclusion": conclusion,
        "html_url": "https://example.invalid/7",
    }

    def gh_json(endpoint: str) -> dict[str, Any]:
        if "/jobs" in endpoint:
            return {
                "jobs": [
                    {
                        "name": GATE.CAMPAIGN_GATE_JOB,
                        "status": "completed",
                        "conclusion": gate_job,
                    }
                ]
            }
        exact = "head_sha=" in endpoint
        return {"workflow_runs": [run] if exact == (head == SHA) else []}

    monkeypatch.setattr(GATE, "_gh_json", gh_json)
    monkeypatch.setattr(GATE, "_is_ancestor", lambda *_: ancestor)
    monkeypatch.setattr(GATE, "_git", lambda *_: "\0".join(changed) + "\0")


def _main() -> int:
    code: int = GATE.main(["--repo", "o/r", "--sha", SHA])
    return code


def test_gate_accepts_a_green_campaign_on_the_tagged_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The original rule still passes."""
    _patch(monkeypatch, head=SHA, changed=["crates/x/src/lib.rs"])
    assert _main() == 0


def test_gate_accepts_an_ancestor_when_only_documents_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A campaign on an ancestor covers a documentation-only change."""
    _patch(monkeypatch, head=OLD, changed=["CHANGELOG.md"])
    assert _main() == 0


@pytest.mark.parametrize(
    "case",
    [
        {"changed": ["CHANGELOG.md", "crates/x/src/lib.rs"]},
        {"changed": ["CHANGELOG.md"], "ancestor": False},
        {"changed": ["CHANGELOG.md"], "conclusion": "failure"},
        {"changed": ["CHANGELOG.md"], "gate_job": "failure"},
    ],
)
def test_gate_rejects_runs_that_do_not_cover_the_tag(
    monkeypatch: pytest.MonkeyPatch, case: dict[str, Any]
) -> None:
    """Engine changes, other branches and red runs or gates are refused."""
    _patch(monkeypatch, head=OLD, **case)
    assert _main() == 1
