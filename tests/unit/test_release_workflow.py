# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit checks for the v0.1.0 PyPI release pipeline and release docs."""

from __future__ import annotations

import pathlib
import re
import tomllib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RELEASE_YML = REPO_ROOT / ".github" / "workflows" / "release.yml"
CAMPAIGN_YML = REPO_ROOT / ".github" / "workflows" / "campaign.yml"
PYPROJECT_TOML = REPO_ROOT / "pyproject.toml"
CARGO_TOML = REPO_ROOT / "Cargo.toml"
CHANGELOG_MD = REPO_ROOT / "CHANGELOG.md"
RELEASING_MD = REPO_ROOT / "RELEASING.md"
INSTALL_MD = REPO_ROOT / "docs" / "start" / "install.md"
SCOPE_MD = REPO_ROOT / "notes" / "SCOPE.md"


def _job_block(workflow_text: str, job_name: str) -> str:
    """Extract the YAML text block for ``job_name`` under ``jobs:``."""
    pattern = re.compile(
        rf"^  {re.escape(job_name)}:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(workflow_text)
    assert match is not None, f"Missing job {job_name!r} in release.yml"
    return match.group(0)


def test_release_workflow_jobs_platforms_and_trusted_publishing() -> None:
    """Verify release.yml covers 3 platforms, sdist, smoke, and PyPI OIDC."""
    wf = RELEASE_YML.read_text(encoding="utf-8")
    campaign_wf = CAMPAIGN_YML.read_text(encoding="utf-8")

    # Triggers on v* tags and manual dispatch.
    assert '"v*"' in wf or "'v*'" in wf or "tags:\n      - v*" in wf
    assert "workflow_dispatch:" in wf

    # Gate checks matching campaign gate job name cleanly.
    gate_job_name = "Bijective Known-Gaps & Level-2 Module Hex Gates"
    assert gate_job_name in campaign_wf
    gate = _job_block(wf, "gate")
    assert gate_job_name in gate
    assert "campaign.yml/runs" in gate

    # Three wheel platforms across Python 3.12 and 3.13 (no abi3 in T0 PR).
    build_wheels = _job_block(wf, "build-wheels")
    for runner in ("ubuntu-24.04", "ubuntu-24.04-arm", "macos-14"):
        assert runner in build_wheels
    assert 'python: "3.12"' in build_wheels
    assert 'python: "3.13"' in build_wheels
    assert 'manylinux: "2_28"' in build_wheels
    assert "PyO3/maturin-action@" in build_wheels

    # sdist builds and inspects bundled crlibm C sources and configs.
    build_sdist = _job_block(wf, "build-sdist")
    assert "maturin sdist" in build_sdist
    assert "crates/spyres-crlibm-sys/csrc/" in build_sdist
    assert "crates/spyres-crlibm-sys/config/" in build_sdist

    # Cross-platform strict trace digest comparison across all 3 platforms.
    test_wheel = _job_block(wf, "test-wheel")
    assert re.search(r'spyres"?\s+data\s+fetch', test_wheel)
    assert re.search(r'spyres"?\s+data\s+verify', test_wheel)
    assert "strict_digest_" in test_wheel
    xplat = _job_block(wf, "cross-platform-check")
    assert "history_sha256" in xplat
    assert "final_mod_sha256" in xplat
    for plat in ("linux-x86_64", "linux-aarch64", "macos-arm64"):
        assert plat in xplat

    test_sdist = _job_block(wf, "test-sdist")
    assert re.search(r'spyres"?\s+data\s+fetch', test_sdist)
    assert re.search(r'spyres"?\s+data\s+verify', test_sdist)

    # Trusted Publishing on TestPyPI first (including RCs), then PyPI + Release.
    pub_test = _job_block(wf, "publish-testpypi")
    assert "name: testpypi" in pub_test
    assert "id-token: write" in pub_test
    assert "pypa/gh-action-pypi-publish@" in pub_test
    assert "test.pypi.org/legacy/" in pub_test

    smoke_test = _job_block(wf, "testpypi-smoke")
    assert "https://test.pypi.org/simple/" in smoke_test
    for runner in ("ubuntu-24.04", "ubuntu-24.04-arm", "macos-14"):
        assert runner in smoke_test

    pub_pypi = _job_block(wf, "publish-pypi")
    assert "name: pypi" in pub_pypi
    assert "id-token: write" in pub_pypi
    assert "pypa/gh-action-pypi-publish@" in pub_pypi
    assert "needs.gate.outputs.is_prerelease == 'false'" in pub_pypi
    assert "testpypi-smoke" in pub_pypi

    gh_rel = _job_block(wf, "github-release")
    assert "SHA256SUMS.txt" in gh_rel
    assert "gh release create" in gh_rel
    assert "needs.gate.outputs.is_prerelease == 'false'" in gh_rel
    assert "publish-pypi" in gh_rel


def test_release_version_metadata_and_docs_consistency() -> None:
    """Verify matching base versions across manifests and updated R1 docs."""
    pyproject = tomllib.loads(PYPROJECT_TOML.read_text(encoding="utf-8"))
    cargo = tomllib.loads(CARGO_TOML.read_text(encoding="utf-8"))
    py_ver = str(pyproject["project"]["version"])
    cargo_ver = str(cargo["workspace"]["package"]["version"])

    m_py = re.match(r"^(\d+\.\d+\.\d+)", py_ver)
    m_cargo = re.match(r"^(\d+\.\d+\.\d+)", cargo_ver)
    assert m_py is not None and m_cargo is not None
    base_ver = m_py.group(1)
    assert m_cargo.group(1) == base_ver

    changelog = CHANGELOG_MD.read_text(encoding="utf-8")
    assert f"## [{base_ver}]" in changelog

    releasing = RELEASING_MD.read_text(encoding="utf-8")
    assert "release.yml" in releasing
    assert "testpypi" in releasing
    assert "pypi" in releasing
    assert "Bijective Known-Gaps & Level-2 Module Hex Gates" in releasing

    install = INSTALL_MD.read_text(encoding="utf-8")
    assert "pip install spyres" in install
    assert "spyres data fetch" in install
    assert "spyres data verify" in install
    for arch in ("x86_64", "aarch64", "arm64"):
        assert arch in install

    scope = SCOPE_MD.read_text(encoding="utf-8")
    for stale in (
        "about 16% ported",
        "43% of `&controls`",
        "golden coverage about 8%",
        "Until GYRE and ADIPLS are ported",
    ):
        assert stale not in scope
    assert "joshspeagle.github.io/SPYRES/benchmarks/coverage-map/" in scope
