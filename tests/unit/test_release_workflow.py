# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit checks for the v0.1.0 PyPI release pipeline and release docs."""

from __future__ import annotations

import pathlib
import re
import tomllib
from typing import Any

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RELEASE_YML = REPO_ROOT / ".github" / "workflows" / "release.yml"
CI_YML = REPO_ROOT / ".github" / "workflows" / "ci.yml"
CAMPAIGN_YML = REPO_ROOT / ".github" / "workflows" / "campaign.yml"
PYPROJECT_TOML = REPO_ROOT / "pyproject.toml"
CARGO_TOML = REPO_ROOT / "Cargo.toml"
CHANGELOG_MD = REPO_ROOT / "CHANGELOG.md"
RELEASING_MD = REPO_ROOT / "RELEASING.md"
INSTALL_MD = REPO_ROOT / "docs" / "start" / "install.md"


def _load_yaml(path: pathlib.Path) -> dict[Any, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"Expected YAML mapping in {path}"
    return raw


def _workflow_triggers(doc: dict[Any, Any]) -> dict[str, Any]:
    # PyYAML 1.1 parses unquoted `on:` as boolean True.
    triggers = doc["on"] if "on" in doc else doc[True]
    assert isinstance(triggers, dict)
    return triggers


def _step_runs(job: dict[str, Any]) -> list[str]:
    return [
        str(step["run"])
        for step in job.get("steps", [])
        if isinstance(step, dict) and "run" in step
    ]


def test_release_workflow_jobs_platforms_and_trusted_publishing() -> None:
    """Verify release.yml covers ancestry, RC rewrites, 3 platforms, & OIDC."""
    rel = _load_yaml(RELEASE_YML)
    campaign = _load_yaml(CAMPAIGN_YML)
    triggers = _workflow_triggers(rel)
    assert triggers["push"]["tags"] == ["v*"]
    assert "workflow_dispatch" in triggers

    jobs: dict[str, dict[str, Any]] = rel["jobs"]
    assert set(jobs) == {
        "gate",
        "build-wheels",
        "build-sdist",
        "test-wheel",
        "test-sdist",
        "cross-platform-check",
        "publish-testpypi",
        "testpypi-smoke",
        "publish-pypi",
        "github-release",
    }

    # Gate: permissions, full history ancestry on main, base X.Y.Z, campaign.
    gate = jobs["gate"]
    assert gate["permissions"] == {"contents": "read", "actions": "read"}
    assert gate["steps"][0]["with"]["fetch-depth"] == 0
    gate_runs = "\n".join(_step_runs(gate))
    assert "git merge-base --is-ancestor" in gate_runs
    assert "origin/main" in gate_runs

    campaign_gate_name = "Bijective Known-Gaps & Level-2 Module Hex Gates"
    campaign_jobs = campaign["jobs"]
    assert any(
        isinstance(j, dict) and j.get("name") == campaign_gate_name
        for j in campaign_jobs.values()
    )
    assert campaign_gate_name in gate_runs
    assert "campaign.yml/runs" in gate_runs
    assert set(gate["outputs"]) == {
        "tag",
        "version",
        "cargo_version",
        "base_version",
        "is_prerelease",
    }

    # Three cp312-abi3 wheels (one per platform) + ephemeral RC rewrite.
    bw = jobs["build-wheels"]
    assert bw["needs"] == "gate"
    mat_entries = bw["strategy"]["matrix"]["include"]
    assert {e["os"] for e in mat_entries} == {
        "ubuntu-24.04",
        "ubuntu-24.04-arm",
        "macos-latest",
    }
    assert {e["python"] for e in mat_entries} == {"3.12"}
    assert len(mat_entries) == 3
    bw_runs = "\n".join(_step_runs(bw))
    assert "MACOSX_DEPLOYMENT_TARGET=11.0" in bw_runs
    assert "-cp312-abi3-" in bw_runs
    bw_rewrite = next(
        s for s in bw["steps"] if "Rewrite CI manifest" in s.get("name", "")
    )
    assert (
        bw_rewrite["if"]
        == "needs.gate.outputs.version != needs.gate.outputs.base_version"
    )
    assert any(
        str(s.get("uses", "")).startswith("PyO3/maturin-action@")
        for s in bw["steps"]
    )

    # sdist builds with ephemeral RC rewrite, crlibm check & cargo metadata.
    bs = jobs["build-sdist"]
    assert bs["needs"] == "gate"
    bs_rewrite = next(
        s for s in bs["steps"] if "Rewrite CI manifest" in s.get("name", "")
    )
    assert bs_rewrite["if"] == bw_rewrite["if"]
    bs_runs = "\n".join(_step_runs(bs))
    assert "maturin sdist" in bs_runs
    assert "crates/spyres-crlibm-sys/csrc/" in bs_runs
    assert "crates/spyres-crlibm-sys/config/" in bs_runs
    assert "cargo" in bs_runs and "metadata" in bs_runs

    ci_doc = _load_yaml(CI_YML)
    ci_wheel_smoke = ci_doc["jobs"]["wheel-smoke"]
    ci_ws_runs = "\n".join(_step_runs(ci_wheel_smoke))
    assert "maturin sdist" in ci_ws_runs
    assert "cargo" in ci_ws_runs and "metadata" in ci_ws_runs
    assert "-cp312-abi3-" in ci_ws_runs

    # test-wheel checks cp312-abi3 on Python 3.14, 3.13, and 3.12.
    tw = jobs["test-wheel"]
    assert tw["needs"] == "build-wheels"
    assert {e["os"] for e in tw["strategy"]["matrix"]["include"]} == {
        "ubuntu-24.04",
        "ubuntu-24.04-arm",
        "macos-latest",
    }
    assert any(
        str(s.get("uses", "")).startswith("actions/checkout@")
        for s in tw["steps"]
    )
    py_vers = {
        str(s.get("with", {}).get("python-version"))
        for s in tw["steps"]
        if str(s.get("uses", "")).startswith("actions/setup-python@")
    }
    assert py_vers == {"3.12", "3.13", "3.14"}
    tw_runs = "\n".join(_step_runs(tw))
    assert "-cp312-abi3-" in tw_runs
    assert "interp_pm" in tw_runs
    assert re.search(r'spyres"?\s+data\s+fetch', tw_runs)
    assert re.search(r'spyres"?\s+data\s+verify', tw_runs)
    assert "tests/wheel/test_user_mesa_wheel.py" in tw_runs
    assert "spyres diff history" not in tw_runs
    assert "MESA_SDK_version" in tw_runs
    assert "<MASKED>" in tw_runs
    assert "year_month_day_when_created" in tw_runs

    xplat = jobs["cross-platform-check"]
    assert xplat["needs"] == "test-wheel"
    xplat_runs = "\n".join(_step_runs(xplat))
    for plat in ("linux-x86_64", "linux-aarch64", "macos-arm64"):
        assert plat in xplat_runs

    # TestPyPI (RCs + final) -> TestPyPI smoke -> PyPI + GitHub Release (final).
    pub_test = jobs["publish-testpypi"]
    assert pub_test["environment"]["name"] == "testpypi"
    assert pub_test["permissions"] == {"id-token": "write"}
    assert "github.event_name == 'push'" in pub_test["if"]
    assert "is_prerelease" not in pub_test["if"]

    smoke = jobs["testpypi-smoke"]
    assert set(smoke["needs"]) == {"gate", "publish-testpypi"}
    assert "github.event_name == 'push'" in smoke["if"]
    assert {e["os"] for e in smoke["strategy"]["matrix"]["include"]} == {
        "ubuntu-24.04",
        "ubuntu-24.04-arm",
        "macos-latest",
    }

    pub_pypi = jobs["publish-pypi"]
    assert pub_pypi["environment"]["name"] == "pypi"
    assert pub_pypi["permissions"] == {"id-token": "write"}
    assert set(pub_pypi["needs"]) == {
        "gate",
        "build-wheels",
        "build-sdist",
        "testpypi-smoke",
    }
    assert "needs.gate.outputs.is_prerelease == 'false'" in pub_pypi["if"]

    gh_rel = jobs["github-release"]
    assert gh_rel["permissions"] == {"contents": "write"}
    assert set(gh_rel["needs"]) == {
        "gate",
        "build-wheels",
        "build-sdist",
        "testpypi-smoke",
        "publish-pypi",
    }
    assert "needs.gate.outputs.is_prerelease == 'false'" in gh_rel["if"]
    gh_rel_runs = "\n".join(_step_runs(gh_rel))
    assert "SHA256SUMS.txt" in gh_rel_runs
    assert "gh release create" in gh_rel_runs


def test_release_version_metadata_and_docs_consistency() -> None:
    """Verify base versions, changelog extraction boundary, & release docs."""
    pyproject = tomllib.loads(PYPROJECT_TOML.read_text(encoding="utf-8"))
    cargo = tomllib.loads(CARGO_TOML.read_text(encoding="utf-8"))
    py_ver = str(pyproject["project"]["version"])
    cargo_ver = str(cargo["workspace"]["package"]["version"])

    assert pyproject["project"]["requires-python"] == ">=3.12"
    classifiers = set(pyproject["project"].get("classifiers", []))
    for expected_cls in (
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
    ):
        assert expected_cls in classifiers
    assert not any(c.startswith("License ::") for c in classifiers)
    pyo3_spec = cargo["workspace"]["dependencies"]["pyo3"]
    assert "abi3-py312" in pyo3_spec.get("features", [])

    assert re.fullmatch(r"\d+\.\d+\.\d+", py_ver) is not None
    assert py_ver == cargo_ver

    changelog = CHANGELOG_MD.read_text(encoding="utf-8")
    assert f"## [{py_ver}]" in changelog
    assert "## [Pre-Release History]" in changelog
    pat = re.compile(
        rf"^## \[{re.escape(py_ver)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    extracted = pat.search(changelog)
    assert extracted is not None
    notes = extracted.group(1).strip()
    assert notes
    assert "Pre-Release History" not in notes
    for bad_phrase in (
        "zero FMA contraction",
        "validated fast mode",
        "full evolution engines",
        "complete sdist",
    ):
        assert bad_phrase not in notes

    releasing = RELEASING_MD.read_text(encoding="utf-8")
    assert "Do not commit `-rc`" in releasing
    assert "requiring manual deployment reviewer" in releasing
    assert "--force" not in releasing
    assert "Bijective Known-Gaps & Level-2 Module Hex Gates" in releasing

    install = INSTALL_MD.read_text(encoding="utf-8")
    assert "macosx_11_0_arm64" in install
    assert "macos_11_0_arm64" not in install
    assert "pip install spyres" in install


def _crate_path_deps(
    crate_dir: pathlib.Path,
) -> list[tuple[pathlib.Path, bool]]:
    cargo_data = tomllib.loads(
        (crate_dir / "Cargo.toml").read_text(encoding="utf-8")
    )
    deps: list[tuple[pathlib.Path, bool]] = []
    for section in ("dependencies", "build-dependencies", "dev-dependencies"):
        table = cargo_data.get(section, {})
        if not isinstance(table, dict):
            continue
        for spec in table.values():
            if isinstance(spec, dict) and "path" in spec:
                target = (crate_dir / str(spec["path"])).resolve()
                is_opt = bool(spec.get("optional", False))
                deps.append((target, is_opt))
    return deps


def test_pyproject_sdist_includes_all_optional_path_dependencies() -> None:
    """Every optional path crate reachable from spyres-py is in sdist."""
    pyproject = tomllib.loads(PYPROJECT_TOML.read_text(encoding="utf-8"))
    maturin_cfg = pyproject["tool"]["maturin"]
    root_crate = (
        REPO_ROOT / str(maturin_cfg["manifest-path"])
    ).parent.resolve()

    included: set[pathlib.Path] = set()
    queue = [root_crate]
    while queue:
        cur = queue.pop()
        if cur in included:
            continue
        included.add(cur)
        for target, is_opt in _crate_path_deps(cur):
            if not is_opt:
                queue.append(target)

    all_reachable: set[pathlib.Path] = set()
    walk = list(included)
    seen: set[pathlib.Path] = set()
    while walk:
        cur = walk.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for target, _is_opt in _crate_path_deps(cur):
            all_reachable.add(target)
            walk.append(target)

    optional_only = sorted(
        p.relative_to(REPO_ROOT).as_posix() for p in (all_reachable - included)
    )
    assert optional_only, "Expected optional workspace path crates"

    sdist_paths = {
        str(entry["path"])
        for entry in maturin_cfg.get("include", [])
        if isinstance(entry, dict) and entry.get("format") == "sdist"
    }
    for rel_crate in optional_only:
        assert f"{rel_crate}/Cargo.toml" in sdist_paths or (
            f"{rel_crate}/**/*" in sdist_paths
        ), f"{rel_crate} missing Cargo.toml sdist include in pyproject.toml"
        assert f"{rel_crate}/src/**/*" in sdist_paths or (
            f"{rel_crate}/**/*" in sdist_paths
        ), f"{rel_crate} missing src/**/* sdist include in pyproject.toml"
