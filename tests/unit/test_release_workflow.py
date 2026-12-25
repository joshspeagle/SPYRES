# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit checks for the v0.1.0 PyPI release pipeline and release docs."""

from __future__ import annotations

import http.server
import json
import os
import pathlib
import re
import stat
import subprocess
import sys
import textwrap
import threading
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
    assert "scripts/ci/release_campaign_gate.py" in gate_runs
    assert "scripts/ci/check_freeze.py" in gate_runs
    gate_script = (
        REPO_ROOT / "scripts" / "ci" / "release_campaign_gate.py"
    ).read_text("utf-8")
    assert campaign_gate_name in gate_script
    assert "campaign.yml/runs" in gate_script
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


def _retry_smoke_step() -> dict[str, Any]:
    rel = _load_yaml(RELEASE_YML)
    steps = rel["jobs"]["testpypi-smoke"]["steps"]
    for step in steps:
        if (
            isinstance(step, dict)
            and step.get("name")
            == "Wait for TestPyPI simple index and install wheel"
        ):
            return step
    raise AssertionError("Missing TestPyPI wait/install step in release.yml")


def _extract_inline_python(run_script: str) -> str:
    match = re.search(
        r"python3\s+-\s+<<'PY'\n(.*?)\n\s*PY(?:\n|$)",
        run_script,
        flags=re.DOTALL,
    )
    assert match is not None, "Missing inline python3 <<'PY' block"
    return textwrap.dedent(match.group(1))


class _SimpleIndexMock:
    """Thread-safe local PEP 691/503 HTTP simple index server for tests."""

    def __init__(self, responses: list[tuple[int, str, str]]) -> None:
        self.responses = list(responses)
        self.requests: list[str] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                with parent._lock:
                    parent.requests.append(self.path)
                    idx = min(
                        len(parent.requests) - 1, len(parent.responses) - 1
                    )
                    status, ctype, payload = parent.responses[idx]
                encoded = payload.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:
                return

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )

    def __enter__(self) -> _SimpleIndexMock:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _write_fake_python(tmp_path: pathlib.Path, argv_log: pathlib.Path) -> str:
    fake_py = tmp_path / "fake_python.py"
    fake_py.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(argv_log)!r})\n"
        "if log.exists():\n"
        "    existing = json.loads(log.read_text('utf-8'))\n"
        "else:\n"
        "    existing = []\n"
        "existing.append(sys.argv[1:])\n"
        "log.write_text(json.dumps(existing), encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)
    return str(fake_py)


def _run_retry_script(
    index_url: str,
    *,
    matrix_name: str,
    pkg_version: str,
    fake_py: str,
    wait_timeout: str = "5",
    backoff_step: str = "0.02",
    max_backoff: str = "0.02",
) -> subprocess.CompletedProcess[str]:
    script = _extract_inline_python(str(_retry_smoke_step()["run"]))
    env = {
        **os.environ,
        "PKG_VERSION": pkg_version,
        "MATRIX_NAME": matrix_name,
        "VENV_DIR": "/unused-in-test",
        "VENV_PYTHON": fake_py,
        "INDEX_URL": index_url,
        "EXTRA_INDEX_URL": "https://pypi.org/simple/",
        "WAIT_TIMEOUT_SECONDS": wait_timeout,
        "BACKOFF_STEP_SECONDS": backoff_step,
        "MAX_BACKOFF_SECONDS": max_backoff,
    }
    return subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_testpypi_smoke_retry_configures_ten_minute_wait_budget() -> None:
    """Verify TestPyPI smoke wait budget allows >= 10 minutes propagation."""
    step = _retry_smoke_step()
    assert int(step["env"]["WAIT_TIMEOUT_SECONDS"]) >= 600


def test_testpypi_smoke_retry_polls_simple_index_for_platform_wheel() -> None:
    """Verify TestPyPI retry targets /simple/spyres/ for all 3 platforms."""
    step = _retry_smoke_step()
    assert step["env"]["INDEX_URL"] == "https://test.pypi.org/simple/"
    script = _extract_inline_python(str(step["run"]))
    assert "/spyres/" in script
    for platform in ("linux-x86_64", "linux-aarch64", "macos-arm64"):
        assert platform in script


def test_testpypi_smoke_retry_disables_pip_cache() -> None:
    """Verify pip install disables local caching while waiting on CDN."""
    script = _extract_inline_python(str(_retry_smoke_step()["run"]))
    assert "--no-cache-dir" in script


def test_testpypi_smoke_retry_requires_binary_wheel_for_spyres() -> None:
    """Verify pip install pins binary wheels for spyres rather than sdist."""
    script = _extract_inline_python(str(_retry_smoke_step()["run"]))
    assert "--only-binary=spyres" in script


def test_testpypi_smoke_retry_script_installs_once_json_index_lists_wheel(
    tmp_path: pathlib.Path,
) -> None:
    """Poll PEP 691 JSON until platform wheel appears, then invoke pip once."""
    empty_json = json.dumps({"files": []})
    ready_json = json.dumps(
        {
            "files": [
                {"filename": "spyres-0.1.0rc4-cp312-abi3-macosx_11_0_arm64.whl"}
            ]
        }
    )
    argv_log = tmp_path / "argv.json"
    fake_py = _write_fake_python(tmp_path, argv_log)
    with _SimpleIndexMock(
        [
            (200, "application/vnd.pypi.simple.v1+json", empty_json),
            (200, "application/vnd.pypi.simple.v1+json", ready_json),
        ]
    ) as srv:
        proc = _run_retry_script(
            f"http://127.0.0.1:{srv.port}/simple/",
            matrix_name="macos-arm64",
            pkg_version="0.1.0rc4",
            fake_py=fake_py,
        )
    assert proc.returncode == 0, proc.stderr
    assert srv.requests == ["/simple/spyres/", "/simple/spyres/"]
    invocations = json.loads(argv_log.read_text(encoding="utf-8"))
    assert len(invocations) == 1
    assert "--no-cache-dir" in invocations[0]
    assert "--only-binary=spyres" in invocations[0]
    assert "spyres==0.1.0rc4" in invocations[0]


def test_testpypi_smoke_retry_script_falls_back_to_html_simple_index(
    tmp_path: pathlib.Path,
) -> None:
    """Fall back to PEP 503 HTML links when index omits JSON response."""
    html = (
        "<html><body>"
        '<a href="../../packages/spyres-0.1.0-cp312-abi3-manylinux_2_17_x86_64'
        '.manylinux2014_x86_64.whl#sha256=abc">wheel</a>'
        "</body></html>"
    )
    argv_log = tmp_path / "argv.json"
    fake_py = _write_fake_python(tmp_path, argv_log)
    with _SimpleIndexMock([(200, "text/html", html)]) as srv:
        proc = _run_retry_script(
            f"http://127.0.0.1:{srv.port}/simple/",
            matrix_name="linux-x86_64",
            pkg_version="0.1.0",
            fake_py=fake_py,
        )
    assert proc.returncode == 0, proc.stderr
    assert len(srv.requests) == 1
    invocations = json.loads(argv_log.read_text(encoding="utf-8"))
    assert len(invocations) == 1


def test_testpypi_smoke_retry_script_fails_with_error_after_timeout(
    tmp_path: pathlib.Path,
) -> None:
    """Exit nonzero with CI annotation when index lacks wheel past deadline."""
    empty_json = json.dumps({"files": []})
    argv_log = tmp_path / "argv.json"
    fake_py = _write_fake_python(tmp_path, argv_log)
    with _SimpleIndexMock(
        [(200, "application/vnd.pypi.simple.v1+json", empty_json)]
    ) as srv:
        proc = _run_retry_script(
            f"http://127.0.0.1:{srv.port}/simple/",
            matrix_name="linux-aarch64",
            pkg_version="0.1.0",
            fake_py=fake_py,
            wait_timeout="0.12",
            backoff_step="0.02",
            max_backoff="0.02",
        )
    assert proc.returncode != 0
    assert "::error::" in proc.stderr
    assert not argv_log.exists()
