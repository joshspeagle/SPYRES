# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify pure-Python registry/dashboard imports never require spyres._rust."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

import spyres
from spyres import data as spyres_data

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_pure_python_modules_and_cli_succeed_with_rust_blocked() -> None:
    """Block spyres._rust in a clean interpreter and run pure-Python gates."""
    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT / "src"))
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.pop("MESA_DIR", None)
    core_checks = f"""
import spyres
assert sys.modules.get("spyres._rust") is None

from spyres.data import fetch, loader
from spyres.testing.inventory import (
    merge_registries,
    port_manifest,
    routine_backlog,
    routine_gate,
    routine_inventory,
    routine_na,
    routine_table,
    taxonomy_types,
    test_taxonomy,
)
from spyres.testing.harness import case_manifest, gap_markers, known_gaps_gate
from spyres.testing.probes import module_hex_gate
from spyres.testing.dashboard import dashboard

root = {_REPO_ROOT.as_posix()!r}
assert merge_registries.main(["--repo-root", root, "--check", "--quiet"]) == 0
assert routine_gate.main(["--repo-root", root]) == 0
assert test_taxonomy.main(["--repo-root", root, "--check"]) == 0
assert known_gaps_gate.main(
    ["--repo-root", root, "--fail-on-imperative-skips"]
) == 0
assert module_hex_gate.DEFAULT_GAPS_TOML_REL.name == "known_module_gaps.toml"
module_gaps, module_dups = module_hex_gate.load_declared_module_gaps(
    pathlib.Path(root) / module_hex_gate.DEFAULT_GAPS_TOML_REL
)
assert not module_dups and module_gaps
assert (
    dashboard.verify_all_dashboard_invariants(
        repo_root=pathlib.Path(root), mesa_dir=None
    )
    == []
)
if gap_markers.require_mesa_test_inputs_dir() is not None:
    assert (
        dashboard.dashboard_main(
            ["check", "--repo-root", root]
        )
        == 0
    )

for rel in (
    "scripts/dashboard/build_routine_table.py",
    "scripts/dashboard/build_routine_inventory.py",
):
    sys.argv = [f"{{root}}/{{rel}}", "--repo-root", root, "--check"]
    try:
        runpy.run_path(f"{{root}}/{{rel}}", run_name="__main__")
    except SystemExit as exc:
        assert exc.code == 0, (rel, exc.code)
"""
    blocked_script = (
        "import pathlib, runpy, sys\n"
        "sys.modules['spyres._rust'] = None\n"
        + core_checks
        + "assert sys.modules['spyres._rust'] is None\n"
    )
    lazy_script = (
        "import pathlib, runpy, sys\n"
        + core_checks
        + "assert 'spyres._rust' not in sys.modules\n"
    )
    for script in (blocked_script, lazy_script):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=_REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_public_api_surface_and_dir_preserved() -> None:
    """PEP 562 lazy loaders preserve dir(), __all__, and attribute lookup."""
    spyres_dir = set(dir(spyres))
    assert set(spyres.__all__) <= spyres_dir
    assert "_dispatch" in spyres_dir
    assert spyres.Backend is spyres._dispatch.Backend
    assert spyres.NumericsMode is spyres._dispatch.NumericsMode
    assert spyres.resolve_backend is spyres._dispatch.resolve_backend

    data_dir = set(dir(spyres_data))
    expected_data = {
        "cli",
        "converters",
        "fetch",
        "loader",
        "manifest",
        "verify",
    }
    assert set(spyres_data.__all__) == expected_data
    assert expected_data <= data_dir
    assert spyres_data.fetch.__name__ == "spyres.data.fetch"

    missing_attr = "_nonexistent_attr_check"
    for obj in (spyres, spyres_data):
        with pytest.raises(AttributeError):
            _ = getattr(obj, missing_attr)
