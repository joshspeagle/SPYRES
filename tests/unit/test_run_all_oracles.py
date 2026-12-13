# SPDX-License-Identifier: GPL-3.0-or-later
"""Hermetic unit tests for oracle_suites.toml and run_all_oracles.py."""

from __future__ import annotations

import json
import pathlib
import sys
import tomllib

import pytest

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "mesa_reference"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_all_oracles  # noqa: E402


def test_repo_oracle_suites_manifest_is_complete_and_recipe_linked() -> None:
    """Every benchmark subdir and recipe in benchmarks/fortran_mesa maps."""
    manifest_path = (
        REPO_ROOT / "benchmarks" / "fortran_mesa" / "oracle_suites.toml"
    )
    errors = run_all_oracles.validate_oracle_manifest(manifest_path, REPO_ROOT)
    assert errors == [], f"Manifest validation errors: {errors}"

    manifest = run_all_oracles.load_oracle_manifest(manifest_path)
    recipe_paths = sorted(
        (REPO_ROOT / "benchmarks" / "fortran_mesa" / "recipes").glob("*.toml")
    )
    linked_recipes = {s.recipe for s in manifest.suites if s.recipe}
    assert len(linked_recipes) == len(recipe_paths)

    # Confirm root Wave 1-5 benchmark suite and check-manifest CLI both pass.
    by_id = {s.id: s for s in manifest.suites}
    assert "fortran_mesa_benchmarks" in by_id
    assert by_id["fortran_mesa_benchmarks"].kind == "bench"
    assert run_all_oracles.main(["--check-manifest"]) == 0


def test_oracle_manifest_recipes_share_compatible_schema() -> None:
    """Linked oracle recipes maintain schema_version=1 cleanly."""
    recipes_dir = REPO_ROOT / "benchmarks" / "fortran_mesa" / "recipes"
    for p in sorted(recipes_dir.glob("*.toml")):
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
        assert raw.get("schema_version") == 1, p.name


def test_run_all_oracles_list_dry_run_and_filters(
    tmp_path: pathlib.Path,
) -> None:
    """Verify --list, --dry-run, --module, --suite, and unknown suite errors."""
    repo = tmp_path / "repo"
    (repo / "bm_a").mkdir(parents=True)
    (repo / "bm_b").mkdir(parents=True)
    (repo / "benchmarks" / "fortran_mesa" / "recipes").mkdir(parents=True)
    manifest = repo / "oracle_suites.toml"
    manifest.write_text(
        "schema_version = 1\n"
        "[metadata]\n"
        'meta_subdirs = ["recipes"]\n\n'
        "[[suites]]\n"
        'id = "suite_a"\n'
        'kind = "driver"\n'
        'description = "Suite A"\n'
        'workdir = "bm_a"\n'
        'modules = ["eos"]\n'
        "requires_mesa = true\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        'commands = ["echo ran_a"]\n\n'
        "[[suites]]\n"
        'id = "suite_b"\n'
        'kind = "tap"\n'
        'description = "Suite B manual"\n'
        'workdir = "bm_b"\n'
        'modules = ["kap"]\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = false\n"
        'commands = ["echo ran_b"]\n',
        encoding="utf-8",
    )

    list_json = tmp_path / "list.json"
    rc_list = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--module",
            "eos",
            "--list",
            "--json-out",
            str(list_json),
        ]
    )
    assert rc_list == 0
    listed = json.loads(list_json.read_text(encoding="utf-8"))
    assert [s["id"] for s in listed["suites"]] == ["suite_a"]

    dry_json = tmp_path / "dry.json"
    rc_dry = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--mesa-release",
            "26.8.1",
            "--sdk-version",
            "x86_64-linux-26.8.0",
            "--bundle-tag",
            "data-v2",
            "--dry-run",
            "--json-out",
            str(dry_json),
        ]
    )
    assert rc_dry == 0
    dry_report = json.loads(dry_json.read_text(encoding="utf-8"))
    assert dry_report["release_config"] == {
        "mesa_release": "26.8.1",
        "sdk_version": "x86_64-linux-26.8.0",
        "bundle_tag": "data-v2",
    }
    assert dry_report["counts"] == {
        "total": 2,
        "passed": 0,
        "failed": 0,
        "skipped": 1,
        "dry_run": 1,
    }

    rc_unknown = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--suite",
            "does_not_exist",
        ]
    )
    assert rc_unknown == 2


def test_run_all_oracles_executes_commands_and_fail_fast(
    tmp_path: pathlib.Path,
) -> None:
    """Verify hermetic execution, env export, failure, and --fail-fast."""
    repo = tmp_path / "repo"
    (repo / "ok_dir").mkdir(parents=True)
    (repo / "bad_dir").mkdir(parents=True)
    (repo / "later_dir").mkdir(parents=True)
    fake_mesa = tmp_path / "fake_mesa"
    (fake_mesa / "data").mkdir(parents=True)
    (fake_mesa / "data" / "version_number").write_text(
        "r26.8.1\n", encoding="utf-8"
    )
    marker_file = tmp_path / "later_ran.txt"
    env_file = tmp_path / "env_ok.txt"
    manifest = repo / "oracle_suites.toml"
    manifest.write_text(
        "schema_version = 1\n"
        "[[suites]]\n"
        'id = "01_ok"\n'
        'kind = "driver"\n'
        'description = "Passing suite"\n'
        'workdir = "ok_dir"\n'
        'modules = ["const"]\n'
        "requires_mesa = true\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        "commands = [\n"
        f'  "printf \'%s|%s|%s\' \\"${{MESA_DIR}}\\" \\"${{MESA_RELEASE}}\\" '
        f'\\"${{SCRATCH_DIR}}\\" > {env_file}",\n'
        "]\n\n"
        "[[suites]]\n"
        'id = "02_fail"\n'
        'kind = "driver"\n'
        'description = "Failing suite"\n'
        'workdir = "bad_dir"\n'
        'modules = ["const"]\n'
        "requires_mesa = true\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        'commands = ["exit 7"]\n\n'
        "[[suites]]\n"
        'id = "03_later"\n'
        'kind = "driver"\n'
        'description = "Third suite"\n'
        'workdir = "later_dir"\n'
        'modules = ["const"]\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        f'commands = ["echo ran > {marker_file}"]\n',
        encoding="utf-8",
    )

    out_ff = tmp_path / "ff.json"
    rc_ff = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--mesa-dir",
            str(fake_mesa),
            "--mesa-release",
            "26.8.1",
            "--scratch-dir",
            str(tmp_path / "scratch"),
            "--fail-fast",
            "--json-out",
            str(out_ff),
        ]
    )
    assert rc_ff == 1
    assert not marker_file.exists()
    ff_rep = json.loads(out_ff.read_text(encoding="utf-8"))
    assert ff_rep["counts"]["passed"] == 1
    assert ff_rep["counts"]["failed"] == 1
    assert len(ff_rep["results"]) == 2
    assert env_file.read_text(encoding="utf-8").startswith(
        f"{fake_mesa}|26.8.1|{tmp_path / 'scratch' / '01_ok'}"
    )

    # Without --fail-fast, 03_later runs even though 02_fail failed.
    out_cont = tmp_path / "cont.json"
    rc_cont = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--mesa-dir",
            str(fake_mesa),
            "--json-out",
            str(out_cont),
        ]
    )
    assert rc_cont == 1
    assert marker_file.is_file()
    cont_rep = json.loads(out_cont.read_text(encoding="utf-8"))
    assert cont_rep["counts"]["passed"] == 2
    assert cont_rep["counts"]["failed"] == 1

    # Missing MESA tree reports clean failure rather than crashing.
    out_missing = tmp_path / "missing.json"
    rc_missing = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--mesa-dir",
            str(tmp_path / "nonexistent_mesa"),
            "--suite",
            "01_ok",
            "--json-out",
            str(out_missing),
        ]
    )
    assert rc_missing == 1
    miss_rep = json.loads(out_missing.read_text(encoding="utf-8"))
    assert miss_rep["results"][0]["status"] == "failed"
    assert "MESA_DIR missing valid tree" in miss_rep["results"][0]["reason"]
