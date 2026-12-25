# SPDX-License-Identifier: GPL-3.0-or-later
"""Hermetic unit tests for oracle_suites.toml and run_all_oracles.py."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import stat
import subprocess
import sys
import tomllib
import types
from collections.abc import Sequence

import pytest
import yaml

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "mesa_reference"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_all_oracles  # noqa: E402
import run_module_hex_tests  # noqa: E402


def _write_custom_bundles_manifest(path: pathlib.Path) -> pathlib.Path:
    """Write a bundles.toml manifest declaring MESA 26.4.1 and 26.8.1."""
    path.write_text(
        "[upstream_reference]\n"
        'name = "MESA 26.4.1"\n'
        'version_number = "r26.4.1"\n'
        'git_tag = "26.4.1"\n'
        'git_commit = "c8c202662922a22b3efefa824473ad615c623afd"\n'
        'release_date = "2026-04-23"\n'
        'zenodo_record = "19722306"\n'
        'zenodo_doi = "10.5281/zenodo.19722306"\n'
        'archive = "mesa-26.04.1.zip"\n'
        'archive_md5 = "994fd28f38da92efc80e38ca11d8317b"\n'
        'sdk_version = "x86_64-linux-26.6.1"\n'
        'sdk_zenodo_record = "20598423"\n'
        'compiler = "gfortran 15.2.0"\n'
        'math_backend = "CRMATH"\n\n'
        "[release]\n"
        'repo = "joshspeagle/SPYRES"\n'
        'tag = "data-v1"\n\n'
        "[[upstream_releases]]\n"
        'name = "MESA 26.8.1"\n'
        'version_number = "r26.8.1"\n'
        'git_tag = "26.8.1"\n'
        'git_commit = "abcdef0123456789"\n'
        'release_date = "2026-08-15"\n'
        'zenodo_record = "20000001"\n'
        'zenodo_doi = "10.5281/zenodo.20000001"\n'
        'archive = "mesa-26.8.1.zip"\n'
        'archive_md5 = "0123456789abcdef"\n'
        'sdk_version = "x86_64-linux-26.8.0"\n'
        'sdk_zenodo_record = "20000002"\n'
        'compiler = "gfortran 16.0.0"\n'
        'math_backend = "CRMATH"\n',
        encoding="utf-8",
    )
    return path


def _make_executable(path: pathlib.Path, content: str) -> None:
    """Create an executable script file at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)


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

    custom_bundles = _write_custom_bundles_manifest(tmp_path / "bundles.toml")
    # Unlisted release without manifest entry exits 2 cleanly.
    assert (
        run_all_oracles.main(
            [
                "--repo-root",
                str(repo),
                "--manifest",
                str(manifest),
                "--mesa-release",
                "26.8.1",
                "--dry-run",
            ]
        )
        == 2
    )

    dry_json = tmp_path / "dry.json"
    rc_dry = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--bundles-manifest",
            str(custom_bundles),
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
    dry_text = dry_json.read_text(encoding="utf-8")
    assert str(tmp_path) not in dry_text
    dry_report = json.loads(dry_text)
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

    custom_bundles = _write_custom_bundles_manifest(tmp_path / "bundles.toml")
    out_ff = tmp_path / "ff.json"
    rc_ff = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--bundles-manifest",
            str(custom_bundles),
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
    for key in ("mesa_dir", "mesasdk_root", "scratch_dir", "out_dir"):
        assert str(tmp_path) not in str(ff_rep[key])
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
    assert str(tmp_path) not in miss_rep["results"][0]["reason"]
    for key in ("mesa_dir", "mesasdk_root", "scratch_dir", "out_dir"):
        assert str(tmp_path) not in str(miss_rep[key])


def test_run_all_oracles_scratch_isolation_and_allow_overwrite_guards(
    tmp_path: pathlib.Path,
) -> None:
    """Protect committed files without --allow-overwrite on a clean git tree."""
    repo = tmp_path / "git_repo"
    suite_dir = repo / "suite_a"
    suite_dir.mkdir(parents=True)
    committed = suite_dir / "mesa_26_4_1_out.tsv"
    committed.write_text("original\n", encoding="utf-8")
    manifest = repo / "oracle_suites.toml"
    manifest.write_text(
        "schema_version = 1\n"
        "[[suites]]\n"
        'id = "suite_a"\n'
        'kind = "driver"\n'
        'description = "Respects OUT_DIR"\n'
        'workdir = "suite_a"\n'
        'modules = ["const"]\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        "commands = [\n"
        '  "echo regenerated > '
        '\\"${OUT_DIR:-.}/mesa_${RELEASE_SLUG:-26_4_1}_out.tsv\\"",\n'
        "]\n\n"
        "[[suites]]\n"
        'id = "rogue_suite"\n'
        'kind = "driver"\n'
        'description = "Modifies repo directly"\n'
        'workdir = "suite_a"\n'
        'modules = ["const"]\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        "commands = [\n"
        '  "echo dirty > mesa_26_4_1_out.tsv",\n'
        "]\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "add", "."], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    # 1. Default run isolates OUT_DIR into scratch and leaves repo untouched.
    out_root = tmp_path / "scratch_out"
    rc_iso = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--suite",
            "suite_a",
            "--scratch-dir",
            str(tmp_path / "scratch"),
            "--out-dir",
            str(out_root),
        ]
    )
    assert rc_iso == 0
    assert (out_root / "suite_a" / "mesa_26_4_1_out.tsv").read_text(
        encoding="utf-8"
    ) == "regenerated\n"
    assert committed.read_text(encoding="utf-8") == "original\n"

    # 2. Refuses repo --out-dir or --scratch-dir without --allow-overwrite.
    assert (
        run_all_oracles.main(
            [
                "--repo-root",
                str(repo),
                "--manifest",
                str(manifest),
                "--suite",
                "suite_a",
                "--out-dir",
                str(repo / "suite_a"),
            ]
        )
        == 2
    )
    assert (
        run_all_oracles.main(
            [
                "--repo-root",
                str(repo),
                "--manifest",
                str(manifest),
                "--suite",
                "suite_a",
                "--scratch-dir",
                str(repo / "tmp_scratch"),
            ]
        )
        == 2
    )

    # 3. Runtime guard fails a rogue suite modifying repo in scratch mode.
    rogue_json = tmp_path / "rogue.json"
    rc_rogue = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--suite",
            "rogue_suite",
            "--scratch-dir",
            str(tmp_path / "scratch_rogue"),
            "--json-out",
            str(rogue_json),
        ]
    )
    assert rc_rogue == 1
    rogue_rep = json.loads(rogue_json.read_text(encoding="utf-8"))
    assert "without --allow-overwrite" in rogue_rep["results"][0]["reason"]

    # 4. --allow-overwrite refuses when git working tree is dirty.
    assert (
        run_all_oracles.main(
            [
                "--repo-root",
                str(repo),
                "--manifest",
                str(manifest),
                "--suite",
                "suite_a",
                "--allow-overwrite",
            ]
        )
        == 2
    )

    # 5. Clean tree + --allow-overwrite permits updating committed output.
    committed.write_text("original\n", encoding="utf-8")
    rc_ow = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--suite",
            "suite_a",
            "--allow-overwrite",
        ]
    )
    assert rc_ow == 0
    assert committed.read_text(encoding="utf-8") == "regenerated\n"


def test_run_all_oracles_pinned_sdk_and_non_login_shell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Enforce pinned mesasdk_version, no system fallback, non-login bash."""
    repo = tmp_path / "repo"
    (repo / "sdk_suite").mkdir(parents=True)
    probe_out = tmp_path / "sdk_out" / "sdk_check" / "shell_probe.txt"
    manifest = repo / "oracle_suites.toml"
    manifest.write_text(
        "schema_version = 1\n"
        "[[suites]]\n"
        'id = "sdk_check"\n'
        'kind = "driver"\n'
        'description = "Requires pinned MESA SDK"\n'
        'workdir = "sdk_suite"\n'
        'modules = ["const"]\n'
        "requires_mesa = false\n"
        "requires_sdk = true\n"
        "runnable_in_batch = true\n"
        "commands = [\n"
        '  "printf \'%s|%s|%s\' \\"${MESASDK_INIT_RAN:-0}\\" '
        '\\"$-\\" \\"$(mesasdk_version)\\" > '
        '\\"${OUT_DIR}/shell_probe.txt\\"",\n'
        "]\n",
        encoding="utf-8",
    )

    # Even with gfortran on PATH, missing/wrong MESASDK_ROOT must fail.
    sys_bin = tmp_path / "sys_bin"
    _make_executable(sys_bin / "gfortran", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv(
        "PATH", f"{sys_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"
    )
    monkeypatch.delenv("MANPATH", raising=False)

    bad_sdk = tmp_path / "wrong_sdk"
    _make_executable(bad_sdk / "bin" / "gfortran", "#!/bin/sh\nexit 0\n")
    _make_executable(bad_sdk / "bin" / "mesasdk_init.sh", "export X=1\n")
    _make_executable(
        bad_sdk / "bin" / "mesasdk_version",
        "#!/bin/sh\necho 'x86_64-linux-25.0.0'\n",
    )
    bad_json = tmp_path / "bad_sdk.json"
    rc_bad = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--mesasdk-root",
            str(bad_sdk),
            "--json-out",
            str(bad_json),
        ]
    )
    assert rc_bad == 1
    bad_rep = json.loads(bad_json.read_text(encoding="utf-8"))
    assert "mismatch" in bad_rep["results"][0]["reason"]
    assert str(tmp_path) not in bad_json.read_text(encoding="utf-8")

    # Exact pinned SDK version sources mesasdk_init.sh cleanly without -l.
    good_sdk = tmp_path / "good_sdk"
    _make_executable(good_sdk / "bin" / "gfortran", "#!/bin/sh\nexit 0\n")
    _make_executable(
        good_sdk / "bin" / "mesasdk_version",
        "#!/bin/sh\necho 'x86_64-linux-26.6.1'\n",
    )
    _make_executable(
        good_sdk / "bin" / "mesasdk_init.sh",
        'test "${MANPATH}" != "unused" || true\nexport MESASDK_INIT_RAN=yes\n',
    )
    ok_json = tmp_path / "ok_sdk.json"
    rc_ok = run_all_oracles.main(
        [
            "--repo-root",
            str(repo),
            "--manifest",
            str(manifest),
            "--mesasdk-root",
            str(good_sdk),
            "--out-dir",
            str(tmp_path / "sdk_out"),
            "--json-out",
            str(ok_json),
        ]
    )
    assert rc_ok == 0
    ran, flags, ver = probe_out.read_text(encoding="utf-8").split("|")
    assert ran == "yes"
    assert "l" not in flags
    assert ver == "x86_64-linux-26.6.1"


def test_run_module_hex_tests_preserves_default_compiler_and_package_count(
    tmp_path: pathlib.Path,
) -> None:
    """Keep compiler label and total_packages_in_install under --modules."""
    mesa_dir = tmp_path / "mesa"
    (mesa_dir / "lib").mkdir(parents=True)
    (mesa_dir / "sample").mkdir(parents=True)
    sdk_root = tmp_path / "mesasdk"
    _make_executable(
        sdk_root / "bin" / "mesasdk_init.sh",
        'export PATH="$MESASDK_ROOT/bin:$PATH"\n',
    )
    _make_executable(
        sdk_root / "bin" / "gfortran.exec",
        "#!/bin/sh\necho 'gcc stub'\n",
    )
    gt_root = tmp_path / "gt"
    out_root = tmp_path / "out_hex"
    run_module_hex_tests.main(
        [
            "--mesa-dir",
            str(mesa_dir),
            "--mesasdk-root",
            str(sdk_root),
            "--ground-truth-root",
            str(gt_root),
            "--out-root",
            str(out_root),
            "--modules",
            "sample",
        ]
    )
    flags_json = json.loads(
        (out_root / "compiler_fp_flags.json").read_text(encoding="utf-8")
    )
    golden_flags = json.loads(
        (
            REPO_ROOT
            / "tests"
            / "fixtures"
            / "golden"
            / "module_hex"
            / "compiler_fp_flags.json"
        ).read_text(encoding="utf-8")
    )
    assert (
        flags_json["compiler_executable"] == golden_flags["compiler_executable"]
    )
    summary = json.loads(
        (out_root / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["total_packages_in_install"] == len(
        run_module_hex_tests.MODULES_IN_INSTALL_ORDER
    )
    assert len(summary["modules"]) == 1


def _write_synthetic_oracle_repo(
    root: pathlib.Path,
    *,
    extra_subdirs: Sequence[str] = (),
    meta_subdirs: Sequence[str] = ("recipes",),
    metadata_extra: str = "",
    exempt_toml: str = "",
) -> tuple[pathlib.Path, pathlib.Path]:
    """Create a minimal synthetic repository with ``oracle_suites.toml``."""
    bm_dir = root / "benchmarks" / "fortran_mesa"
    (bm_dir / "recipes").mkdir(parents=True, exist_ok=True)
    (bm_dir / "suite_a").mkdir(parents=True, exist_ok=True)
    for sub in extra_subdirs:
        (bm_dir / sub).mkdir(parents=True, exist_ok=True)
    manifest = bm_dir / "oracle_suites.toml"
    recipe_file = bm_dir / "recipes" / "suite_a.toml"
    recipe_file.write_text(
        "schema_version = 1\n\n"
        "[recipe]\n"
        'id = "suite_a"\n'
        'kind = "driver"\n'
        'description = "Synthetic suite A"\n'
        'modules = ["const"]\n'
        'mesa_version = "r26.4.1"\n'
        'math_backend = "CRMATH"\n'
        'workdir = "benchmarks/fortran_mesa/suite_a"\n'
        "requires_mesa = false\n"
        "pristine_mesa_safe = true\n"
        "deterministic = true\n"
        'sources = ["benchmarks/fortran_mesa/oracle_suites.toml"]\n'
        'commands = ["echo ok"]\n'
        'outputs = ["benchmarks/fortran_mesa/suite_a/out.txt"]\n',
        encoding="utf-8",
    )
    meta_toml = json.dumps(list(meta_subdirs))
    manifest.write_text(
        "schema_version = 1\n\n"
        "[metadata]\n"
        f"meta_subdirs = {meta_toml}\n"
        f"{metadata_extra}"
        f"{exempt_toml}\n"
        "[[suites]]\n"
        'id = "suite_a"\n'
        'kind = "driver"\n'
        'description = "Synthetic suite A"\n'
        'workdir = "benchmarks/fortran_mesa/suite_a"\n'
        'covered_subdirs = ["suite_a"]\n'
        'modules = ["const"]\n'
        'recipe = "benchmarks/fortran_mesa/recipes/suite_a.toml"\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        'commands = ["echo ok"]\n',
        encoding="utf-8",
    )
    return root, manifest


def test_run_all_oracles_check_alias_passes_on_repo_root(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--check`` and ``--check-manifest`` pass on repo root and print."""
    rc = run_all_oracles.main(["--check"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Validated " in captured.out
    assert "oracle_suites.toml" in captured.out

    rc_alias = run_all_oracles.main(["--check-manifest"])
    assert rc_alias == 0

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "run_all_oracles.py"),
            "--check",
            "--repo-root",
            str(REPO_ROOT),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Validated " in proc.stdout
    assert "oracle_suites.toml" in proc.stdout


def test_validate_oracle_manifest_fails_closed_on_uncatalogued_subdir(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Uncatalogued directories under ``benchmarks/fortran_mesa`` fail."""
    repo, manifest = _write_synthetic_oracle_repo(
        tmp_path / "repo_uncat",
        extra_subdirs=("uncatalogued_dir", "build", ".hidden_cache"),
    )
    errors = run_all_oracles.validate_oracle_manifest(manifest, repo)
    assert len(errors) == 3
    assert any("uncatalogued_dir" in err for err in errors)
    assert any("build" in err for err in errors)
    assert any(".hidden_cache" in err for err in errors)

    rc = run_all_oracles.main(
        ["--check", "--repo-root", str(repo), "--manifest", str(manifest)]
    )
    captured = capsys.readouterr()
    assert rc != 0
    assert "ERROR:" in captured.err
    assert "uncatalogued_dir" in captured.err
    assert "build" in captured.err
    assert ".hidden_cache" in captured.err

    # Missing benchmarks/fortran_mesa directory also fails closed.
    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir()
    missing_bm_errors = run_all_oracles.validate_oracle_manifest(
        manifest, empty_repo
    )
    assert any("benchmarks/fortran_mesa" in err for err in missing_bm_errors)


def test_validate_oracle_manifest_skips_only_gitignored_subdirs(
    tmp_path: pathlib.Path,
) -> None:
    """Only directories matched by ``git check-ignore`` are skipped."""
    repo, manifest = _write_synthetic_oracle_repo(
        tmp_path / "repo_gitignored",
        extra_subdirs=("uncatalogued_dir", "build", ".hidden_cache"),
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / ".gitignore").write_text("build/\n", encoding="utf-8")

    errors = run_all_oracles.validate_oracle_manifest(manifest, repo)
    assert len(errors) == 2
    assert any("uncatalogued_dir" in err for err in errors)
    assert any(".hidden_cache" in err for err in errors)
    assert not any("build" in err for err in errors)


def test_validate_oracle_manifest_rejects_disallowed_meta_subdir(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Only pinned ``ALLOWED_META_SUBDIRS`` may bypass exempt reasons."""
    repo, manifest = _write_synthetic_oracle_repo(
        tmp_path / "repo_bad_meta",
        extra_subdirs=("zz_new_oracle",),
        meta_subdirs=("recipes", "zz_new_oracle"),
    )
    errors = run_all_oracles.validate_oracle_manifest(manifest, repo)
    assert any("disallowed meta_subdir 'zz_new_oracle'" in e for e in errors)
    assert any("zz_new_oracle: uncatalogued subdirectory" in e for e in errors)

    rc = run_all_oracles.main(
        ["--check", "--repo-root", str(repo), "--manifest", str(manifest)]
    )
    captured = capsys.readouterr()
    assert rc != 0
    assert "disallowed meta_subdir 'zz_new_oracle'" in captured.err


def test_validate_oracle_manifest_accepts_valid_exempt_subdir(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Explicit ``[[metadata.exempt_subdirs]]`` with reason passes checks."""
    repo, manifest = _write_synthetic_oracle_repo(
        tmp_path / "repo_exempt_ok",
        extra_subdirs=("scratch_notes",),
        exempt_toml=(
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "scratch_notes"\n'
            'reason = "Standalone reference notes outside suite runs."\n'
        ),
    )
    parsed = run_all_oracles.load_oracle_manifest(manifest)
    assert parsed.exempt_subdirs == (
        run_all_oracles.ExemptSubdirSpec(
            subdir="scratch_notes",
            reason="Standalone reference notes outside suite runs.",
        ),
    )
    assert run_all_oracles.validate_oracle_manifest(manifest, repo) == []
    rc = run_all_oracles.main(["--check", "--repo-root", str(repo)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Validated 1 oracle suites" in captured.out


@pytest.mark.parametrize(
    ("metadata_extra", "exempt_toml", "expected_substr"),
    [
        (
            "",
            "\n[[metadata.exempt_subdirs]]\nsubdir = 'extra_ok'\n",
            "reason",
        ),
        (
            "",
            '\n[[metadata.exempt_subdirs]]\nsubdir = "extra_ok"\nreason = ""\n',
            "non-empty",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "extra_ok"\nreason = "   \t "\n',
            "non-empty",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "extra_ok"\nreason = 123\n',
            "string",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "extra_ok"\nreason = true\n',
            "string",
        ),
        (
            "",
            '\n[[metadata.exempt_subdirs]]\nreason = "Valid reason"\n',
            "subdir",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = 42\nreason = "Valid reason"\n',
            "string",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "   "\nreason = "Valid reason"\n',
            "non-empty",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "../escape"\nreason = "Valid reason"\n',
            "direct subdirectory",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "extra_ok"\nreason = "Valid"\nunknown = "x"\n',
            "unexpected",
        ),
        (
            'exempt_subdirs = "not_a_list"\n',
            "",
            "list of tables",
        ),
        (
            'exempt_subdirs = ["extra_ok"]\n',
            "",
            "table",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "extra_ok"\nreason = "First"\n'
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "extra_ok"\nreason = "Second"\n',
            "duplicate exempt_subdir",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "recipes"\nreason = "Overlaps meta"\n',
            "overlaps with meta_subdirs",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "suite_a"\nreason = "Overlaps suite"\n',
            "overlaps with covered_subdirs",
        ),
        (
            "",
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "missing_dir"\nreason = "Does not exist"\n',
            "missing under benchmarks/fortran_mesa",
        ),
    ],
)
def test_validate_oracle_manifest_rejects_invalid_exempt_subdirs(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    metadata_extra: str,
    exempt_toml: str,
    expected_substr: str,
) -> None:
    """Malformed, blank, duplicate, overlapping, or missing exemptions fail."""
    repo, manifest = _write_synthetic_oracle_repo(
        tmp_path / "repo_bad_exempt",
        extra_subdirs=("extra_ok",),
        metadata_extra=metadata_extra,
        exempt_toml=exempt_toml,
    )
    errors = run_all_oracles.validate_oracle_manifest(manifest, repo)
    assert errors, "Expected validation error for invalid exempt_subdirs"
    assert any(expected_substr in err for err in errors), errors

    rc = run_all_oracles.main(
        ["--check", "--repo-root", str(repo), "--manifest", str(manifest)]
    )
    captured = capsys.readouterr()
    assert rc != 0
    assert "ERROR:" in captured.err


def test_validate_oracle_manifest_rejects_file_as_exempt_subdir(
    tmp_path: pathlib.Path,
) -> None:
    """An exempt_subdir pointing to a regular file instead of a dir fails."""
    repo, manifest = _write_synthetic_oracle_repo(
        tmp_path / "repo_exempt_file",
        exempt_toml=(
            "\n[[metadata.exempt_subdirs]]\n"
            'subdir = "just_a_file"\n'
            'reason = "Regular file should not count as a directory."\n'
        ),
    )
    (repo / "benchmarks" / "fortran_mesa" / "just_a_file").write_text(
        "not a dir\n", encoding="utf-8"
    )
    errors = run_all_oracles.validate_oracle_manifest(manifest, repo)
    assert any("missing under benchmarks/fortran_mesa" in err for err in errors)


def test_validate_oracle_manifest_enforces_recipe_and_command_reasons(
    tmp_path: pathlib.Path,
) -> None:
    """Missing recipes and empty commands fail closed unless reasoned."""
    # 1. Missing recipe without a reason fails closed.
    repo_no_rec, manifest_no_rec = _write_synthetic_oracle_repo(
        tmp_path / "repo_no_rec",
        extra_subdirs=("suite_b",),
    )
    manifest_no_rec.write_text(
        manifest_no_rec.read_text(encoding="utf-8") + "\n[[suites]]\n"
        'id = "suite_b"\n'
        'kind = "driver"\n'
        'description = "Unlinked suite B"\n'
        'workdir = "benchmarks/fortran_mesa/suite_b"\n'
        'covered_subdirs = ["suite_b"]\n'
        'modules = ["const"]\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        'commands = ["echo b"]\n',
        encoding="utf-8",
    )
    errs_no_rec = run_all_oracles.validate_oracle_manifest(
        manifest_no_rec, repo_no_rec
    )
    assert any(
        "suite_b: missing recipe without non_runnable_reason" in err
        for err in errs_no_rec
    ), errs_no_rec

    # 2. Unreasoned empty commands fail closed.
    repo_empty, manifest_empty = _write_synthetic_oracle_repo(
        tmp_path / "repo_empty_cmd",
        extra_subdirs=("suite_empty",),
    )
    manifest_empty.write_text(
        manifest_empty.read_text(encoding="utf-8") + "\n[[suites]]\n"
        'id = "suite_empty"\n'
        'kind = "audit"\n'
        'description = "Unreasoned empty suite"\n'
        'workdir = "benchmarks/fortran_mesa/suite_empty"\n'
        'covered_subdirs = ["suite_empty"]\n'
        'modules = ["const"]\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = false\n"
        "commands = []\n",
        encoding="utf-8",
    )
    errs_empty = run_all_oracles.validate_oracle_manifest(
        manifest_empty, repo_empty
    )
    assert any(
        "suite_empty: empty commands without non_runnable_reason" in err
        for err in errs_empty
    ), errs_empty

    # 3. Reasoned non-runnable suite passes; conflicts and blank reasons fail.
    repo_nr, manifest_nr = _write_synthetic_oracle_repo(
        tmp_path / "repo_non_runnable",
        extra_subdirs=("suite_static",),
    )
    manifest_nr.write_text(
        manifest_nr.read_text(encoding="utf-8") + "\n[[suites]]\n"
        'id = "suite_static"\n'
        'kind = "audit"\n'
        'description = "Static audit table"\n'
        'workdir = "benchmarks/fortran_mesa/suite_static"\n'
        'covered_subdirs = ["suite_static"]\n'
        'modules = ["const"]\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = false\n"
        "commands = []\n"
        'non_runnable_reason = "Static reference table without generator."\n',
        encoding="utf-8",
    )
    assert run_all_oracles.validate_oracle_manifest(manifest_nr, repo_nr) == []

    # 4. non_runnable_reason conflicts with commands or runnable_in_batch=true.
    manifest_nr.write_text(
        manifest_nr.read_text(encoding="utf-8").replace(
            "runnable_in_batch = false\ncommands = []\n",
            'runnable_in_batch = true\ncommands = ["echo nope"]\n',
        ),
        encoding="utf-8",
    )
    errs_conflict = run_all_oracles.validate_oracle_manifest(
        manifest_nr, repo_nr
    )
    assert any("runnable_in_batch=true" in err for err in errs_conflict)
    assert any("requires empty commands" in err for err in errs_conflict)

    # 5. Reasoned no_recipe_reason passes; conflict with recipe or blank fails.
    repo_nrr, manifest_nrr = _write_synthetic_oracle_repo(
        tmp_path / "repo_no_recipe_reason",
        extra_subdirs=("suite_stdout",),
    )
    base_nrr = manifest_nrr.read_text(encoding="utf-8")
    manifest_nrr.write_text(
        base_nrr + "\n[[suites]]\n"
        'id = "suite_stdout"\n'
        'kind = "driver"\n'
        'description = "Stdout-only driver"\n'
        'workdir = "benchmarks/fortran_mesa/suite_stdout"\n'
        'covered_subdirs = ["suite_stdout"]\n'
        'modules = ["const"]\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        'commands = ["echo bits"]\n'
        'no_recipe_reason = "Prints output to stdout only."\n',
        encoding="utf-8",
    )
    assert (
        run_all_oracles.validate_oracle_manifest(manifest_nrr, repo_nrr) == []
    )

    manifest_nrr.write_text(
        base_nrr + "\n[[suites]]\n"
        'id = "suite_stdout"\n'
        'kind = "driver"\n'
        'description = "Blank reason"\n'
        'workdir = "benchmarks/fortran_mesa/suite_stdout"\n'
        'covered_subdirs = ["suite_stdout"]\n'
        'modules = ["const"]\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        'commands = ["echo bits"]\n'
        'no_recipe_reason = "   "\n',
        encoding="utf-8",
    )
    errs_blank = run_all_oracles.validate_oracle_manifest(
        manifest_nrr, repo_nrr
    )
    assert any("non-empty" in err for err in errs_blank)

    manifest_nrr.write_text(
        base_nrr + "\n[[suites]]\n"
        'id = "suite_stdout"\n'
        'kind = "driver"\n'
        'description = "Both recipe and no_recipe_reason"\n'
        'workdir = "benchmarks/fortran_mesa/suite_stdout"\n'
        'covered_subdirs = ["suite_stdout"]\n'
        'modules = ["const"]\n'
        'recipe = "benchmarks/fortran_mesa/recipes/suite_a.toml"\n'
        "requires_mesa = false\n"
        "requires_sdk = false\n"
        "runnable_in_batch = true\n"
        'commands = ["echo bits"]\n'
        'no_recipe_reason = "Redundant reason."\n',
        encoding="utf-8",
    )
    errs_both = run_all_oracles.validate_oracle_manifest(manifest_nrr, repo_nrr)
    assert any(
        "no_recipe_reason conflicts with linked recipe" in err
        for err in errs_both
    )


def _load_select_jobs_module() -> types.ModuleType:
    """Load ``scripts/ci/select_jobs.py`` for workflow filter checks."""
    path = REPO_ROOT / "scripts" / "ci" / "select_jobs.py"
    spec = importlib.util.spec_from_file_location("select_jobs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ci_workflow_runs_oracle_catalog_check_and_triggers_on_changes() -> (
    None
):
    """CI ``docs`` job runs ``run_all_oracles.py --check`` on every run."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    ci_doc = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(ci_doc, dict)
    docs_job = ci_doc["jobs"]["docs"]
    assert "needs" not in docs_job
    assert docs_job["if"] == (
        "github.event_name != 'pull_request' || "
        "!github.event.pull_request.draft"
    )

    step_runs = [
        str(step["run"])
        for step in docs_job["steps"]
        if isinstance(step, dict) and "run" in step
    ]
    verify_run = next(
        r
        for r in step_runs
        if "scripts/mesa_reference/extract_testhub.py --check" in r
    )
    lines = [ln.strip() for ln in verify_run.splitlines() if ln.strip()]
    testhub_idx = lines.index(
        "python scripts/mesa_reference/extract_testhub.py --check"
    )
    assert (
        lines[testhub_idx + 1]
        == "python scripts/mesa_reference/run_all_oracles.py --check"
    )

    lint_run = next(r for r in step_runs if "ruff format --check" in r)
    for cmd_prefix in ("ruff format --check", "ruff check", "mypy --strict"):
        matching = [
            ln for ln in lint_run.splitlines() if cmd_prefix in ln.strip()
        ]
        assert matching and (
            "scripts/mesa_reference/run_all_oracles.py" in matching[0]
        )

    sel = _load_select_jobs_module()
    everything = {
        "rust": True,
        "python": True,
        "engine_runs": True,
        "frozen_gates": False,
    }
    for changed in (
        "benchmarks/fortran_mesa/oracle_suites.toml",
        "benchmarks/fortran_mesa/new_oracle/Makefile",
        "benchmarks/fortran_mesa/new_oracle/README.md",
        "scripts/mesa_reference/run_all_oracles.py",
    ):
        assert sel.select([changed], "pull_request") == everything, changed
