# SPDX-License-Identifier: GPL-3.0-or-later
"""Hermetic unit tests for oracle_suites.toml and run_all_oracles.py."""

from __future__ import annotations

import json
import os
import pathlib
import stat
import subprocess
import sys
import tomllib

import pytest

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
