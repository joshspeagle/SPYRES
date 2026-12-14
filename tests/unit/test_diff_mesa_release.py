# SPDX-License-Identifier: GPL-3.0-or-later
"""Hermetic unit tests for upstream release config and diff_mesa_release.py."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import pytest

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "mesa_reference"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _release_config  # noqa: E402
import diff_mesa_release  # noqa: E402

from spyres.data import fetch  # noqa: E402
from spyres.testing.inventory import (  # noqa: E402
    _fortran_routines,
    routine_inventory,
)


def _sha_lines(text: str) -> tuple[str, int]:
    raw = text.encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), len(raw.splitlines())


def _write_synthetic_repo(root: pathlib.Path) -> tuple[str, str, str]:
    """Create minimal synthetic repo metadata plus baseline MESA tree."""
    base_alpha = (
        "module alpha_mod\n"
        "contains\n"
        "subroutine alpha_keep(x)\n"
        "  integer, intent(inout) :: x\n"
        "  x = x + 1\n"
        "end subroutine alpha_keep\n"
        "subroutine alpha_change(y)\n"
        "  integer, intent(inout) :: y\n"
        "  y = y + 2\n"
        "end subroutine alpha_change\n"
        "subroutine alpha_drop(z)\n"
        "  integer, intent(inout) :: z\n"
        "  z = z + 3\n"
        "end subroutine alpha_drop\n"
        "end module alpha_mod\n"
    )
    base_beta = (
        "subroutine beta_sub(a)\n"
        "  integer, intent(inout) :: a\n"
        "  a = a * 2\n"
        "end subroutine beta_sub\n"
    )
    base_unported = (
        "subroutine gamma_gone()\n  continue\nend subroutine gamma_gone\n"
    )

    sha_a, lines_a = _sha_lines(base_alpha)
    sha_b, lines_b = _sha_lines(base_beta)
    sha_g, lines_g = _sha_lines(base_unported)

    manifest_dir = root / "benchmarks" / "dashboard" / "port_manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "_metadata.toml").write_text(
        "[metadata]\n"
        "schema_version = 1\n"
        'upstream_version = "r26.4.1"\n'
        'upstream_commit = "c8c202662922a22b3efefa824473ad615c623afd"\n'
        'archive_md5 = "994fd28f38da92efc80e38ca11d8317b"\n',
        encoding="utf-8",
    )
    (manifest_dir / "test_entries.toml").write_text(
        "[[files]]\n"
        'upstream_path = "star/private/alpha.f90"\n'
        'module = "star"\n'
        f"upstream_lines = {lines_a}\n"
        f'upstream_sha256 = "{sha_a}"\n'
        'spyres_files = ["crates/spyres-star/src/alpha.rs"]\n'
        "[files.routine_map]\n"
        'alpha_change = "crates/spyres-star/src/alpha.rs::alpha_change"\n'
        "\n"
        "[[files]]\n"
        'upstream_path = "eos/private/beta.f90"\n'
        'module = "eos"\n'
        f"upstream_lines = {lines_b}\n"
        f'upstream_sha256 = "{sha_b}"\n'
        'spyres_files = ["crates/spyres-eos/src/beta.rs"]\n'
        "\n"
        "[[files]]\n"
        'upstream_path = "kap/private/gamma.f90"\n'
        'module = "kap"\n'
        f"upstream_lines = {lines_g}\n"
        f'upstream_sha256 = "{sha_g}"\n'
        "spyres_files = []\n",
        encoding="utf-8",
    )

    inv_files: dict[str, object] = {}
    for rel, txt, sha, lcnt in (
        ("star/private/alpha.f90", base_alpha, sha_a, lines_a),
        ("eos/private/beta.f90", base_beta, sha_b, lines_b),
        ("kap/private/gamma.f90", base_unported, sha_g, lines_g),
    ):
        parsed = _fortran_routines.parse_fortran(txt.splitlines(), ".f90")
        inv_files[rel] = {
            "sha256": sha,
            "lines": lcnt,
            "outside": parsed.outside_lines,
            "routines": [
                [r.name, r.kind, r.parent, r.first, r.last]
                for r in parsed.routines
            ],
        }
    inv_path = root / routine_inventory.INVENTORY_RELPATH
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_path.write_text(
        json.dumps({"header": {}, "files": inv_files}, indent=2) + "\n",
        encoding="utf-8",
    )

    nml_keys = root / diff_mesa_release.DEFAULT_NAMELIST_KEYS_REL
    nml_keys.parent.mkdir(parents=True, exist_ok=True)
    nml_keys.write_text(
        "[controls]\ninitial_mass\nuse_ledoux_criterion\n",
        encoding="utf-8",
    )
    return base_alpha, base_beta, base_unported


def _write_mesa_tree(
    mesa_dir: pathlib.Path,
    version_str: str,
    files: dict[str, str],
) -> None:
    (mesa_dir / "data").mkdir(parents=True, exist_ok=True)
    (mesa_dir / "data" / "version_number").write_text(
        f"{version_str}\n", encoding="utf-8"
    )
    for rel, content in files.items():
        dst = mesa_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")


def test_canonical_release_config_defaults_and_overrides(
    tmp_path: pathlib.Path,
) -> None:
    """Verify bundles.toml release helper defaults and release overrides."""
    cfg = _release_config.load_config()
    assert cfg.mesa_release == "26.4.1"
    assert cfg.mesa_release_slug == "26_4_1"
    assert cfg.sdk_short_version == "26.6.1"
    assert cfg.release.tag == "data-v1"
    assert cfg.default_mesa_dirname == "mesa-26.04.1"
    assert cfg.default_ground_truth_dirname == "mesa-ground-truth-26.4.1"
    assert cfg.default_mesasdk_dirname == "mesasdk-26.6.1"
    assert cfg.sdk_archive_name == "mesasdk-x86_64-linux-26.6.1.tar.gz"

    with pytest.raises(ValueError, match="missing:"):
        _release_config.load_config(
            mesa_release="26.8.1",
            sdk_version="x86_64-linux-26.8.0",
            bundle_tag="data-v2",
        )

    bumped = _release_config.load_config(
        mesa_release="26.8.1",
        git_commit="0123456789abcdef",
        release_date="2026-08-15",
        zenodo_record="20000001",
        zenodo_doi="10.5281/zenodo.20000001",
        archive_md5="fedcba0123456789",
        sdk_version="x86_64-linux-26.8.0",
        sdk_zenodo_record="20000002",
        bundle_tag="data-v2",
        compiler="gfortran 16.0.0",
        math_backend="CRMATH",
    )
    assert bumped.mesa_release == "26.8.1"
    assert bumped.upstream.version_number == "r26.8.1"
    assert bumped.upstream.sdk_version == "x86_64-linux-26.8.0"
    assert bumped.sdk_short_version == "26.8.0"
    assert bumped.release.tag == "data-v2"
    assert bumped.default_mesa_dirname == "mesa-26.8.1"
    assert bumped.default_ground_truth_dirname == "mesa-ground-truth-26.8.1"
    assert bumped.default_mesasdk_dirname == "mesasdk-26.8.0"

    custom_manifest = tmp_path / "bundles.toml"
    custom_manifest.write_text(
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
        'name = "MESA 27.1.0"\n'
        'version_number = "r27.1.0"\n'
        'git_tag = "27.1.0"\n'
        'git_commit = "deadbeefcafebabe"\n'
        'release_date = "2027-01-15"\n'
        'zenodo_record = "99999999"\n'
        'zenodo_doi = "10.5281/zenodo.99999999"\n'
        'archive = "mesa-27.01.0.tar.xz"\n'
        'archive_md5 = "0123456789abcdef"\n'
        'sdk_version = "x86_64-linux-27.1.0"\n'
        'sdk_zenodo_record = "88888888"\n'
        'compiler = "gfortran 16.0.0"\n'
        'math_backend = "CRMATH"\n',
        encoding="utf-8",
    )
    loaded = fetch.load_release_config(custom_manifest, mesa_release="27.1.0")
    assert loaded.upstream.git_commit == "deadbeefcafebabe"
    assert loaded.default_mesa_dirname == "mesa-27.01.0"
    assert loaded.upstream.compiler == "gfortran 16.0.0"


def test_diff_mesa_release_unchanged_tree_returns_clean_status(
    tmp_path: pathlib.Path,
) -> None:
    """Identical upstream sources and defaults yield zero diffs and exit 0."""
    repo = tmp_path / "repo"
    base_alpha, base_beta, base_gamma = _write_synthetic_repo(repo)
    defaults_ctrl = "initial_mass = 1.0d0\nuse_Ledoux_criterion = .false.\n"
    base_files = {
        "star/private/alpha.f90": base_alpha,
        "eos/private/beta.f90": base_beta,
        "kap/private/gamma.f90": base_gamma,
        "star/defaults/controls.defaults": defaults_ctrl,
    }
    base_mesa = tmp_path / "base_mesa"
    target_mesa = tmp_path / "target_mesa"
    _write_mesa_tree(base_mesa, "r26.4.1", base_files)
    _write_mesa_tree(target_mesa, "r26.4.1", base_files)

    rc = diff_mesa_release.main(
        [
            "--mesa-dir",
            str(target_mesa),
            "--base-mesa-dir",
            str(base_mesa),
            "--repo-root",
            str(repo),
            "--fail-on-diff",
        ]
    )
    assert rc == 0


def test_diff_mesa_release_reports_routines_defaults_and_priority(
    tmp_path: pathlib.Path,
) -> None:
    """Verify routine, defaults, added/removed files, and priority outputs."""
    repo = tmp_path / "repo"
    base_alpha, base_beta, base_gamma = _write_synthetic_repo(repo)
    base_defaults = "initial_mass = 1.0d0\nuse_Ledoux_criterion = .false.\n"
    base_mesa = tmp_path / "base_mesa"
    _write_mesa_tree(
        base_mesa,
        "r26.4.1",
        {
            "star/private/alpha.f90": base_alpha,
            "eos/private/beta.f90": base_beta,
            "kap/private/gamma.f90": base_gamma,
            "star/defaults/controls.defaults": base_defaults,
        },
    )

    # Modify alpha_change (and insert leading blank line so alpha_keep shifts
    # without changing body), drop alpha_drop, add alpha_new; modify beta.f90;
    # drop kap/private/gamma.f90; add star/private/delta.f90; update defaults.
    new_alpha = (
        "module alpha_mod\n"
        "contains\n"
        "subroutine alpha_new(w)\n"
        "  integer, intent(inout) :: w\n"
        "  w = w + 10\n"
        "end subroutine alpha_new\n"
        "subroutine alpha_keep(x)\n"
        "  integer, intent(inout) :: x\n"
        "  x = x + 1\n"
        "end subroutine alpha_keep\n"
        "subroutine alpha_change(y)\n"
        "  integer, intent(inout) :: y\n"
        "  y = y + 99\n"
        "  y = y + 1\n"
        "end subroutine alpha_change\n"
        "end module alpha_mod\n"
    )
    new_beta = (
        "subroutine beta_sub(a)\n"
        "  integer, intent(inout) :: a\n"
        "  a = a * 3\n"
        "  a = a + 1\n"
        "end subroutine beta_sub\n"
    )
    new_delta = (
        "subroutine delta_added()\n  continue\nend subroutine delta_added\n"
    )
    new_defaults = "initial_mass = 2.0d0\nnew_bumped_control = .true.\n"
    target_mesa = tmp_path / "target_mesa"
    _write_mesa_tree(
        target_mesa,
        "r26.8.1",
        {
            "star/private/alpha.f90": new_alpha,
            "eos/private/beta.f90": new_beta,
            "star/private/delta.f90": new_delta,
            "star/defaults/controls.defaults": new_defaults,
            "star/defaults/controls_dev.defaults": "dev_only_key = 1\n",
        },
    )

    json_out = tmp_path / "out" / "delta.json"
    md_out = tmp_path / "out" / "delta.md"
    rc = diff_mesa_release.main(
        [
            "--mesa-dir",
            str(target_mesa),
            "--base-mesa-dir",
            str(base_mesa),
            "--repo-root",
            str(repo),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
            "--fail-on-diff",
        ]
    )
    assert rc == 1
    assert json_out.is_file()
    assert md_out.is_file()

    report = json.loads(json_out.read_text(encoding="utf-8"))
    s = report["summary"]
    assert report["target"]["version_number"] == "r26.8.1"
    assert report["target"]["mesa_dir"] == "<mesa_dir>"
    assert report["baseline"]["defaults_baseline_path"] == "<base_mesa_dir>"
    assert str(tmp_path) not in json.dumps(report)
    assert s["modified_files"] == 2
    assert s["removed_files"] == 1
    assert s["added_files"] == 1
    assert s["routine_added"] == 2  # alpha_new + delta_added
    assert s["routine_removed"] == 2  # alpha_drop + gamma_gone
    assert s["routine_modified"] == 2  # alpha_change + beta_sub
    assert s["has_diff"] is True

    mod_by_path = {f["upstream_path"]: f for f in report["files"]["modified"]}
    alpha_routines = mod_by_path["star/private/alpha.f90"]["routines"]
    assert [r["name"] for r in alpha_routines["added"]] == ["alpha_new"]
    assert [r["name"] for r in alpha_routines["removed"]] == ["alpha_drop"]
    # alpha_keep shifted lines cleanly and was not falsely flagged modified.
    assert [r["name"] for r in alpha_routines["modified"]] == ["alpha_change"]

    # Priority queue ranks P0 (mapped routine changed) ahead of P2 (unmapped).
    ranked = report["affected_spyres_files"]
    assert [r["spyres_file"] for r in ranked] == [
        "crates/spyres-star/src/alpha.rs",
        "crates/spyres-eos/src/beta.rs",
    ]
    assert ranked[0]["priority"] == "P0_mapped_routine_changed"
    assert ranked[1]["priority"] == "P2_linked_file_changed"

    def_by_file = {f["rel_file"]: f for f in report["defaults"]["files"]}
    ctrl_diff = def_by_file["star/defaults/controls.defaults"]
    assert ctrl_diff["added_keys"] == ["new_bumped_control"]
    assert ctrl_diff["removed_keys"] == ["use_ledoux_criterion"]
    assert ctrl_diff["changed_values"] == [
        {"key": "initial_mass", "old_value": "1.0d0", "new_value": "2.0d0"}
    ]

    md = md_out.read_text(encoding="utf-8")
    assert "Priority `spyres_files` Review Queue" in md
    assert "crates/spyres-star/src/alpha.rs" in md
    assert "new_bumped_control" in md


def test_diff_mesa_release_namelist_fallback_and_unparseable_fortran(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Verify strict defaults baseline, opt-in namelist fallback, ranking."""
    monkeypatch.setenv(
        "SPYRES_DATA_DIR", str(tmp_path / "empty_cache" / "data")
    )
    repo = tmp_path / "repo"
    _write_synthetic_repo(repo)
    same_span_alpha = (
        "module alpha_mod\n"
        "contains\n"
        "subroutine alpha_keep(x)\n"
        "  integer, intent(inout) :: x\n"
        "  x = x + 1\n"
        "end subroutine alpha_keep\n"
        "subroutine alpha_change(y)\n"
        "  integer, intent(inout) :: y\n"
        "  y = y + 9\n"
        "end subroutine alpha_change\n"
        "subroutine alpha_drop(z)\n"
        "  integer, intent(inout) :: z\n"
        "  z = z + 3\n"
        "end subroutine alpha_drop\n"
        "end module alpha_mod\n"
    )
    target_mesa = tmp_path / "target_mesa"
    _write_mesa_tree(
        target_mesa,
        "r26.8.1",
        {
            "star/private/alpha.f90": same_span_alpha,
            "eos/private/beta.f90": "end subroutine orphan_unmatched\n",
            "star/defaults/controls.defaults": "brand_new_ctrl = 5\n",
            "star/defaults/controls_dev.defaults": "dev_flag = .true.\n",
        },
    )

    with pytest.raises(FileNotFoundError, match="--base-mesa-dir"):
        diff_mesa_release.compare_mesa_release(
            mesa_dir=target_mesa,
            repo_root=repo,
        )

    report = diff_mesa_release.compare_mesa_release(
        mesa_dir=target_mesa,
        repo_root=repo,
        allow_namelist_keys=True,
    )
    assert (
        report["baseline"]["defaults_baseline_mode"]
        == "namelist_keys_inventory"
    )
    assert (
        "allow-namelist-keys"
        in (report["baseline"]["defaults_baseline_source"])
    )
    md = diff_mesa_release.render_markdown_report(report)
    assert "Defaults baseline source" in md
    assert "allow-namelist-keys" in md

    def_by_file = {f["rel_file"]: f for f in report["defaults"]["files"]}
    assert def_by_file["star/defaults/controls.defaults"]["added_keys"] == [
        "brand_new_ctrl"
    ]
    assert "star/defaults/controls_dev.defaults" not in def_by_file
    assert report["summary"]["modified_files"] == 2

    ranked = report["affected_spyres_files"]
    assert ranked[0]["spyres_file"] == "crates/spyres-star/src/alpha.rs"
    assert ranked[0]["priority_rank"] == 0
    assert ranked[0]["priority"] == "P0_needs_review"
    assert ranked[0]["same_span_routine_hits"] == 1


def test_diff_mesa_release_loud_validation_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Fail cleanly on invalid --mesa-dir, missing inventory, bad base."""
    monkeypatch.setenv(
        "SPYRES_DATA_DIR", str(tmp_path / "empty_cache" / "data")
    )
    repo = tmp_path / "repo"
    base_alpha, base_beta, base_gamma = _write_synthetic_repo(repo)
    valid_target = tmp_path / "valid_target"
    _write_mesa_tree(
        valid_target,
        "r26.4.1",
        {
            "star/private/alpha.f90": base_alpha,
            "eos/private/beta.f90": base_beta,
            "kap/private/gamma.f90": base_gamma,
        },
    )

    # 1. Missing or non-MESA --mesa-dir
    assert (
        diff_mesa_release.main(
            [
                "--mesa-dir",
                str(tmp_path / "does_not_exist"),
                "--repo-root",
                str(repo),
            ]
        )
        == 2
    )
    empty_dir = tmp_path / "not_a_mesa_dir"
    empty_dir.mkdir()
    assert (
        diff_mesa_release.main(
            ["--mesa-dir", str(empty_dir), "--repo-root", str(repo)]
        )
        == 2
    )

    # 2. Missing routine_inventory.json
    assert (
        diff_mesa_release.main(
            [
                "--mesa-dir",
                str(valid_target),
                "--repo-root",
                str(repo),
                "--routine-inventory",
                str(tmp_path / "missing_inv.json"),
                "--allow-namelist-keys",
            ]
        )
        == 2
    )

    # 3. Non-directory --base-mesa-dir
    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_text("hi\n", encoding="utf-8")
    assert (
        diff_mesa_release.main(
            [
                "--mesa-dir",
                str(valid_target),
                "--base-mesa-dir",
                str(regular_file),
                "--repo-root",
                str(repo),
            ]
        )
        == 2
    )
    assert (
        diff_mesa_release.main(
            [
                "--mesa-dir",
                str(valid_target),
                "--base-mesa-dir",
                str(tmp_path / "missing_base"),
                "--repo-root",
                str(repo),
            ]
        )
        == 2
    )


def test_diff_mesa_release_built_tree_exclusion_and_pinned_test_inputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Exclude build products and diff defaults via pinned test inputs."""
    repo = tmp_path / "repo"
    base_alpha, base_beta, base_gamma = _write_synthetic_repo(repo)
    pinned_inputs = tmp_path / "cache" / "mesa_test_inputs"
    _write_mesa_tree(
        pinned_inputs,
        "r26.4.1",
        {
            "star/defaults/controls.defaults": (
                "initial_mass = 1.0d0\nold_key = 1\n"
            ),
        },
    )
    monkeypatch.setenv("SPYRES_DATA_DIR", str(tmp_path / "cache" / "data"))

    # Even when $MESA_DIR points to target_mesa, pinned test_inputs is used.
    target_mesa = tmp_path / "built_target"
    _write_mesa_tree(
        target_mesa,
        "r26.4.1",
        {
            "star/private/alpha.f90": base_alpha,
            "eos/private/beta.f90": base_beta,
            "kap/private/gamma.f90": base_gamma,
            "adipls/make/ofiles_blstio.f": "subroutine b()\nend\n",
            "binary/make/pgbinary.f90": "module pgbinary\nend module\n",
            "star/make/pgstar.f90": "module pgstar\nend module\n",
            "gyre/public/gyre_mesa_m.f90": "module gyre_mesa_m\nend module\n",
            "star/defaults/controls.defaults": (
                "initial_mass = 1.5d0\nold_key = 1\n"
            ),
        },
    )
    monkeypatch.setenv("MESA_DIR", str(target_mesa))

    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"
    rc = diff_mesa_release.main(
        [
            "--mesa-dir",
            str(target_mesa),
            "--repo-root",
            str(repo),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
            "--fail-on-diff",
        ]
    )
    assert rc == 1
    rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert rep["summary"]["unchanged_files"] == 3
    assert rep["summary"]["added_files"] == 0
    assert rep["target"]["excluded_build_artifacts"] == [
        "adipls/make/ofiles_blstio.f",
        "binary/make/pgbinary.f90",
        "gyre/public/gyre_mesa_m.f90",
        "star/make/pgstar.f90",
    ]
    assert rep["baseline"]["defaults_baseline_mode"] == (
        "pinned_mesa_test_inputs"
    )
    assert rep["defaults"]["files"][0]["changed_values"] == [
        {"key": "initial_mass", "old_value": "1.0d0", "new_value": "1.5d0"}
    ]
    assert str(tmp_path) not in json_out.read_text(encoding="utf-8")
    assert "Defaults baseline source" in md_out.read_text(encoding="utf-8")
    assert "pristine" in (diff_mesa_release.__doc__ or "").lower()
