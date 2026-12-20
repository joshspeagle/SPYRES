# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``spyres map regenerate [--check]`` and symbol relocation."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tomllib

import pytest

from spyres import cli
from spyres.migrate import regenerate
from spyres.testing.harness import gap_markers

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
REAL_MAP_DIR: pathlib.Path = REPO_ROOT / "benchmarks" / "migration_map"


def _seed_temp_repo(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    src_dir = root / "crates" / "spyres-star" / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    old_rs = src_dir / "old_mod.rs"
    old_rs.write_text(
        "pub struct StarControls {\n"
        "    pub initial_mass: f64,\n"
        "}\n\n"
        "pub fn star_evolve_step_part1() {}\n",
        encoding="utf-8",
    )
    map_dir = root / "benchmarks" / "migration_map"
    map_dir.mkdir(parents=True, exist_ok=True)
    controls = map_dir / "controls.toml"
    controls.write_text(
        "# Header comment preserved byte-for-byte.\n\n"
        "schema_version = 1\n\n"
        "[[rows]]\n"
        'kind = "control"\n'
        'namelist = "controls"\n'
        'mesa_name = "initial_mass"\n'
        'mesa_source = "star/defaults/controls.defaults:2"\n'
        'rust_target = "crates/spyres-star/src/old_mod.rs::'
        'StarControls::initial_mass"\n'
        'python_name = "controls.initial_mass"\n'
        'status = "ported"\n'
        'transform = "custom_hand_edited"\n'
        'read_when = "always"\n'
        'evidence = "case:star/1.3M_ms_high_Z"\n'
        'issues = ["#2004"]\n'
        'notes = "Keep hand-edited note verbatim."\n',
        encoding="utf-8",
    )
    routines = map_dir / "routines.toml"
    routines.write_text(
        "schema_version = 1\n\n"
        "[[rows]]\n"
        'kind = "routine"\n'
        'mesa_name = "do_evolve_step_part1"\n'
        'mesa_source = "star/defaults/controls.defaults:2"\n'
        'rust_target = "crates/spyres-star/src/old_mod.rs::'
        'star_evolve_step_part1"\n'
        'python_name = ""\n'
        'status = "ported"\n'
        'transform = "rename:star_evolve_step_part1"\n'
        'evidence = "case:star/1M_pre_ms_to_wd"\n'
        "issues = []\n",
        encoding="utf-8",
    )
    return (map_dir, src_dir)


def test_regenerate_relocates_moved_rust_symbol_and_preserves_hand_edits(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Moving a Rust struct/fn fails ``--check``, updates on run, passes."""
    map_dir, src_dir = _seed_temp_repo(tmp_path)
    controls_path = map_dir / "controls.toml"
    routines_path = map_dir / "routines.toml"

    # Before move: --check passes with zero changes.
    rc_before = cli.main(
        [
            "map",
            "regenerate",
            "--check",
            "--no-routines",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--json",
        ]
    )
    assert rc_before == 0
    payload_before = json.loads(capsys.readouterr().out)
    assert payload_before["ok"] is True
    assert payload_before["change_count"] == 0

    # Move both StarControls and star_evolve_step_part1 to new_mod.rs.
    (src_dir / "old_mod.rs").write_text("// moved\n", encoding="utf-8")
    (src_dir / "new_mod.rs").write_text(
        "pub struct StarControls {\n"
        "    pub initial_mass: f64,\n"
        "}\n\n"
        "pub fn star_evolve_step_part1() {}\n",
        encoding="utf-8",
    )
    stale_controls = controls_path.read_text(encoding="utf-8")

    # --check must fail and leave files untouched.
    rc_stale = cli.main(
        [
            "map",
            "regenerate",
            "--check",
            "--no-routines",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--json",
        ]
    )
    assert rc_stale == 1
    payload_stale = json.loads(capsys.readouterr().out)
    assert payload_stale["ok"] is False
    assert payload_stale["fragments_changed"] == [
        "controls.toml",
        "routines.toml",
    ]
    assert controls_path.read_text(encoding="utf-8") == stale_controls

    # Regenerate updates rust_target only and preserves all hand-edited fields.
    rc_regen = cli.main(
        [
            "map",
            "regenerate",
            "--no-routines",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert rc_regen == 0
    regen_out = capsys.readouterr().out
    assert "UPDATED controls.toml" in regen_out
    assert "UPDATED routines.toml" in regen_out

    updated_controls = controls_path.read_text(encoding="utf-8")
    assert updated_controls == stale_controls.replace(
        "old_mod.rs::StarControls::initial_mass",
        "new_mod.rs::StarControls::initial_mass",
    )
    parsed_ctrl = tomllib.loads(updated_controls)["rows"][0]
    assert parsed_ctrl["transform"] == "custom_hand_edited"
    assert parsed_ctrl["notes"] == "Keep hand-edited note verbatim."
    assert parsed_ctrl["issues"] == ["#2004"]
    assert parsed_ctrl["evidence"] == "case:star/1.3M_ms_high_Z"
    assert parsed_ctrl["python_name"] == "controls.initial_mass"
    assert parsed_ctrl["read_when"] == "always"

    parsed_rt = tomllib.loads(routines_path.read_text(encoding="utf-8"))[
        "rows"
    ][0]
    assert (
        parsed_rt["rust_target"]
        == "crates/spyres-star/src/new_mod.rs::star_evolve_step_part1"
    )

    # After regenerate: --check passes cleanly.
    rc_after = cli.main(
        [
            "map",
            "regenerate",
            "--check",
            "--no-routines",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert rc_after == 0
    assert "up to date" in capsys.readouterr().out


def test_regenerate_fails_loudly_on_ambiguous_symbol_relocation(
    tmp_path: pathlib.Path,
) -> None:
    """Two candidate files in the same crate fail relocation loudly."""
    map_dir, src_dir = _seed_temp_repo(tmp_path)
    (src_dir / "old_mod.rs").write_text("// removed\n", encoding="utf-8")
    dup_body = (
        "pub struct StarControls { pub initial_mass: f64 }\n"
        "pub fn star_evolve_step_part1() {}\n"
    )
    (src_dir / "cand_a.rs").write_text(dup_body, encoding="utf-8")
    (src_dir / "cand_b.rs").write_text(dup_body, encoding="utf-8")

    before = (map_dir / "controls.toml").read_text(encoding="utf-8")
    report = regenerate.regenerate_migration_map(
        map_dir,
        tmp_path,
        include_routines=False,
    )
    assert not report.ok
    assert any("ambiguous relocation" in err for err in report.errors)
    assert (map_dir / "controls.toml").read_text(encoding="utf-8") == before


def test_regenerate_mesa_dir_relocates_shifted_defaults_line(
    tmp_path: pathlib.Path,
) -> None:
    """``--mesa-dir`` updates shifted ``.defaults`` control line numbers."""
    map_dir, _src_dir = _seed_temp_repo(tmp_path)
    mesa_dir = tmp_path / "mesa_mock"
    defaults = mesa_dir / "star" / "defaults" / "controls.defaults"
    defaults.parent.mkdir(parents=True, exist_ok=True)
    defaults.write_text(
        "! header 1\n! header 2\n! header 3\n! header 4\ninitial_mass = 1.0\n",
        encoding="utf-8",
    )

    check_rep = regenerate.regenerate_migration_map(
        map_dir,
        tmp_path,
        mesa_dir=mesa_dir,
        check_only=True,
        include_routines=False,
    )
    assert not check_rep.ok
    assert "controls.toml" in check_rep.fragments_changed

    regen_rep = regenerate.regenerate_migration_map(
        map_dir,
        tmp_path,
        mesa_dir=mesa_dir,
        check_only=False,
        include_routines=False,
    )
    assert regen_rep.ok
    ctrl = tomllib.loads(
        (map_dir / "controls.toml").read_text(encoding="utf-8")
    )["rows"][0]
    assert ctrl["mesa_source"] == "star/defaults/controls.defaults:5"
    assert ctrl["notes"] == "Keep hand-edited note verbatim."


def test_regenerate_real_repo_is_clean_repo_only_and_with_mesa_dir() -> None:
    """Real repo fragments pass ``regenerate --check`` in both modes."""
    repo_report = regenerate.regenerate_migration_map(
        REAL_MAP_DIR,
        REPO_ROOT,
        check_only=True,
    )
    assert repo_report.ok, repo_report.errors
    assert len(repo_report.fragments_checked) == 13
    assert repo_report.fragments_changed == ()
    assert repo_report.changes == ()
    assert repo_report.routine_table_checked >= 7997

    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return
    full_report = regenerate.regenerate_migration_map(
        REAL_MAP_DIR,
        REPO_ROOT,
        mesa_dir=mesa_dir,
        check_only=True,
    )
    assert full_report.ok, full_report.errors
    assert full_report.fragments_changed == ()
    assert full_report.internal_writes_checked == 444


def test_cli_map_regenerate_runs_without_rust_extension(
    tmp_path: pathlib.Path,
) -> None:
    """``spyres map regenerate --check`` stays pure Python without ``_rust``."""
    map_dir, _src_dir = _seed_temp_repo(tmp_path)
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    script = (
        "import sys\n"
        "sys.modules['spyres._rust'] = None\n"
        "from spyres import cli\n"
        "rc = cli.main(['map', 'regenerate', '--check', '--no-routines', "
        f"'--map-dir', {map_dir.as_posix()!r}, "
        f"'--repo-root', {tmp_path.as_posix()!r}])\n"
        "raise SystemExit(rc)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stderr}\n{proc.stdout}"
