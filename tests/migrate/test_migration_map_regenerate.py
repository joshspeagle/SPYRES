# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``spyres map regenerate [--check]`` and symbol relocation."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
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


def _seed_internal_writes_prereqs(
    repo_root: pathlib.Path,
    map_dir: pathlib.Path,
    mesa_dir: pathlib.Path,
) -> None:
    """Create minimal valid ``internal_writes`` prerequisites for mock tests."""
    (map_dir / "internal_writes.toml").write_text(
        "schema_version = 1\ninternal_writes = []\n",
        encoding="utf-8",
    )
    keys_path = repo_root / regenerate.DEFAULT_NAMELIST_KEYS_REL
    keys_path.parent.mkdir(parents=True, exist_ok=True)
    keys_path.write_text("", encoding="utf-8")
    for sub in ("star", "binary", "astero"):
        (mesa_dir / sub / "private").mkdir(parents=True, exist_ok=True)
    dst_script = repo_root / regenerate.DEFAULT_INTERNAL_WRITES_SCRIPT_REL
    dst_script.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        REPO_ROOT / regenerate.DEFAULT_INTERNAL_WRITES_SCRIPT_REL,
        dst_script,
    )


def _seed_control_type_prereqs(
    mesa_dir: pathlib.Path,
    *,
    controls_inc_text: str = "real(dp) :: initial_mass\n",
) -> None:
    """Create minimal declaring files for ``namelist /controls/`` tests."""
    star_priv = mesa_dir / "star_data" / "private"
    star_priv.mkdir(parents=True, exist_ok=True)
    (star_priv / "star_controls.inc").write_text(
        controls_inc_text,
        encoding="utf-8",
    )
    (star_priv / "star_controls_dev.inc").write_text("", encoding="utf-8")
    io_dir = mesa_dir / "star" / "private"
    io_dir.mkdir(parents=True, exist_ok=True)
    (io_dir / "ctrls_io.f90").write_text("", encoding="utf-8")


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
        "! header 1\n! do_evolve_step_part1\n! header 3\n! header 4\n"
        "initial_mass = 1.0\n",
        encoding="utf-8",
    )
    _seed_control_type_prereqs(mesa_dir)
    _seed_internal_writes_prereqs(tmp_path, map_dir, mesa_dir)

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
    assert regen_rep.ok, regen_rep.errors
    ctrl = tomllib.loads(
        (map_dir / "controls.toml").read_text(encoding="utf-8")
    )["rows"][0]
    assert ctrl["mesa_source"] == "star/defaults/controls.defaults:5"
    assert ctrl["fortran_type"] == "real(dp)"
    assert ctrl["notes"] == "Keep hand-edited note verbatim."


def test_regenerate_populates_and_checks_fortran_type_from_declaration(
    tmp_path: pathlib.Path,
) -> None:
    """``fortran_type`` comes from declaring Fortran source, not defaults."""
    map_dir, _src_dir = _seed_temp_repo(tmp_path)
    mesa_dir = tmp_path / "mesa_mock"
    defaults = mesa_dir / "star" / "defaults" / "controls.defaults"
    defaults.parent.mkdir(parents=True, exist_ok=True)
    # Assign an integer literal in .defaults while declaring real(dp) in .inc.
    defaults.write_text(
        "! hdr\n! do_evolve_step_part1\ninitial_mass = 1\n",
        encoding="utf-8",
    )
    _seed_control_type_prereqs(mesa_dir)
    _seed_internal_writes_prereqs(tmp_path, map_dir, mesa_dir)

    controls_path = map_dir / "controls.toml"
    stale = controls_path.read_text(encoding="utf-8").replace(
        'mesa_source = "star/defaults/controls.defaults:2"',
        'mesa_source = "star/defaults/controls.defaults:3"\n'
        'fortran_type = "integer"',
        1,
    )
    controls_path.write_text(stale, encoding="utf-8")

    check_rep = regenerate.regenerate_migration_map(
        map_dir,
        tmp_path,
        mesa_dir=mesa_dir,
        check_only=True,
        include_routines=False,
    )
    assert not check_rep.ok
    assert "controls.toml" in check_rep.fragments_changed
    assert any(
        c.field == "fortran_type"
        and c.old_value == "integer"
        and c.new_value == "real(dp)"
        for c in check_rep.changes
    )

    regen_rep = regenerate.regenerate_migration_map(
        map_dir,
        tmp_path,
        mesa_dir=mesa_dir,
        check_only=False,
        include_routines=False,
    )
    assert regen_rep.ok, regen_rep.errors
    ctrl = tomllib.loads(controls_path.read_text(encoding="utf-8"))["rows"][0]
    assert ctrl["fortran_type"] == "real(dp)"

    after_rep = regenerate.regenerate_migration_map(
        map_dir,
        tmp_path,
        mesa_dir=mesa_dir,
        check_only=True,
        include_routines=False,
    )
    assert after_rep.ok, after_rep.errors


def test_regenerate_fortran_type_fails_closed_on_missing_or_ambiguous_decl(
    tmp_path: pathlib.Path,
) -> None:
    """Missing or conflicting Fortran declarations fail closed."""
    for label, inc_text, expected in (
        ("missing", "", "missing Fortran declaration"),
        (
            "ambiguous",
            "real(dp) :: initial_mass\ninteger :: initial_mass\n",
            "ambiguous Fortran types",
        ),
    ):
        case_dir = tmp_path / label
        map_dir, _src_dir = _seed_temp_repo(case_dir)
        mesa_dir = case_dir / "mesa_mock"
        defaults = mesa_dir / "star" / "defaults" / "controls.defaults"
        defaults.parent.mkdir(parents=True, exist_ok=True)
        defaults.write_text(
            "! hdr\n! do_evolve_step_part1\ninitial_mass = 1\n",
            encoding="utf-8",
        )
        _seed_control_type_prereqs(mesa_dir, controls_inc_text=inc_text)
        _seed_internal_writes_prereqs(case_dir, map_dir, mesa_dir)

        rep = regenerate.regenerate_migration_map(
            map_dir,
            case_dir,
            mesa_dir=mesa_dir,
            check_only=True,
            include_routines=False,
        )
        assert not rep.ok
        assert any(expected in err for err in rep.errors), rep.errors


def test_regenerate_rejects_wrong_identity_symbol_for_control(
    tmp_path: pathlib.Path,
) -> None:
    """Replacing ``controls.toml`` row 0 with a bare struct fails check."""
    map_dir = tmp_path / "migration_map"
    map_dir.mkdir()
    src_controls = (REAL_MAP_DIR / "controls.toml").read_text(encoding="utf-8")
    bad_controls = src_controls.replace(
        "crates/spyres-star/src/controls/timestep_stop.rs::"
        "TimestepStopControls::abs_diff_lg_lh_lg_ls_limit",
        "crates/spyres-star/src/controls/timestep_stop.rs::TimestepStopControls",
        1,
    )
    assert bad_controls != src_controls
    (map_dir / "controls.toml").write_text(bad_controls, encoding="utf-8")

    rep = regenerate.regenerate_migration_map(
        map_dir,
        REPO_ROOT,
        check_only=True,
        include_routines=False,
    )
    assert not rep.ok
    assert any(
        "abs_diff_lg_LH_lg_Ls_limit" in err and "does not match" in err
        for err in rep.errors
    )


def test_regenerate_relocates_moved_column_list_line(
    tmp_path: pathlib.Path,
) -> None:
    """Shifting ``model_number`` from ``:41`` to ``:500`` fails and restores."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return
    map_dir = tmp_path / "migration_map"
    map_dir.mkdir()
    cols_text = (REAL_MAP_DIR / "columns.toml").read_text(encoding="utf-8")
    shifted = cols_text.replace(
        'mesa_source = "star/defaults/history_columns.list:41"',
        'mesa_source = "star/defaults/history_columns.list:500"',
        1,
    )
    assert shifted != cols_text
    (map_dir / "columns.toml").write_text(shifted, encoding="utf-8")
    _seed_internal_writes_prereqs(tmp_path, map_dir, tmp_path / "unused_mesa")

    # Check mode against the real MESA test-inputs tree fails and leaves :500.
    stale_rep = regenerate.regenerate_migration_map(
        map_dir,
        REPO_ROOT,
        mesa_dir=mesa_dir,
        check_only=True,
        include_routines=False,
    )
    assert not stale_rep.ok
    assert "columns.toml" in stale_rep.fragments_changed
    assert 'mesa_source = "star/defaults/history_columns.list:500"' in (
        map_dir / "columns.toml"
    ).read_text(encoding="utf-8")

    # Write mode restores :41 for history:model_number.
    regenerate.regenerate_migration_map(
        map_dir,
        REPO_ROOT,
        mesa_dir=mesa_dir,
        check_only=False,
        include_routines=False,
    )
    rows = tomllib.loads(
        (map_dir / "columns.toml").read_text(encoding="utf-8")
    )["rows"]
    restored = next(r for r in rows if r["mesa_name"] == "history:model_number")
    assert restored["mesa_source"] == "star/defaults/history_columns.list:41"


def test_regenerate_internal_writes_fails_closed_on_missing_prereqs(
    tmp_path: pathlib.Path,
) -> None:
    """Missing ``internal_writes`` prerequisites produce explicit errors."""
    map_dir, _src_dir = _seed_temp_repo(tmp_path)
    mesa_dir = tmp_path / "mesa_empty"
    defaults = mesa_dir / "star" / "defaults" / "controls.defaults"
    defaults.parent.mkdir(parents=True, exist_ok=True)
    defaults.write_text("! hdr\ninitial_mass = 1.0\n", encoding="utf-8")

    rep = regenerate.regenerate_migration_map(
        map_dir,
        tmp_path,
        mesa_dir=mesa_dir,
        check_only=True,
        include_routines=False,
    )
    assert not rep.ok
    joined = "\n".join(rep.errors)
    assert "missing catalogue file" in joined
    assert "missing namelist keys file" in joined
    assert "missing MESA directory" in joined
    assert "missing or unloadable extractor" in joined


def test_regenerate_row_set_checks_detect_missing_column_and_field(
    tmp_path: pathlib.Path,
) -> None:
    """Column and field row-set checks fail on missing or spurious rows."""
    map_dir, _src_dir = _seed_temp_repo(tmp_path)
    mesa_dir = tmp_path / "mesa_mock"
    defaults = mesa_dir / "star" / "defaults" / "controls.defaults"
    defaults.parent.mkdir(parents=True, exist_ok=True)
    defaults.write_text("! hdr\ninitial_mass = 1.0\n", encoding="utf-8")
    _seed_control_type_prereqs(mesa_dir)
    _seed_internal_writes_prereqs(tmp_path, map_dir, mesa_dir)

    (mesa_dir / "star" / "defaults" / "history_columns.list").write_text(
        "model_number\nmissing_hist_col\n",
        encoding="utf-8",
    )
    (mesa_dir / "star" / "defaults" / "profile_columns.list").write_text(
        "!zone\n",
        encoding="utf-8",
    )
    bin_defaults = mesa_dir / "binary" / "defaults"
    bin_defaults.mkdir(parents=True, exist_ok=True)
    (bin_defaults / "binary_history_columns.list").write_text(
        "age\n",
        encoding="utf-8",
    )
    star_pub = mesa_dir / "star_data" / "public"
    star_pub.mkdir(parents=True, exist_ok=True)
    (star_pub / "star_data_step_input.inc").write_text(
        "real(dp) :: expected_star_field\n",
        encoding="utf-8",
    )
    (star_pub / "star_data_step_work.inc").write_text("", encoding="utf-8")
    (star_pub / "star_data_def.f90").write_text(
        "type star_info\nend type star_info\n",
        encoding="utf-8",
    )
    bin_pub = mesa_dir / "binary" / "public"
    bin_pub.mkdir(parents=True, exist_ok=True)
    (bin_pub / "binary_data.inc").write_text(
        "integer :: expected_bin_field\n",
        encoding="utf-8",
    )
    (bin_pub / "binary_def.f90").write_text(
        "type binary_info\nend type binary_info\n",
        encoding="utf-8",
    )

    (map_dir / "columns.toml").write_text(
        "schema_version = 1\n"
        "[[rows]]\n"
        'kind = "column"\n'
        'mesa_name = "history:model_number"\n'
        'mesa_source = "star/defaults/history_columns.list:1"\n'
        'rust_target = ""\n'
        'python_name = ""\n'
        'status = "unused"\n'
        'transform = "none"\n'
        'evidence = "case:star/1M_pre_ms_to_wd"\n'
        "issues = []\n",
        encoding="utf-8",
    )
    (map_dir / "fields.toml").write_text(
        "schema_version = 1\n"
        "[[rows]]\n"
        'kind = "field"\n'
        'mesa_name = "star:spurious_star_field"\n'
        'mesa_source = "star_data/public/star_data_step_input.inc:1"\n'
        'rust_target = ""\n'
        'python_name = ""\n'
        'status = "unused"\n'
        'transform = "none"\n'
        'evidence = "case:star/1M_pre_ms_to_wd"\n'
        "issues = []\n",
        encoding="utf-8",
    )

    rep = regenerate.regenerate_migration_map(
        map_dir,
        tmp_path,
        mesa_dir=mesa_dir,
        check_only=True,
        include_routines=False,
    )
    assert not rep.ok
    joined = "\n".join(rep.errors)
    assert "missing MESA column history:missing_hist_col" in joined
    assert "missing MESA column profile:zone" in joined
    assert "missing MESA column binary_history:age" in joined
    assert "missing upstream star field star:expected_star_field" in joined
    assert "spurious star field star:spurious_star_field" in joined
    assert "missing upstream binary field binary:expected_bin_field" in joined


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


def test_load_k2_control_cases_walks_stages_list_and_ignores_metadata(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_load_k2_control_cases`` reads controls inside ``[[stages]]``."""
    from types import SimpleNamespace

    from spyres.migrate import convert, store

    manifest_path = tmp_path / regenerate.CASE_MANIFEST_REL
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        "[[cases]]\n"
        'suite = "star"\n'
        'case = "single_pre_copy"\n\n'
        "[[cases]]\n"
        'suite = "star"\n'
        'case = "multi_stage"\n',
        encoding="utf-8",
    )
    map_dir = tmp_path / "benchmarks" / "migration_map"
    map_dir.mkdir(parents=True, exist_ok=True)
    mesa_dir = tmp_path / "mesa"
    for cname in ("single_pre_copy", "multi_stage"):
        (mesa_dir / "star" / "test_suite" / cname).mkdir(
            parents=True, exist_ok=True
        )

    configs: dict[str, dict[str, object]] = {
        "single_pre_copy": {
            "run": {"suite": "star"},
            "stages": [
                {
                    "name": "stage_1",
                    "handoff": "fresh",
                    "pre_copy": [{"src": "std.mod", "dst": "start.mod"}],
                    "inputs": {"load_model": "start.mod"},
                    "extras": {"language": "none"},
                    "controls": {"max_model_number": 5},
                    "star_job": {"save_model_when_terminate": True},
                }
            ],
        },
        "multi_stage": {
            "run": {"suite": "star"},
            "stages": [
                {
                    "name": "stage_1",
                    "handoff": "fresh",
                    "controls": {"initial_mass": 2.0},
                },
                {
                    "name": "stage_2",
                    "handoff": "saved_model",
                    "controls": {"max_model_number": 10},
                },
            ],
        },
    }

    def fake_convert(
        case_dir: pathlib.Path, **_kwargs: object
    ) -> SimpleNamespace:
        return SimpleNamespace(parsed_config=configs[case_dir.name])

    monkeypatch.setattr(
        store, "load_migration_map", lambda *_a, **_kw: object()
    )
    monkeypatch.setattr(convert, "convert_case", fake_convert)

    got = regenerate._load_k2_control_cases(tmp_path, mesa_dir)
    assert got[("controls", "max_model_number")] == (
        "case:star/multi_stage",
        "case:star/single_pre_copy",
    )
    assert got[("controls", "initial_mass")] == ("case:star/multi_stage",)
    assert got[("star_job", "save_model_when_terminate")] == (
        "case:star/single_pre_copy",
    )
    assert not any(nl in {"pre_copy", "inputs", "extras"} for nl, _ in got)
