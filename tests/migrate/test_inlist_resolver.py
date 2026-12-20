# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``spyres.migrate.resolver`` and ``spyres map resolve``."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from spyres import cli
from spyres.migrate import resolver
from spyres.migrate.resolver import (
    CyclicIncludeError,
    IncludeDepthError,
    NamelistParseError,
    UnknownControlError,
    WriteKind,
    load_mesa_defaults_bundle,
    parse_fortran_namelist,
    parse_rn_stages,
    resolve_case,
    resolve_inlist,
)
from spyres.testing.harness import gap_markers

pytestmark = pytest.mark.invariant

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip("\n"), encoding="utf-8")
    return path


def test_parse_fortran_namelist_quirks_zero_mesa_dir() -> None:
    """Exercise Fortran -std=f2008 namelist syntax, repeats, and slices."""
    text = """
    ! Leading comment outside blocks
    &STAR_JOB
       CREATE_PRE_MAIN_SEQUENCE_MODEL = .True
       pgstar_flag = T
       save_model_filename = 'it''s ! kept'
       alt_msg = "quote ""inside"" ! ok"
       load_saved_model = f
    /
    &controls
       ! Fortran exponent d/D, kind suffix, booleans
       mesh_delta_coeff = 1.5D-1
       varcontrol_target = .5d-4
       initial_y = 2.8d-1_dp
       use_gold_tolerances = .true.
       x_logical_ctrl = .f., .TRUE, F, t
       ! Repeat counts and null slots
       x_ctrl = 3*0.0d0
       xa_central_lower_limit_species = 2*'h1'
       history_interval = 10 ! trailing inline comment
       nl_test = 1, , 3,
       ! Leading-element (#562) and slice assignments
       a(:) = 1.25d0
       b(1:3) = 9.0d0
       c(1:3) = 1.0, 2.0, 3.0
       d(2) = 10, 20, 30
       e(1:2,1:2) = 1, 2, 3, 4
    &end
    &astero_search_controls
       nl(:) = 0, 1, 2, 3
       freq_target(0:1,1:2) = 100.0, 200.0, 300.0, 400.0
    /
    """
    blocks = parse_fortran_namelist(text, file_label="synthetic")
    assert [b.namelist for b in blocks] == [
        "star_job",
        "controls",
        "astero_search_controls",
    ]

    sj = {
        (a.key, a.subscript): a.value
        for a in blocks[0].assignments
        if not a.is_null
    }
    assert sj[("create_pre_main_sequence_model", None)] is True
    assert sj[("pgstar_flag", None)] is True
    assert sj[("save_model_filename", None)] == "it's ! kept"
    assert sj[("alt_msg", None)] == 'quote "inside" ! ok'
    assert sj[("load_saved_model", None)] is False

    ctrl = {
        (a.key, a.subscript): a.value
        for a in blocks[1].assignments
        if not a.is_null
    }
    assert ctrl[("mesh_delta_coeff", None)] == pytest.approx(0.15)
    assert ctrl[("varcontrol_target", None)] == pytest.approx(5e-5)
    assert ctrl[("initial_y", None)] == pytest.approx(0.28)
    assert ctrl[("x_logical_ctrl", "1")] is False
    assert ctrl[("x_logical_ctrl", "2")] is True
    assert ctrl[("x_logical_ctrl", "3")] is False
    assert ctrl[("x_logical_ctrl", "4")] is True
    assert ctrl[("x_ctrl", "1")] == 0.0
    assert ctrl[("x_ctrl", "2")] == 0.0
    assert ctrl[("x_ctrl", "3")] == 0.0
    assert ctrl[("xa_central_lower_limit_species", "1")] == "h1"
    assert ctrl[("xa_central_lower_limit_species", "2")] == "h1"
    assert ctrl[("nl_test", "1")] == 1
    assert ("nl_test", "2") not in ctrl
    assert ctrl[("nl_test", "3")] == 3
    # Leading-element (#562) writes only slot "1" for a(:) = x and b(1:3) = x.
    assert ctrl[("a", "1")] == pytest.approx(1.25)
    assert ("a", "2") not in ctrl
    assert ctrl[("b", "1")] == pytest.approx(9.0)
    assert ("b", "2") not in ctrl
    assert ctrl[("c", "1")] == pytest.approx(1.0)
    assert ctrl[("c", "2")] == pytest.approx(2.0)
    assert ctrl[("c", "3")] == pytest.approx(3.0)
    # Leading element d(2) = 10, 20, 30 fills slots 2, 3, 4.
    assert ctrl[("d", "2")] == 10
    assert ctrl[("d", "3")] == 20
    assert ctrl[("d", "4")] == 30
    # 2D column-major ordering.
    assert ctrl[("e", "1,1")] == 1
    assert ctrl[("e", "2,1")] == 2
    assert ctrl[("e", "1,2")] == 3
    assert ctrl[("e", "2,2")] == 4

    ast = {
        (a.key, a.subscript): a.value
        for a in blocks[2].assignments
        if not a.is_null
    }
    assert ast[("nl", "0")] == 0
    assert ast[("nl", "3")] == 3
    assert ast[("freq_target", "0,1")] == 100.0
    assert ast[("freq_target", "1,1")] == 200.0
    assert ast[("freq_target", "0,2")] == 300.0
    assert ast[("freq_target", "1,2")] == 400.0


def test_parse_fortran_namelist_errors() -> None:
    """Reject explicit slice overflow, unclosed string, and unclosed block."""
    with pytest.raises(NamelistParseError, match="capacity 1"):
        parse_fortran_namelist("&controls\n  a(2:2) = 1, 2\n/\n")
    with pytest.raises(NamelistParseError, match="unterminated string"):
        parse_fortran_namelist("&controls\n  msg = 'unclosed\n/\n")
    with pytest.raises(NamelistParseError, match="unclosed namelist"):
        parse_fortran_namelist("&controls\n  mesh_delta_coeff = 1.0\n")


def test_recursive_dfs_cleared_flags_shared_and_cycle_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MESA 5-slot DFS, flag clearing, shared lookup, and cycles."""
    monkeypatch.delenv("MESA_DIR", raising=False)
    case_dir = tmp_path / "star" / "test_suite" / "my_case"
    shared_dir = tmp_path / "star" / "test_suite" / "shared"

    _write(
        shared_dir / "inlist_shared_sib",
        """
        &controls
           mesh_delta_coeff = 0.25d0
           max_age = 1.0d9
        /
        """,
    )
    _write(
        case_dir / "inlist_leaf",
        """
        &controls
           mesh_delta_coeff = 0.75d0
        /
        """,
    )
    # inlist_mid sets ONLY slot 2; slot 1 MUST be cleared before entering it,
    # otherwise it would infinitely re-include itself.
    _write(
        case_dir / "inlist_mid",
        """
        &controls
           mesh_delta_coeff = 1.5d0
           read_extra_controls_inlist(2) = .true.
           extra_controls_inlist_name(2) = 'inlist_leaf'
           ! Slot 3 is set then explicitly cleared in the same block.
           read_extra_controls_inlist(3) = .true.
           extra_controls_inlist_name(3) = 'does_not_exist'
           read_extra_controls_inlist(3) = .false.
        /
        """,
    )
    _write(
        case_dir / "inlist_parent",
        """
        &controls
           mesh_delta_coeff = 2.0d0
           read_extra_controls_inlist(1) = .true.
           extra_controls_inlist_name(1) = 'inlist_mid'
           read_extra_controls_inlist(2) = .true.
           extra_controls_inlist_name(2) = 'inlist_shared_sib'
        /
        &simplex_search_controls
           read_extra_simplex_search_inlist1 = .true.
           extra_simplex_search_inlist1_name = 'inlist_simplex_extra'
        /
        """,
    )
    _write(
        case_dir / "inlist_simplex_extra",
        """
        &simplex_search_controls
           max_iter_for_enforce_cycle = 42
        /
        """,
    )

    res = resolve_inlist(
        case_dir / "inlist_parent",
        defaults_overrides={
            "controls": "mesh_delta_coeff = 1.0d0\nmax_age = -1\n"
        },
    )
    # DFS order: parent(2.0) -> mid(1.5) -> leaf(0.75) -> shared_sib(0.25)
    assert res.get("controls", "mesh_delta_coeff") == pytest.approx(0.25)
    assert res.get("controls", "max_age") == pytest.approx(1e9)
    assert (
        res.get("simplex_search_controls", "max_iter_for_enforce_cycle") == 42
    )

    prov = res.resolved[("controls", "mesh_delta_coeff")]
    seq_vals = [
        (ev.kind, ev.value, ev.source.include_chain) for ev in prov.history
    ]
    assert [v for _k, v, _c in seq_vals] == [1.0, 2.0, 1.5, 0.75, 0.25]
    assert seq_vals[0][0] == WriteKind.MESA_DEFAULT
    assert seq_vals[2][2] == (
        "inlist_parent:3 -> read_extra_controls_inlist(1)",
    )
    assert seq_vals[3][2] == (
        "inlist_parent:3 -> read_extra_controls_inlist(1)",
        "inlist_mid:3 -> read_extra_controls_inlist(2)",
    )
    assert [w.warning_id for w in res.warnings if w.rule == "CFG-OVR-002"] == [
        "CFG-OVR-002:controls.mesh_delta_coeff",
        "CFG-OVR-002:controls.mesh_delta_coeff",
        "CFG-OVR-002:controls.mesh_delta_coeff",
    ]
    # Note cleared read_extra_controls_inlist(3) produced CFG-OVR-001 on slot 3,
    # and did NOT try to open 'does_not_exist'.
    assert any(
        w.warning_id == "CFG-OVR-001:controls.read_extra_controls_inlist(3)"
        for w in res.warnings
    )
    assert not res.errors

    # Direct cycle A -> B -> A must raise deterministic CyclicIncludeError.
    _write(
        case_dir / "cyc_a",
        """
        &controls
           read_extra_controls_inlist(1) = .true.
           extra_controls_inlist_name(1) = 'cyc_b'
        /
        """,
    )
    _write(
        case_dir / "cyc_b",
        """
        &controls
           read_extra_controls_inlist(1) = .true.
           extra_controls_inlist_name(1) = 'cyc_a'
        /
        """,
    )
    with pytest.raises(CyclicIncludeError) as exc_info:
        resolve_inlist(case_dir / "cyc_a")
    assert exc_info.value.code == "CFG-ERR-003"
    assert "cyc_a" in str(exc_info.value)

    # Depth >= 10 limit raises IncludeDepthError while depth 9 succeeds.
    for d in range(11):
        if d < 10:
            _write(
                case_dir / f"chain_{d}",
                f"""
                &controls
                   read_extra_controls_inlist(1) = .true.
                   extra_controls_inlist_name(1) = 'chain_{d + 1}'
                /
                """,
            )
        else:
            _write(case_dir / "chain_10", "&controls\n  max_age = 5d0\n/\n")
    ok9 = resolve_inlist(case_dir / "chain_1")
    assert ok9.get("controls", "max_age") == pytest.approx(5.0)
    with pytest.raises(IncludeDepthError) as depth_exc:
        resolve_inlist(case_dir / "chain_0")
    assert depth_exc.value.code == "CFG-ERR-004"


def test_cfg_ovr_001_to_004_and_cross_namelists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CFG-OVR-001..004 diagnostics and all 9 namelist sections."""
    monkeypatch.delenv("MESA_DIR", raising=False)
    _write(
        tmp_path / "inlist_extra",
        """
        &controls
           varcontrol_target = 2.0d-4
        /
        """,
    )
    entry = _write(
        tmp_path / "inlist_all",
        """
        &star_job
           create_pre_main_sequence_model = .true.
           pgstar_flag = .false.
        /
        &eos
           use_FreeEOS = .true.
        /
        &kap
           Zbase = 0.02d0
        /
        &controls
           initial_z = 0.014d0
           mesh_delta_coeff = 1.0d0
           mesh_delta_coeff = 0.5d0
           varcontrol_target = 1.0d-4
           read_extra_controls_inlist(1) = .true.
           extra_controls_inlist_name(1) = 'inlist_extra'
           overshoot_f(1) = 0.01d0
           overshoot_f(2) = 0.02d0
           xa_function_species(:) = 'he4'
           xa_function_species(1) = 'c12'
           accretion_species_xa(1:3) = 0.7d0, 0.28d0, 0.02d0
           accretion_species_xa(2) = 0.25d0
        /
        &pgstar
           Grid1_win_flag = .true.
        /
        &binary_job
           evolve_both_stars = .true.
        /
        &binary_controls
           m1 = 10.0d0
           x_ctrl(1) = 42.0d0
        /
        &pgbinary
           Grid1_win_flag = .false.
        /
        &astero_search_controls
           nl(0:3) = 0
           nl(1) = 1
        /
        """,
    )
    defaults = {
        "controls": (
            "mesh_delta_coeff = 1.0d0\n"
            "x_ctrl(1:num_x_ctrls) = 0d0\n"
            "fgong_header(1) = 'FGONG file'\n"
            "fgong_header(2) = 'Created'\n"
        ),
        "astero_search_controls": "nl(0:3) = 0\n",
    }
    res = resolve_inlist(
        entry,
        defaults_overrides=defaults,
        overrides=["controls.initial_z=0.03d0"],
        override_actor="pytest:override",
    )

    # All 9 namelists resolved independently without cross-namelist clash.
    for nl in (
        "star_job",
        "eos",
        "kap",
        "controls",
        "pgstar",
        "binary_job",
        "binary_controls",
        "pgbinary",
        "astero_search_controls",
    ):
        assert res.by_namelist(nl), f"missing namelist {nl}"

    assert res.get("kap", "zbase") == pytest.approx(0.02)
    assert res.get("controls", "initial_z") == pytest.approx(0.03)
    assert res.get("binary_controls", "x_ctrl") == {"1": 42.0}
    ctrl_x = res.get("controls", "x_ctrl")
    assert isinstance(ctrl_x, dict)
    assert ctrl_x["1"] == 0.0
    assert res.get("pgstar", "grid1_win_flag") is True
    assert res.get("pgbinary", "grid1_win_flag") is False

    ids = [w.warning_id for w in res.warnings]
    assert "CFG-OVR-001:controls.mesh_delta_coeff" in ids
    assert "CFG-OVR-002:controls.varcontrol_target" in ids
    assert "CFG-OVR-003:controls.xa_function_species(1)" in ids
    # Only overridden slot (2) triggers CFG-OVR-003, never slots (1) or (3).
    assert "CFG-OVR-003:controls.accretion_species_xa(2)" in ids
    assert "CFG-OVR-003:controls.accretion_species_xa(1)" not in ids
    assert "CFG-OVR-003:controls.accretion_species_xa(3)" not in ids
    # Non-overlapping overshoot_f(1) + overshoot_f(2) triggers no CFG-OVR-*.
    ovr_ids = [
        w.warning_id for w in res.warnings if w.rule.startswith("CFG-OVR")
    ]
    assert not any("overshoot_f" in wid for wid in ovr_ids)
    # astero_search.defaults nl(0:3) slice overridden at slot (1) warns on (1).
    assert "CFG-OVR-003:astero_search_controls.nl(1)" in ids
    # Explicit override layer triggers CFG-OVR-004.
    assert "CFG-OVR-004:controls.initial_z" in ids

    # Check run_record default-omission vs full-provenance + acknowledgement.
    rec_compact = res.to_run_record_dict(
        include_defaults=False,
        acknowledged=[
            "CFG-OVR-001:controls.mesh_delta_coeff",
            "CFG-OVR-999:none",
        ],
    )
    assert rec_compact["schema"] == "spyres-run-record/1"
    assert "controls.fgong_header" not in rec_compact["provenance"]
    assert "controls.x_ctrl" not in rec_compact["provenance"]
    assert rec_compact["stale_acknowledgements"] == ["CFG-OVR-999:none"]
    assert len(rec_compact["warnings_acknowledged"]) == 1

    rec_full = res.to_run_record_dict(include_defaults=True)
    assert "controls.fgong_header" in rec_full["provenance"]
    assert "controls.x_ctrl" in rec_full["provenance"]


def test_multistage_rn_re_and_cfg_stage_001_002(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify rn branching, CFG-STAGE-001 control diffs, and CFG-STAGE-002."""
    monkeypatch.delenv("MESA_DIR", raising=False)
    case_dir = tmp_path / "multi_case"
    _write(
        case_dir / "inlist_zams",
        """
        &star_job
           create_pre_main_sequence_model = .true.
           save_model_when_terminate = .true.
           save_model_filename = 'zams.mod'
        /
        &controls
           mesh_delta_coeff = 1.0d0
           varcontrol_target = 1.0d-4
        /
        """,
    )
    _write(
        case_dir / "inlist_main",
        """
        &star_job
           load_saved_model = .true.
           load_model_filename = 'zams.mod'
           save_model_when_terminate = .true.
           save_model_filename = 'part2.mod'
        /
        &controls
           mesh_delta_coeff = 0.5d0
        /
        """,
    )
    _write(
        case_dir / "inlist_bad_handoff",
        """
        &star_job
           load_saved_model = .true.
           load_model_filename = 'missing_other.mod'
        /
        &controls
           mesh_delta_coeff = 0.5d0
        /
        """,
    )
    _write(
        case_dir / "rn",
        """
        #!/usr/bin/env bash
        if [ -n "$MESA_SKIP_OPTIONAL" ]; then
           cp standard_zams.mod zams.mod
        else
           do_one inlist_zams zams.mod LOGS_zams
        fi
        do_one inlist_main part2.mod LOGS_main
        do_one inlist_bad_handoff final.mod LOGS_final
        """,
    )
    _write(case_dir / "re", "#!/usr/bin/env bash\nphoto_directory=photos\n")
    _write(case_dir / "standard_zams.mod", "dummy model\n")

    # Skip optional: cp standard_zams.mod -> inlist_main -> inlist_bad_handoff.
    ops_skip = parse_rn_stages(case_dir, skip_optional=True)
    assert [op.op for op in ops_skip] == ["cp", "do_one", "do_one"]

    # Include optional: 3 do_one stages.
    res = resolve_case(
        case_dir,
        defaults_overrides={
            "controls": "mesh_delta_coeff = 1.0d0\nvarcontrol_target = 1.0d-4\n"
        },
        skip_optional=False,
    )
    assert len(res.stages) == 3
    wids = [w.warning_id for w in res.warnings]
    assert "CFG-STAGE-001:stage_1+stage_2:controls.mesh_delta_coeff" in wids
    # stage_1 -> stage_2 is a clean handoff ('zams.mod' -> 'zams.mod').
    assert not any(
        w.rule == "CFG-STAGE-002" and w.stage_id == "stage_2"
        for w in res.warnings
    )
    # stage_2 saved 'part2.mod', stage_3 loaded 'missing_other.mod' -> mismatch!
    assert "CFG-STAGE-002:stage_2+stage_3:model_path_mismatch" in wids

    # Also test fresh_model_reset, unsaved_prior_stage, and photo_boundary.
    case_b = tmp_path / "case_b"
    _write(
        case_b / "inlist_1",
        "&star_job\n  save_model_when_terminate = .false.\n/\n&controls\n/\n",
    )
    _write(
        case_b / "inlist_2",
        """
        &star_job
           create_pre_main_sequence_model = .true.
           load_saved_model = .true.
           load_model_filename = 'ghost.mod'
        /
        """,
    )
    _write(
        case_b / "rn",
        """
        do_one inlist_1 out1.mod
        cp photos/x100 restart_photo
        do_one inlist_2
        """,
    )
    res_b = resolve_case(case_b)
    b_wids = [w.warning_id for w in res_b.warnings]
    assert "CFG-STAGE-002:stage_1+stage_2:fresh_model_reset" in b_wids
    assert "CFG-STAGE-002:stage_1+stage_2:photo_boundary" in b_wids


def test_cli_map_resolve_and_pure_python_isolation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``spyres map resolve`` CLI flags, exit codes, and pure-Python."""
    monkeypatch.delenv("MESA_DIR", raising=False)
    inlist = _write(
        tmp_path / "inlist",
        """
        &controls
           mesh_delta_coeff = 1.0d0
           mesh_delta_coeff = 0.5d0
        /
        """,
    )
    assert (
        cli.main(
            [
                "map",
                "resolve",
                str(inlist),
                "--override",
                "controls.mesh_delta_coeff=0.25",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_record"]["schema"] == "spyres-run-record/1"
    warn_ids = {w["id"] for w in payload["warnings"]}
    assert "CFG-OVR-001:controls.mesh_delta_coeff" in warn_ids
    assert "CFG-OVR-004:controls.mesh_delta_coeff" in warn_ids

    # --strict-config fails until all triggered warnings are acknowledged.
    assert cli.main(["map", "resolve", str(inlist), "--strict-config"]) == 1
    capsys.readouterr()
    assert (
        cli.main(
            [
                "map",
                "resolve",
                str(inlist),
                "--strict-config",
                "--acknowledge",
                "CFG-OVR-001:controls.mesh_delta_coeff",
                "--quiet",
            ]
        )
        == 0
    )

    # strict unknown-control enforcement against V2-M1 migration map.
    bad_unknown = _write(
        tmp_path / "inlist_unknown",
        "&controls\n  definitely_not_a_mesa_control = 1\n/\n",
    )
    with pytest.raises(UnknownControlError):
        resolve_inlist(bad_unknown, strict_unknown_controls=True)

    # Pure-Python check with spyres._rust blocked in a fresh interpreter.
    code = (
        "import sys; sys.modules['spyres._rust'] = None; "
        "from spyres import cli; "
        f"rc = cli.main(['map', 'resolve', {str(inlist)!r}, '--quiet']); "
        "assert rc == 0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    # Cyclic include fails CLI cleanly with exit code 1.
    _write(
        tmp_path / "cyc",
        """
        &controls
           read_extra_controls_inlist(1) = .true.
           extra_controls_inlist_name(1) = 'cyc'
        /
        """,
    )
    assert cli.main(["map", "resolve", str(tmp_path / "cyc"), "--json"]) == 1
    err_out = capsys.readouterr()
    assert "CFG-ERR-003" in err_out.err
    assert json.loads(err_out.out)["errors"][0]["id"] == "CFG-ERR-003"


def test_mesa_test_suite_106_cases_differential_parity() -> None:
    """Differential sweep over all 106 MESA cases vs Rust/PyO3 parser."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return

    from spyres import _rust

    cases = list(resolver.iter_case_manifest_dirs(REPO_ROOT, mesa_dir))
    assert len(cases) == 106

    # 1. Verify .defaults parsing covers every entry parsed by _rust.
    for _nl, relpaths in resolver.DEFAULT_FILE_SPECS:
        for rel in relpaths:
            dpath = mesa_dir / rel
            assert dpath.is_file(), f"Missing MESA defaults file {dpath}"
            txt = dpath.read_text(encoding="utf-8", errors="replace")
            py_keys = {
                a.key
                for a in resolver.parse_mesa_defaults(
                    txt, namelist=_nl, file_label=rel
                )
            }
            rs_keys = {row[0].lower() for row in _rust.parse_defaults_text(txt)}
            assert rs_keys <= py_keys, f"{rel}: missing {rs_keys - py_keys}"

    # 2. Preload .defaults once and run full differential check over 106 cases.
    defaults_bundle = load_mesa_defaults_bundle(mesa_dir)
    for suite, case, cdir in cases:
        # 2a. Raw Fortran namelist comparison on all inlist* files in the case.
        for fpath in sorted(cdir.glob("inlist*")):
            if not fpath.is_file():
                continue
            txt = fpath.read_text(encoding="utf-8", errors="replace")
            py_blocks = [
                (
                    blk.namelist,
                    [
                        (
                            a.display_key,
                            a.subscript,
                            a.type_tag,
                            a.value,
                            a.line,
                        )
                        for a in blk.assignments
                        if not a.is_null
                    ],
                )
                for blk in parse_fortran_namelist(txt, file_label=fpath.name)
            ]
            rs_blocks = _rust.parse_namelist_text(txt)
            assert py_blocks == rs_blocks, f"Namelist diff in {fpath}"

        # 2b. rn stage parser comparison (both skip_optional=True and False).
        for skip_opt in (True, False):
            py_ops = [
                (
                    s.op,
                    s.cp_src if s.op == "cp" else s.inlist,
                    s.cp_dst if s.op == "cp" else s.output_mod,
                )
                for s in parse_rn_stages(cdir, skip_optional=skip_opt)
            ]
            rs_ops = _rust.star_parse_rn_stages(
                str(cdir), skip_optional=skip_opt
            )
            assert py_ops == rs_ops, f"rn diff in {suite}/{case}"

        # 2c. Full resolution comparison on runnable stages and defaults.
        res = resolve_case(
            cdir,
            mesa_dir=mesa_dir,
            skip_optional=True,
        )
        assert not res.errors, (
            f"Unexpected errors in {suite}/{case}: {res.errors}"
        )
        assert defaults_bundle is not None

        if suite in ("star", "astero") and case != "twin_studies":
            for st in res.stages:
                if st.spec.op != "do_one":
                    continue
                rb = _rust.star_parse_inlist_bundle(
                    str(cdir / st.spec.inlist),
                    allow_unsupported_controls=True,
                )
                pairs = (
                    (
                        "star_job",
                        "create_pre_main_sequence_model",
                        "create_pre_ms_model",
                    ),
                    (
                        "star_job",
                        "create_initial_model",
                        "create_initial_model",
                    ),
                    ("star_job", "load_saved_model", "load_saved_model"),
                    ("star_job", "load_model_filename", "load_model_filename"),
                    (
                        "star_job",
                        "save_model_when_terminate",
                        "save_model_when_terminate",
                    ),
                    ("star_job", "save_model_filename", "save_model_filename"),
                    ("star_job", "change_net", "change_net"),
                    ("star_job", "change_initial_net", "change_initial_net"),
                    ("star_job", "new_net_name", "new_net_name"),
                    ("controls", "initial_mass", "initial_mass"),
                    ("controls", "initial_y", "initial_y"),
                    ("controls", "initial_z", "initial_z"),
                    ("controls", "max_model_number", "max_model_number"),
                    ("controls", "max_age", "max_age"),
                    ("controls", "use_gold_tolerances", "use_gold_tolerances"),
                    (
                        "controls",
                        "use_gold2_tolerances",
                        "use_gold2_tolerances",
                    ),
                )
                for nl, key, rkey in pairs:
                    pv = st.get(nl, key)
                    rv = rb[rkey]
                    if (
                        key == "load_model_filename"
                        and pv == "undefined"
                        and rv == ""
                    ):
                        continue
                    if (
                        key == "max_model_number"
                        and isinstance(pv, int)
                        and pv <= 0
                        and rv is None
                    ):
                        continue
                    if isinstance(pv, float) and isinstance(rv, float):
                        assert math.isclose(
                            pv, rv, rel_tol=1e-6, abs_tol=1e-12
                        ), f"{suite}/{case} {nl}.{key}: {pv} != {rv}"
                    else:
                        assert pv == rv, (
                            f"{suite}/{case} {nl}.{key}: {pv!r} != {rv!r}"
                        )

        if suite == "astero":
            ra = _rust.astero_parse_search_controls(
                str(cdir), allow_unsupported_controls=True
            )
            for k, rv in ra.items():
                pv = res.get("astero_search_controls", k)
                if isinstance(rv, float):
                    assert isinstance(pv, (int, float))
                    assert math.isclose(
                        float(pv), rv, rel_tol=1e-6, abs_tol=1e-12
                    )
                elif isinstance(rv, (bool, int, str)):
                    assert pv == rv, f"{case} astero {k}: {pv!r} != {rv!r}"
                elif isinstance(rv, list) and rv and isinstance(rv[0], list):
                    assert isinstance(pv, dict)
                    for i0, row in enumerate(rv):
                        for j1, cell in enumerate(row, start=1):
                            if isinstance(cell, float):
                                got_2d = pv[f"{i0},{j1}"]
                                assert isinstance(got_2d, (int, float))
                                assert math.isclose(
                                    float(got_2d),
                                    cell,
                                    rel_tol=1e-6,
                                    abs_tol=1e-12,
                                )
                elif isinstance(rv, list) and rv:
                    assert isinstance(pv, dict)
                    lb = 0 if k in ("nl", "iscan_factor") else 1
                    for idx, elem in enumerate(rv, start=lb):
                        got = pv[str(idx)]
                        if isinstance(elem, float):
                            assert isinstance(got, (int, float))
                            assert math.isclose(
                                float(got), elem, rel_tol=1e-6, abs_tol=1e-12
                            )
                        else:
                            assert got == elem

        if suite == "binary":
            assert res.stages
            assert "star_1" in res.stages[0].components
            assert "star_2" in res.stages[0].components
