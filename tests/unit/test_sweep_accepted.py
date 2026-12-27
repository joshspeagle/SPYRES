"""Unit tests for `scripts/lab/sweep_accepted.py`."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import stat
import sys
from typing import Any

import pytest

SCRIPT_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "lab"
    / "sweep_accepted.py"
)


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("sweep_accepted", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sweep_accepted"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_history(
    path: pathlib.Path, cols: list[str], rows: list[list[str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["1", "h", "v", "", "1"]
    col_line = " ".join(cols)
    body = [" ".join(r) for r in rows]
    path.write_text("\n".join([*header, col_line, *body]) + "\n")


def test_select_accepted_cases_filters_and_sorts() -> None:
    mod = _load_module()
    scoreboard = {
        "cases": [
            {"case": "b_case", "suite": "star", "state": "settings_accepted"},
            {"case": "ref_case", "suite": "star", "state": "refused"},
            {"case": "bin_case", "suite": "binary", "state": "start"},
            {
                "case": "a_case",
                "suite": "star",
                "state": "starts_outputs_missing",
            },
        ]
    }
    got = [c["case"] for c in mod.select_accepted_cases(scoreboard)]
    assert got == ["a_case", "b_case"]


def test_choose_workers_bounds_by_ram_and_cpu() -> None:
    mod = _load_module()
    assert mod.choose_workers(None, 2, cpu_count=16, mem_available_gib=6.0) == 2
    assert mod.choose_workers(8, 2, cpu_count=16, mem_available_gib=6.0) == 2
    assert mod.choose_workers(None, 4, cpu_count=8, mem_available_gib=32.0) == 2
    assert mod.choose_workers(None, 2, cpu_count=4, mem_available_gib=0.5) == 1


def test_classify_outcome_covers_all_s1_groups() -> None:
    mod = _load_module()
    assert (
        mod.classify_outcome(
            "mode control; stop: xa_central_lower_limit(1) h1 < 0.01",
            "",
            False,
            90.0,
            0,
            required_termination="xa_central_lower_limit",
        )[0]
        == "1_reached_termination"
    )
    assert (
        mod.classify_outcome(
            "mode control; stop: engine error: time step 5.3e-7 s not above "
            "the minimum",
            "",
            False,
            90.0,
            0,
            required_termination="xa_central_lower_limit",
        )[0]
        == "8_engine_error"
    )
    assert (
        mod.classify_outcome(
            "mode control; stop: some unexpected text",
            "",
            False,
            90.0,
            0,
            required_termination="xa_central_lower_limit",
        )[0]
        == "9_other_error"
    )
    assert (
        mod.classify_outcome(
            "mode control; stop: xa_central_lower_limit(1) h1 < 0.01",
            "",
            False,
            90.0,
            0,
            required_termination="",
        )[0]
        == "9_other_error"
    )
    # `case hook:` stops satisfy only extras_check_model / extras_finish_step.
    assert (
        mod.classify_outcome(
            "mode control; stop: case hook: crossed blue edge to start "
            "3rd crossing",
            "",
            False,
            90.0,
            0,
            required_termination="extras_check_model",
        )[0]
        == "1_reached_termination"
    )
    assert (
        mod.classify_outcome(
            "mode control; stop: Case Hook: reached custom finish condition",
            "",
            False,
            90.0,
            0,
            required_termination="extras_finish_step",
        )[0]
        == "1_reached_termination"
    )
    assert (
        mod.classify_outcome(
            "mode control; stop: case hook: crossed blue edge despite "
            "xa_central_lower_limit",
            "",
            False,
            90.0,
            0,
            required_termination="xa_central_lower_limit",
        )[0]
        == "9_other_error"
    )
    assert (
        mod.classify_outcome(
            "mode control; stop: max_steps 19", "", False, 90, 0
        )[0]
        == "2_max_model_number"
    )
    assert (
        mod.classify_outcome("", "m 1\nm 2\n", True, 90.0, None)[0]
        == "3_timeout"
    )
    assert (
        mod.classify_outcome(
            "",
            "Error: Model(\"init_mod: .mod species 'h2' "
            'is absent from target network")',
            False,
            90.0,
            1,
        )[0]
        == "4_mod_species_absent"
    )
    assert (
        mod.classify_outcome(
            "",
            'Error: Model("init_mod: net_change cannot '
            'inject solar abundance")',
            False,
            90.0,
            1,
        )[0]
        == "5_net_change_bucket_nonempty"
    )
    assert (
        mod.classify_outcome(
            "",
            'Error: Model("network x.net has 10 species; '
            'composition solve is compiled for [8]")',
            False,
            90.0,
            1,
        )[0]
        == "6_network_unsupported"
    )
    assert (
        mod.classify_outcome(
            "",
            'Error: "&star_job create_pre_main_sequence_model '
            '= .true.: missing"',
            False,
            90.0,
            1,
        )[0]
        == "7_create_pre_ms_needs_capture"
    )


def test_read_history_and_interp_handles_fortran_d_exponents(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_module()
    hist = tmp_path / "history.data"
    _write_history(
        hist,
        ["model_number", "star_age", "log_L", "center_h1"],
        [
            ["0", "0.0D+00", "0.5D+00", "0.70D+00"],
            ["10", "1.0D+08", "0.7D+00", "0.50D+00"],
        ],
    )
    rows = mod.read_mesa_history(hist)
    assert len(rows) == 2
    mid = mod.interp_history_row(rows, "star_age", 5.0e7)
    assert mid is not None
    assert abs(mid["log_L"] - 0.6) < 1e-12
    assert abs(mid["center_h1"] - 0.6) < 1e-12
    assert mod.interp_history_row(rows, "star_age", 2.0e8) is None


def test_run_sweep_end_to_end_with_mock_case_run(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_module()
    mock_bin = tmp_path / "case_run.py"
    mock_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys\n"
        "out = pathlib.Path(sys.argv[2])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "inlist = os.environ['STAR_INLISTS']\n"
        "if 'ok_case' in inlist:\n"
        "    (out / 'run.txt').write_text(\n"
        "        '  start_path = a/zams.mod\\n'\n"
        "        'mode control; stop: xa_central_lower_limit(1) h1 < 0.1\\n'\n"
        "        'steps 10 tries 11 iterations 30\\n'\n"
        "    )\n"
        "    logs = out / 'LOGS'\n"
        "    logs.mkdir(exist_ok=True)\n"
        "    (logs / 'history.data').write_text(\n"
        "        '1\\nh\\nv\\n\\n1\\n'\n"
        "        'model_number star_age log_L log_Teff "
        "log_center_T center_h1\\n'\n"
        "        '0 0.0 0.5 3.8 7.2 0.7\\n'\n"
        "        '10 1.0e8 0.6 3.81 7.25 0.09\\n'\n"
        "    )\n"
        "    sys.exit(0)\n"
        "sys.stderr.write(\n"
        "    'Error: Model(\"init_mod: .mod species \\'h2\\' '\n"
        "    'is absent from target network\")\\n'\n"
        ")\n"
        "sys.exit(1)\n"
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)

    mesa_dir = tmp_path / "mesa"
    for case in ("ok_case", "bad_case"):
        cdir = mesa_dir / "star" / "test_suite" / case
        cdir.mkdir(parents=True)
        (cdir / "inlist_header").write_text("")
    ref_hist = tmp_path / "refs" / "ok_case" / "LOGS" / "history.data"
    _write_history(
        ref_hist,
        [
            "model_number",
            "star_age",
            "log_L",
            "log_Teff",
            "log_cntr_T",
            "center_h1",
        ],
        [
            ["0", "0.0", "0.5", "3.8", "7.2", "0.7"],
            ["10", "1.0e8", "0.601", "3.81", "7.25", "0.09"],
        ],
    )

    scoreboard = {
        "cases": [
            {
                "case": "ok_case",
                "suite": "star",
                "state": "starts_outputs_missing",
                "header": "inlist_header",
                "required_termination": "xa_central_lower_limit",
            },
            {
                "case": "bad_case",
                "suite": "star",
                "state": "starts_outputs_missing",
                "header": "inlist_header",
                "required_termination": "log_L_upper_limit",
            },
        ]
    }
    out_tsv = tmp_path / "summary.tsv"
    out_md = tmp_path / "summary.md"
    cfg = mod.SweepConfig(
        case_run=mock_bin,
        test_suite_dir=mesa_dir / "star" / "test_suite",
        mesa_dir=mesa_dir,
        data_dir=tmp_path / "data",
        out_dir=tmp_path / "runs",
        out_tsv=out_tsv,
        mesa_histories_dir=tmp_path / "refs",
        out_md=out_md,
        workers=2,
        threads_per_worker=1,
    )
    records = mod.run_sweep(scoreboard, cfg)
    assert [r.group for r in records] == [
        "1_reached_termination",
        "4_mod_species_absent",
    ]
    assert "dlogL=-0.0010" in records[0].diff_same_point
    assert records[0].steps_retries == "10 (1)"
    tsv_lines = out_tsv.read_text().splitlines()
    assert len(tsv_lines) == 3
    md_text = out_md.read_text()
    assert "Reached required termination (1)" in md_text
    assert ".mod species absent from target network (1)" in md_text
    assert "Case's own check" in md_text
    assert tsv_lines[0].endswith("\tcase_own_check")
    assert records[0].case_own_check == "—"
    assert records[1].case_own_check == "—"


def test_run_sweep_marks_unfinished_checked_case_na(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_module()
    mock_bin = tmp_path / "case_run_max_steps.py"
    mock_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[2])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'run.txt').write_text(\n"
        "    'mode control; stop: max_steps 50\\n'\n"
        "    'steps 50 tries 50 iterations 100\\n'\n"
        ")\n"
        "logs = out / 'LOGS'\n"
        "logs.mkdir(exist_ok=True)\n"
        "(logs / 'history.data').write_text(\n"
        "    '1\\nh\\nv\\n\\n1\\n'\n"
        "    'model_number star_age fe_core_mass fe_core_infall\\n'\n"
        "    '50 1.0e7 0.2 1.0e3\\n'\n"
        ")\n"
        "sys.exit(0)\n"
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)
    mesa_dir = tmp_path / "mesa"
    cdir = mesa_dir / "star" / "test_suite" / "12M_pre_ms_to_core_collapse"
    cdir.mkdir(parents=True)
    (cdir / "inlist_header").write_text("")
    scoreboard = {
        "cases": [
            {
                "case": "12M_pre_ms_to_core_collapse",
                "suite": "star",
                "state": "starts_outputs_missing",
                "header": "inlist_header",
                "required_termination": "fe_core_infall_limit",
            }
        ]
    }
    cfg = mod.SweepConfig(
        case_run=mock_bin,
        test_suite_dir=mesa_dir / "star" / "test_suite",
        mesa_dir=mesa_dir,
        data_dir=tmp_path / "data",
        out_dir=tmp_path / "runs",
        out_tsv=tmp_path / "summary.tsv",
        workers=1,
        threads_per_worker=1,
    )
    records = mod.run_sweep(scoreboard, cfg)
    assert records[0].group == "2_max_model_number"
    assert records[0].case_own_check == "n/a (not finished)"


def test_classify_max_model_number_group_one_at_mesa_end() -> None:
    mod = _load_module()
    group, why = mod.classify_outcome(
        "mode control; stop: max_steps 20",
        "",
        False,
        90.0,
        0,
        required_termination="max_model_number|extras_finish_step",
        spy_final_model=20,
        mesa_final_model=20,
    )
    assert group == "1_reached_termination"
    assert "MESA end" in why

    group_short, _ = mod.classify_outcome(
        "mode control; stop: max_steps 19",
        "",
        False,
        90.0,
        0,
        required_termination="max_model_number|extras_finish_step",
        spy_final_model=19,
        mesa_final_model=20,
    )
    assert group_short == "2_max_model_number"

    group_other_req, _ = mod.classify_outcome(
        "mode control; stop: max_steps 199",
        "",
        False,
        90.0,
        0,
        required_termination="xa_central_lower_limit",
        spy_final_model=199,
        mesa_final_model=199,
    )
    assert group_other_req == "2_max_model_number"


def test_compute_xc_rows_ratios_tiny_shift_guard_and_flag() -> None:
    mod = _load_module()
    # Base ages: 1000 at Xc=0.50, 2000 at Xc=0.01.
    # F ages: +0.10% at Xc=0.50 (max shift), +0.005% at Xc=0.01 (tiny!).
    # SPY ages: +0.25% at Xc=0.50 (2.5x -> [>2x]), +0.10% at Xc=0.01 (1.0x*max).
    base_rows = [
        {
            "center_h1": 0.50,
            "star_age": 1000.0,
            "log_L": 0.50,
            "log_Teff": 3.80,
            "log_cntr_T": 7.30,
        },
        {
            "center_h1": 0.01,
            "star_age": 2000.0,
            "log_L": 0.80,
            "log_Teff": 3.70,
            "log_cntr_T": 7.45,
        },
    ]
    f_rows = [
        {
            "center_h1": 0.50,
            "star_age": 1001.0,
            "log_L": 0.501,
            "log_Teff": 3.801,
            "log_cntr_T": 7.301,
        },
        {
            "center_h1": 0.01,
            "star_age": 2000.1,
            "log_L": 0.801,
            "log_Teff": 3.701,
            "log_cntr_T": 7.451,
        },
    ]
    spy_rows = [
        {
            "center_h1": 0.50,
            "star_age": 1002.5,
            "log_L": 0.5005,
            "log_Teff": 3.8002,
            "log_center_T": 7.3002,
        },
        {
            "center_h1": 0.01,
            "star_age": 2002.0,
            "log_L": 0.8005,
            "log_Teff": 3.7002,
            "log_center_T": 7.4502,
        },
    ]
    rows = mod.compute_xc_rows("demo", spy_rows, base_rows, base_rows, f_rows)
    assert len(rows) == 4
    r50, r01 = rows[0], rows[3]
    assert r50.xc == 0.50 and r01.xc == 0.01
    assert abs(r50.age_ratio - 2.5) < 1e-9
    assert "age" in r50.flagged_fields
    assert "age" not in r50.max_unit_fields

    # At Xc=0.01, 0.005% < 0.25 * 0.10%, so unit falls back to 0.10% -> 1.0x.
    assert abs(r01.age_ratio - 1.0) < 1e-9
    assert "age" in r01.max_unit_fields
    assert "age" not in r01.flagged_fields

    md = mod.render_xc_markdown(rows)
    assert "[>2x]" in md
    assert "*max" in md
    assert "0.25 * max_over_4_Xc" in md


def test_find_ladder_histories_nested_and_flat(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_module()
    nested = tmp_path / "nested"
    _write_history(
        nested / "c1" / "Base" / "trace" / "LOGS" / "history.data",
        ["model_number"],
        [["1"]],
    )
    _write_history(
        nested / "c1" / "F" / "trace" / "LOGS" / "history.data",
        ["model_number"],
        [["1"]],
    )
    b1, f1 = mod.find_ladder_histories(nested, "c1")
    assert b1 is not None and f1 is not None

    flat = tmp_path / "flat"
    _write_history(
        flat
        / "ladder-overlay-star-c2-Base"
        / "trace"
        / "LOGS"
        / "history.data",
        ["model_number"],
        [["1"]],
    )
    _write_history(
        flat / "ladder-overlay-star-c2-F" / "trace" / "LOGS" / "history.data",
        ["model_number"],
        [["1"]],
    )
    b2, f2 = mod.find_ladder_histories(flat, "c2")
    assert b2 is not None and f2 is not None


def test_match_same_point_prefers_xc_and_guards_coarse_age() -> None:
    mod = _load_module()
    ref_ms = [
        {
            "model_number": 1.0,
            "star_age": 1.0e5,
            "log_L": 0.5,
            "center_h1": 0.70,
        },
        {
            "model_number": 50.0,
            "star_age": 8.6e8,
            "log_L": 0.7,
            "center_h1": 0.49,
        },
    ]
    spy_ms = [
        {
            "model_number": 49.0,
            "star_age": 8.4e8,
            "log_L": 0.69,
            "center_h1": 0.50,
        }
    ]
    out_xc = mod._match_same_point(spy_ms, ref_ms)
    assert out_xc.startswith("@Xc ")
    assert "dage=" in out_xc

    # Post-MS (center_h1=0) with coarse MESA age gap rejects age interp.
    ref_coarse = [
        {
            "model_number": 1.0,
            "star_age": 1.0e5,
            "log_L": 4.0,
            "center_h1": 0.0,
        },
        {
            "model_number": 10.0,
            "star_age": 5.0e5,
            "log_L": 4.5,
            "center_h1": 0.0,
        },
    ]
    spy_post = [
        {
            "model_number": 15.0,
            "star_age": 3.0e5,
            "log_L": 4.2,
            "center_h1": 0.0,
        }
    ]
    assert mod._match_same_point(spy_post, ref_coarse) == "no_close_match"

    # Close MESA age spacing (1% gap) permits @SPY_age matching.
    ref_fine = [
        {
            "model_number": 1.0,
            "star_age": 1.00e8,
            "log_L": 4.0,
            "center_h1": 0.0,
        },
        {
            "model_number": 2.0,
            "star_age": 1.01e8,
            "log_L": 4.1,
            "center_h1": 0.0,
        },
    ]
    spy_fine = [
        {
            "model_number": 2.0,
            "star_age": 1.005e8,
            "log_L": 4.05,
            "center_h1": 0.0,
        }
    ]
    assert mod._match_same_point(spy_fine, ref_fine).startswith("@SPY_age ")


def test_header_metadata_commit_and_date(tmp_path: pathlib.Path) -> None:
    mod = _load_module()
    assert mod.detect_engine_commit("abc123456") == "abc123456"
    assert mod.detect_engine_commit(None) == "unknown"
    assert mod.detect_engine_commit("   ") == "unknown"
    assert mod.detect_scoreboard_date("2026-12-26", {}) == "2026-12-26"
    assert (
        mod.detect_scoreboard_date(None, {"generated_at": "2026-12-25"})
        == "2026-12-25"
    )
    sb_file = tmp_path / "sb.json"
    sb_file.write_text("{}")
    got_date = mod.detect_scoreboard_date(None, {}, sb_file)
    assert len(got_date) == 10 and got_date[4] == "-"
    assert mod.detect_scoreboard_date(None, {}, None) == "unknown"

    md = mod.render_grouped_markdown(
        [],
        engine_commit="9565261e6",
        scoreboard_date="2026-12-26",
    )
    assert "Engine commit: `9565261e6`" in md
    assert "Scoreboard date: `2026-12-26`" in md


def test_prems_auto_start_and_repeatable_set_env(
    tmp_path: pathlib.Path,
) -> None:
    import json

    import pytest

    mod = _load_module()
    mock_bin = tmp_path / "case_run_env.py"
    mock_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "out = pathlib.Path(sys.argv[2])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "star_env = {k: v for k, v in os.environ.items() "
        "if k.startswith('STAR_')}\n"
        "(out / 'env.json').write_text(json.dumps(star_env))\n"
        "(out / 'run.txt').write_text(\n"
        "    'mode control; stop: stop_near_zams: 0.91 >= 0.9\\n'\n"
        "    'steps 5 tries 5 iterations 10\\n'\n"
        ")\n"
        "sys.exit(0)\n"
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)

    mesa_dir = tmp_path / "mesa"
    prems_dir = mesa_dir / "star" / "test_suite" / "prems_case"
    prems_dir.mkdir(parents=True)
    (prems_dir / "inlist_header").write_text(
        "&star_job\n"
        "  ! create_pre_main_sequence_model = .false.\n"
        "  create_pre_main_sequence_model = .true.\n"
        "/\n"
    )
    scoreboard = {
        "cases": [
            {
                "case": "prems_case",
                "suite": "star",
                "state": "starts_outputs_missing",
                "header": "inlist_header",
                "required_termination": "stop_near_zams",
            }
        ]
    }
    sb_path = tmp_path / "sb.json"
    sb_path.write_text(json.dumps(scoreboard))
    out_tsv = tmp_path / "out.tsv"
    out_md = tmp_path / "out.md"

    rc = mod.main(
        [
            "--scoreboard",
            str(sb_path),
            "--case-run",
            str(mock_bin),
            "--mesa-dir",
            str(mesa_dir),
            "--data-dir",
            str(tmp_path / "data"),
            "--out-dir",
            str(tmp_path / "runs"),
            "--out-tsv",
            str(out_tsv),
            "--out-md",
            str(out_md),
            "--workers",
            "1",
            "--threads",
            "1",
            "--set",
            "STAR_FOO=bar",
            "--set",
            "STAR_BAZ=1",
        ]
    )
    assert rc == 0
    seen_env = json.loads(
        (tmp_path / "runs" / "prems_case" / "env.json").read_text()
    )
    assert seen_env["STAR_START"] == "prems"
    assert seen_env["STAR_FOO"] == "bar"
    assert seen_env["STAR_BAZ"] == "1"

    tsv_lines = out_tsv.read_text().splitlines()
    assert tsv_lines[0] == "# set: STAR_FOO=bar STAR_BAZ=1"
    assert tsv_lines[1].startswith("group\tcase\t")
    assert tsv_lines[2].startswith("1_reached_termination\tprems_case\t")
    md_text = out_md.read_text()
    assert "Set: `STAR_FOO=bar` `STAR_BAZ=1`" in md_text

    # Commented-out create_pre_main_sequence_model = .true. must NOT trigger.
    commented_dir = mesa_dir / "star" / "test_suite" / "commented_case"
    commented_dir.mkdir(parents=True)
    (commented_dir / "inlist_header").write_text(
        "&star_job\n  ! create_pre_main_sequence_model = .true.\n/\n"
    )
    assert mod._uses_create_pre_ms(commented_dir, "inlist_header") is False

    # Invalid --set tokens fail cleanly via parser.error (SystemExit(2)).
    for bad in ("NOT_STAR=1", "FOO", "=bar", "STAR_=1", "STAR_BAD-KEY=1"):
        with pytest.raises(ValueError, match="invalid --set"):
            mod.parse_star_env([bad])
    with pytest.raises(SystemExit) as exc_info:
        mod.main(
            [
                "--scoreboard",
                str(sb_path),
                "--case-run",
                str(mock_bin),
                "--mesa-dir",
                str(mesa_dir),
                "--data-dir",
                str(tmp_path / "data"),
                "--out-dir",
                str(tmp_path / "runs2"),
                "--out-tsv",
                str(tmp_path / "out2.tsv"),
                "--set",
                "NOT_STAR=1",
            ]
        )
    assert exc_info.value.code == 2


def test_stop_near_zams_classification_and_mesa_history_lookup(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_module()
    stop_line = (
        "mode control; stop: stop_near_zams: 0.9404893947115415 >= 0.9 "
        "(do_one_utils.f90:1166)"
    )
    assert (
        mod.classify_outcome(
            stop_line,
            "",
            False,
            90.0,
            0,
            required_termination="Lnuc_div_L_zams_limit",
        )[0]
        == "1_reached_termination"
    )
    assert (
        mod.classify_outcome(
            stop_line,
            "",
            False,
            90.0,
            0,
            required_termination="stop_near_zams",
        )[0]
        == "1_reached_termination"
    )
    assert (
        mod.classify_outcome(
            stop_line,
            "",
            False,
            90.0,
            0,
            required_termination="xa_central_lower_limit",
        )[0]
        == "9_other_error"
    )

    # Direct runs/star layout (<root>/<case>/LOGS/history.data).
    runs_star = tmp_path / "runs_root"
    _write_history(
        runs_star / "make_zams" / "LOGS" / "history.data",
        ["model_number", "star_age"],
        [["192", "1.298e6"]],
    )
    _write_history(
        runs_star / "custom_colors" / "LOGS" / "history.data",
        ["model_number", "star_age"],
        [["683", "4.618e7"]],
    )
    assert mod.find_mesa_history(runs_star, "make_zams") == (
        runs_star / "make_zams" / "LOGS" / "history.data"
    )
    assert mod.find_mesa_history(runs_star, "custom_colors") == (
        runs_star / "custom_colors" / "LOGS" / "history.data"
    )

    # Bundle root (<bundle>/runs/star/<case>/LOGS/history.data).
    bundle = tmp_path / "bundle"
    _write_history(
        bundle / "runs" / "star" / "make_zams" / "LOGS" / "history.data",
        ["model_number", "star_age"],
        [["192", "1.298e6"]],
    )
    _write_history(
        bundle / "thinned" / "star" / "custom_colors.data",
        ["model_number", "star_age"],
        [["683", "4.618e7"]],
    )
    assert mod.find_mesa_history(bundle, "make_zams") == (
        bundle / "runs" / "star" / "make_zams" / "LOGS" / "history.data"
    )
    assert mod.find_mesa_history(bundle, "custom_colors") == (
        bundle / "thinned" / "star" / "custom_colors.data"
    )

    # Direct thinned/star layout (<root>/<case>.data).
    thinned = tmp_path / "thinned_star"
    _write_history(
        thinned / "make_zams.data",
        ["model_number", "star_age"],
        [["192", "1.298e6"]],
    )
    assert mod.find_mesa_history(thinned, "make_zams") == (
        thinned / "make_zams.data"
    )
    assert mod.find_mesa_history(thinned, "missing_case") is None
    assert mod.find_mesa_history(None, "make_zams") is None


def test_find_mesa_history_reads_case_result_history_files_and_warns_missing(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Resolve `case_result.json` `history_files` first and warn if missing."""
    mod = _load_module()
    bundle = tmp_path / "bundle"
    rcrb_dir = bundle / "runs" / "star" / "R_CrB_star"
    rcrb_hist = rcrb_dir / "LOGS_R_CrB_star" / "history.data"
    _write_history(
        rcrb_hist,
        ["model_number", "star_age"],
        [["167", "2.229e4"]],
    )
    (rcrb_dir / "case_result.json").write_text(
        json.dumps({"history_files": ["LOGS_R_CrB_star/history.data"]}),
        encoding="utf-8",
    )
    assert mod.find_mesa_history(bundle, "R_CrB_star") == rcrb_hist
    assert capsys.readouterr().err == ""

    # Missing listed file warns loudly on stderr and returns None when absent.
    miss_dir = bundle / "runs" / "star" / "missing_listed"
    miss_dir.mkdir(parents=True)
    (miss_dir / "case_result.json").write_text(
        json.dumps({"history_files": ["LOGS_custom/history.data"]}),
        encoding="utf-8",
    )
    assert mod.find_mesa_history(bundle, "missing_listed") is None
    err = capsys.readouterr().err
    assert "WARNING:" in err
    assert "LOGS_custom/history.data" in err

    # Fallback after missing listed file still warns loudly.
    fb_dir = bundle / "runs" / "star" / "fallback_case"
    fb_hist = fb_dir / "LOGS" / "history.data"
    _write_history(fb_hist, ["model_number", "star_age"], [["10", "1.0"]])
    (fb_dir / "case_result.json").write_text(
        json.dumps({"history_files": ["LOGS_gone/history.data"]}),
        encoding="utf-8",
    )
    assert mod.find_mesa_history(bundle, "fallback_case") == fb_hist
    err = capsys.readouterr().err
    assert "LOGS_gone/history.data" in err
    assert "falling back" in err


def test_find_mesa_history_multifile_requires_unique_log_directory(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Multi-file `history_files` requires a unique `log_directory` match."""
    mod = _load_module()
    bundle = tmp_path / "bundle"
    case_dir = bundle / "runs" / "star" / "1M_pre_ms_to_wd"
    part_a = case_dir / "LOGS_start" / "history.data"
    part_b = case_dir / "LOGS_to_wd" / "history.data"
    default_hist = case_dir / "LOGS" / "history.data"
    _write_history(part_a, ["model_number", "star_age"], [["1", "1.0"]])
    _write_history(part_b, ["model_number", "star_age"], [["2", "2.0"]])
    # Even if LOGS/history.data exists, ambiguity must return None.
    _write_history(default_hist, ["model_number", "star_age"], [["9", "9.0"]])
    listed = ["LOGS_start/history.data", "LOGS_to_wd/history.data"]
    (case_dir / "case_result.json").write_text(
        json.dumps({"history_files": listed}),
        encoding="utf-8",
    )

    # 1. Two listed files + no log_directory -> None + warning listing both.
    assert mod.find_mesa_history(bundle, "1M_pre_ms_to_wd") is None
    err = capsys.readouterr().err
    assert "WARNING:" in err
    assert "LOGS_start/history.data" in err
    assert "LOGS_to_wd/history.data" in err

    # 2. Two listed files + matching log_directory -> returns that exact file.
    assert (
        mod.find_mesa_history(
            bundle, "1M_pre_ms_to_wd", log_directory="LOGS_to_wd"
        )
        == part_b
    )
    assert capsys.readouterr().err == ""

    # 3. Two listed files + unmatched log_directory -> None + warning.
    assert (
        mod.find_mesa_history(
            bundle, "1M_pre_ms_to_wd", log_directory="LOGS_other"
        )
        is None
    )
    err = capsys.readouterr().err
    assert "WARNING:" in err
    assert "LOGS_start/history.data" in err
    assert "LOGS_to_wd/history.data" in err
