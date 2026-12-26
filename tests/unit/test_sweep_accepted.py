"""Unit tests for `scripts/lab/sweep_accepted.py`."""

from __future__ import annotations

import importlib.util
import pathlib
import stat
import sys
from typing import Any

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
        )[0]
        == "1_reached_termination"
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
