# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for closing a step-dump window at the end of its stage (#608)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import ModuleType

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
STEPDUMPS = REPO / "benchmarks" / "fortran_mesa" / "stepdumps"


def _load(name: str, path: pathlib.Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rs = _load("run_stepdumps", STEPDUMPS / "run_stepdumps.py")


@pytest.mark.parametrize(
    ("records", "stage", "expected"),
    [
        (["RUN"], 2, "not_started"),
        (["RUN", "CALL 1 5 x"], 1, "running_open"),
        (["RUN", "CALL 1 5 x", "DONE"], 1, "running_closed"),
        (["RUN", "CALL 1 5 x", "RUN"], 1, "ended_open"),
        (["RUN", "CALL 1 5 x", "DONE", "RUN"], 1, "running_closed"),
        (["RUN", "RUN"], 1, "ended_unopened"),
        (["RUN"], 1, "running_closed"),
        (["RUN", "RUN", "CALL 1 9 x"], 2, "running_open"),
    ],
)
def test_stage_window_state_classifies_the_selected_section(
    records: list[str], stage: int, expected: str
) -> None:
    assert rs.stage_window_state(records, stage) == expected


def test_run_appends_done_and_stops_when_the_next_stage_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "x.raw"
    script = tmp_path / "run_case.sh"
    # Stage 1 writes a window and ends; stage 2 starts and would run long.
    script.write_text(
        f'printf "RUN\\nCALL 1 5 x\\nRUN\\n" >> {raw}\nsleep 120\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(rs, "RUN_CASE", script)
    monkeypatch.setattr(rs, "POLL_SEC", 0.1)
    status = rs._run("star/x", {}, 60, raw, 1)
    assert "DONE appended" in status
    assert raw.read_text().splitlines() == ["RUN", "CALL 1 5 x", "RUN", "DONE"]


def test_run_appends_done_when_the_last_stage_exits_with_window_open(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "x.raw"
    script = tmp_path / "run_case.sh"
    script.write_text(
        f'printf "RUN\\nCALL 1 5 x\\n" >> {raw}\n', encoding="utf-8"
    )
    monkeypatch.setattr(rs, "RUN_CASE", script)
    monkeypatch.setattr(rs, "POLL_SEC", 0.1)
    status = rs._run("star/x", {}, 60, raw, 1)
    assert "DONE appended" in status
    assert raw.read_text().splitlines()[-1] == "DONE"


def test_run_does_not_close_a_window_that_never_opened(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "x.raw"
    script = tmp_path / "run_case.sh"
    script.write_text(f'printf "RUN\\n" >> {raw}\n', encoding="utf-8")
    monkeypatch.setattr(rs, "RUN_CASE", script)
    monkeypatch.setattr(rs, "POLL_SEC", 0.1)
    rs._run("star/x", {}, 60, raw, 1)
    assert "DONE" not in raw.read_text().splitlines()


def test_expected_stars_for_case_inspects_binary_job_inlists(
    tmp_path: pathlib.Path,
) -> None:
    # Missing case directory or missing inlists must raise rather than default
    # to 1.
    with pytest.raises(FileNotFoundError, match="case directory"):
        rs.expected_stars_for_case(tmp_path / "missing_case", "binary")

    empty_dir = tmp_path / "empty_star"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="missing inlist"):
        rs.expected_stars_for_case(empty_dir, "star")
    with pytest.raises(FileNotFoundError, match="missing binary inlist"):
        rs.expected_stars_for_case(empty_dir, "binary")

    star_dir = tmp_path / "star_case"
    star_dir.mkdir()
    (star_dir / "inlist_1.3M").write_text("&star_job\n/\n", encoding="utf-8")
    assert rs.expected_stars_for_case(star_dir, "star") == 1

    # Star multi-star case (such as twin_studies) reads num_stars from
    # inlist_multi_stars_job.
    twin_dir = tmp_path / "twin_studies"
    twin_dir.mkdir()
    (twin_dir / "inlist_multi_stars_job").write_text(
        "&multi_stars_job\n  num_stars = 2\n/\n",
        encoding="utf-8",
    )
    assert rs.expected_stars_for_case(twin_dir, "star") == 2

    bin_two = tmp_path / "two_star"
    bin_two.mkdir()
    (bin_two / "inlist").write_text(
        "&binary_job\n"
        "  read_extra_binary_job_inlist(1) = T\n"
        "  extra_binary_job_inlist_name(1) = 'inlist_project'\n"
        "/\n",
        encoding="utf-8",
    )
    (bin_two / "inlist_project").write_text(
        "&binary_job\n"
        "  ! evolve_both_stars = .false.\n"
        "  evolve_both_stars = .T.\n"
        "/\n",
        encoding="utf-8",
    )
    assert rs.expected_stars_for_case(bin_two, "binary") == 2

    bin_one = tmp_path / "one_star"
    bin_one.mkdir()
    (bin_one / "inlist_project").write_text(
        "&binary_job\n"
        "  ! evolve_both_stars = .true.\n"
        "  evolve_both_stars = .f.\n"
        "/\n",
        encoding="utf-8",
    )
    assert rs.expected_stars_for_case(bin_one, "binary") == 1


def test_run_case_sets_nstars_env_header_and_rejects_mismatched_existing_dump(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesa_dir = tmp_path / "mesa"
    case_dir = mesa_dir / "binary" / "test_suite" / "double_bh"
    case_dir.mkdir(parents=True)
    (case_dir / "rn").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (case_dir / "inlist").write_text(
        "&binary_job\n"
        "  read_extra_binary_job_inlist(1) = .true.\n"
        "  extra_binary_job_inlist_name(1) = 'inlist_project'\n"
        "/\n",
        encoding="utf-8",
    )
    (case_dir / "inlist_project").write_text(
        "&binary_job\n  evolve_both_stars = .true.\n/\n",
        encoding="utf-8",
    )
    seen_env: dict[str, str] = {}
    star_ids_to_write = [1]

    def fake_run(
        ident: str,
        run_env: dict[str, str],
        timeout_sec: int,
        raw: pathlib.Path | None = None,
        stage: int = 0,
    ) -> str:
        seen_env.update(run_env)
        assert raw is not None
        lines = ["RUN"]
        for sid in star_ids_to_write:
            lines.append(f"CALL {sid} 1 0 0 0 1 1")
        lines.append("DONE")
        raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return "rc=0"

    monkeypatch.setattr(rs, "_run", fake_run)
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "mesa_version": "r26.4.1",
        "compiler": "gfortran 15.2.0",
        "mesa_sdk_version": "x86_64-linux-26.6.1",
        "omp_num_threads": "4",
        "occurrence": "1",
    }

    # With NSTARS=2, a star-1-only raw dump must fail instead of recording
    # done=True.
    with pytest.raises(ValueError, match="missing \\[2\\]"):
        rs.run_case(
            "binary/double_bh",
            {"MESA_DIR": str(mesa_dir)},
            work_dir,
            out_dir,
            3,
            60,
            meta,
        )
    assert not (out_dir / "binary" / "double_bh.stepdump").exists()

    # Clean work dir for rerun with both stars present.
    for p in work_dir.rglob("*"):
        if p.is_file():
            p.unlink()
    star_ids_to_write[:] = [1, 2]
    status = rs.run_case(
        "binary/double_bh",
        {"MESA_DIR": str(mesa_dir)},
        work_dir,
        out_dir,
        3,
        60,
        meta,
    )
    assert "done=True" in status
    assert seen_env["SPYRES_STEPDUMP_NSTARS"] == "2"
    written = (out_dir / "binary" / "double_bh.stepdump").read_text(
        encoding="utf-8"
    )
    assert "# expected_stars: 2\n" in written

    # A legacy dump lacking `# expected_stars:` defaults to 1, so re-running
    # a two-star binary into an existing 1-star dump refuses the stale file.
    legacy = out_dir / "binary" / "double_bh.stepdump"
    legacy.write_text(
        "# first_model: first of the run\n"
        "# steps_per_star: 3\n"
        "RUN\nCALL 1 1 0 0 0 1 1\nDONE\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="exists with a different window"):
        rs.run_case(
            "binary/double_bh",
            {"MESA_DIR": str(mesa_dir)},
            work_dir,
            out_dir,
            3,
            60,
            meta,
        )
