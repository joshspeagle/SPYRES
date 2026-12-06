# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of ``spyres trace --stage/--occurrence`` option handling (#608)."""

from __future__ import annotations

import os
import pathlib

import pytest

from spyres.testing.harness import _verdict_types, harness_runner
from spyres.testing.harness.cli import trace as cli_trace


def _dump(tmp_path: pathlib.Path, header: str) -> pathlib.Path:
    path = tmp_path / "mesa.stepdump"
    path.write_text(header + "RUN\n", encoding="utf-8")
    return path


def test_selectors_default_to_the_dump_header(tmp_path: pathlib.Path) -> None:
    dump = _dump(tmp_path, "# stage: 2\n# occurrence: 3\n")
    assert cli_trace._stepdump_selectors(dump, None, None) == (2, 3)


def test_explicit_selectors_override_the_header(
    tmp_path: pathlib.Path,
) -> None:
    dump = _dump(tmp_path, "# stage: 2\n# occurrence: 3\n")
    assert cli_trace._stepdump_selectors(dump, 4, 1) == (4, 1)


def test_header_without_selectors_means_every_stage_first_occurrence(
    tmp_path: pathlib.Path,
) -> None:
    dump = _dump(tmp_path, "# stage: all\n")
    assert cli_trace._stepdump_selectors(dump, None, None) == (None, 1)


def test_stage_zero_is_rejected_by_the_parser() -> None:
    parser = cli_trace._build_trace_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["star", "ns_h", "--out", "o", "--stage", "0"])


def test_parser_accepts_stage_and_occurrence() -> None:
    ns = cli_trace._build_trace_parser().parse_args(
        ["star", "ns_h", "--out", "o", "--stage", "2", "--occurrence", "2"]
    )
    assert (ns.stage, ns.occurrence) == (2, 2)


def test_stage_without_compare_is_an_error() -> None:
    with pytest.raises(SystemExit):
        cli_trace.trace_main(["star", "ns_h", "--out", "o", "--stage", "2"])


def test_expected_stars_reads_header_or_falls_back_to_dump_and_inlist(
    tmp_path: pathlib.Path,
) -> None:
    explicit = _dump(tmp_path, "# expected_stars: 2\n")
    assert cli_trace._stepdump_expected_stars(explicit, "star") == 2

    # Older dump lacking `# expected_stars:` infers from the first active RUN.
    legacy_two = tmp_path / "legacy_two.stepdump"
    legacy_two.write_text(
        "# steps_per_star: 3\n"
        "RUN\n"
        "NAMES 1 2 2 0 1 lnd lnT\n"
        "CALL 1 1 0 0 0 1 1\n"
        "NAMES 2 2 2 0 1 lnd lnT\n"
        "CALL 2 1 0 0 0 1 1\n"
        "DONE\n",
        encoding="utf-8",
    )
    assert cli_trace._stepdump_expected_stars(legacy_two, "binary") == 2

    # A second RUN section (such as twin_studies) is ignored for star 2.
    multi_run = tmp_path / "multi_run.stepdump"
    multi_run.write_text(
        "# steps_per_star: 3\n"
        "RUN\n"
        "CALL 1 1 0 0 0 1 1\n"
        "RUN\n"
        "CALL 2 1 0 0 0 1 1\n",
        encoding="utf-8",
    )
    assert cli_trace._stepdump_expected_stars(multi_run, "star") == 1

    # Older binary dump with only star 1 still propagates 2 when
    # `evolve_both_stars = .true.`.
    case_dir = tmp_path / "double_bh"
    case_dir.mkdir()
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
    legacy_one = _dump(tmp_path, "# steps_per_star: 3\n")
    assert (
        cli_trace._stepdump_expected_stars(legacy_one, "binary", case_dir) == 2
    )
    assert cli_trace._stepdump_expected_stars(legacy_one, "star", case_dir) == 1


def test_trace_main_compare_propagates_nstars_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_dir = tmp_path / "fake_case"
    case_dir.mkdir()
    dump = tmp_path / "ref.stepdump"
    dump.write_text(
        "# steps_per_star: 2\n"
        "# expected_stars: 2\n"
        "RUN\n"
        "CALL 1 1 0000000000000000 0000000000000000 0000000000000000 1 1\n"
        "DONE\n",
        encoding="utf-8",
    )
    seen_env: dict[str, str | None] = {}
    out_dir = tmp_path / "out"

    def fake_run(
        suite: str,
        resolved_case: pathlib.Path,
        out_target: pathlib.Path,
        **kwargs: object,
    ) -> _verdict_types.TraceRunOutcome:
        seen_env["NSTARS"] = os.environ.get("SPYRES_STEPDUMP_NSTARS")
        seen_env["STEPS"] = os.environ.get("SPYRES_STEPDUMP_STEPS")
        (out_target / "spyres.stepdump").write_text(
            "# steps_per_star: 2\n"
            "RUN\n"
            "CALL 1 1 0000000000000000 0000000000000000 0000000000000000 1 1\n"
            "DONE\n",
            encoding="utf-8",
        )
        return _verdict_types.TraceRunOutcome(
            suite=suite,
            case=resolved_case.name,
            status="ok",
            termination_code="MaxStepsCap",
            steps=2,
            retries=0,
            wall_time_sec=0.01,
            peak_rss_gb=0.1,
            history_path=None,
            numerics_mode="strict",
        )

    monkeypatch.setattr(harness_runner, "run_traced_case", fake_run)
    monkeypatch.delenv("SPYRES_STEPDUMP_NSTARS", raising=False)
    rc = cli_trace.trace_main(
        [
            "binary",
            str(case_dir),
            "--out",
            str(out_dir),
            "--compare",
            str(dump),
        ]
    )
    assert rc == 0
    assert seen_env == {"NSTARS": "2", "STEPS": "2"}
