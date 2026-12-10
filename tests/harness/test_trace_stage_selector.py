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
    explicit = tmp_path / "explicit_two.stepdump"
    explicit.write_text("# expected_stars: 2\nRUN\n", encoding="utf-8")
    assert cli_trace._stepdump_expected_stars(explicit, "star") == 2

    # Present but malformed expected_stars headers must raise instead of falling
    # back.
    for bad in ("0", "-1", "17", "abc", ""):
        bad_dump = tmp_path / f"bad_{abs(hash(bad))}.stepdump"
        bad_dump.write_text(
            f"# expected_stars: {bad}\n"
            "RUN\nCALL 1 1 0 0 0 1 1\nCALL 2 1 0 0 0 1 1\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="expected_stars"):
            cli_trace._stepdump_expected_stars(bad_dump, "binary")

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

    # Records in a later RUN section (a second ./rn stage) do not inflate the
    # first active RUN's star count; star multi-star cases such as
    # twin_studies evolve both stars in one RUN section.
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
    # `evolve_both_stars` is true (using any Fortran logical spelling).
    case_dir = tmp_path / "double_bh"
    case_dir.mkdir()
    (case_dir / "inlist").write_text(
        "&binary_job\n"
        "  read_extra_binary_job_inlist(1) = t\n"
        "  extra_binary_job_inlist_name(1) = 'inlist_project'\n"
        "/\n",
        encoding="utf-8",
    )
    (case_dir / "inlist_project").write_text(
        "&binary_job\n  evolve_both_stars = .t.\n/\n",
        encoding="utf-8",
    )
    legacy_one = tmp_path / "legacy_one.stepdump"
    legacy_one.write_text("# steps_per_star: 3\nRUN\n", encoding="utf-8")
    assert (
        cli_trace._stepdump_expected_stars(legacy_one, "binary", case_dir) == 2
    )
    assert cli_trace._stepdump_expected_stars(legacy_one, "star", case_dir) == 1

    # Present `# expected_stars:` disagreeing with inlists must raise.
    one_hdr = tmp_path / "one_hdr.stepdump"
    one_hdr.write_text("# expected_stars: 1\nRUN\n", encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        cli_trace._stepdump_expected_stars(one_hdr, "binary", case_dir)
    with pytest.raises(ValueError, match="disagrees"):
        cli_trace._stepdump_expected_stars(explicit, "star", case_dir)

    # Star multi-star case (twin_studies) infers 2 from inlist_multi_stars_job.
    twin_dir = tmp_path / "twin_studies"
    twin_dir.mkdir()
    (twin_dir / "inlist_multi_stars_job").write_text(
        "&multi_stars_job\n  num_stars = 2\n/\n",
        encoding="utf-8",
    )
    assert cli_trace._stepdump_expected_stars(legacy_two, "star", twin_dir) == 2
    assert cli_trace._stepdump_expected_stars(explicit, "star", twin_dir) == 2
    with pytest.raises(ValueError, match="disagrees"):
        cli_trace._stepdump_expected_stars(one_hdr, "star", twin_dir)


def test_trace_main_compare_propagates_nstars_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_dir = tmp_path / "fake_case"
    case_dir.mkdir()
    (case_dir / "inlist_project").write_text(
        "&binary_job\n  evolve_both_stars = .true.\n/\n",
        encoding="utf-8",
    )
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


_CALL = "CALL 1 1 0000000000000000 0000000000000000 0000000000000000 1 1\n"


def test_first_recorded_stage_is_the_first_run_section_with_records(
    tmp_path: pathlib.Path,
) -> None:
    second = _dump(tmp_path, "# stage: all\n")
    second.write_text(
        "# stage: all\nRUN\nRUN\n" + _CALL + "DONE\n", encoding="utf-8"
    )
    assert cli_trace._first_recorded_stage(second) == 2
    empty = tmp_path / "empty.stepdump"
    empty.write_text("# stage: all\nRUN\n", encoding="utf-8")
    assert cli_trace._first_recorded_stage(empty) == 1


@pytest.mark.parametrize(
    ("sections", "dumped_stage"),
    [("RUN\n" + _CALL, 1), ("RUN\nRUN\n" + _CALL, 2)],
)
def test_start_of_run_window_caps_only_the_dumped_stage_of_two_stage_case(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    sections: str,
    dumped_stage: int,
) -> None:
    """A two-stage case: earlier stages run to their end (#608).

    The fake run applies ``max_steps`` to every stage, as the runner does,
    and stops a stage after the window only when it is the selected one.
    Stage 1 ends on its own after 10 models; the window is 3 models.
    """
    case_dir = tmp_path / "two_stage"
    case_dir.mkdir()
    (case_dir / "inlist").write_text("&star_job\n/\n", encoding="utf-8")
    dump = tmp_path / "ref.stepdump"
    dump.write_text(
        "# steps_per_star: 3\n# expected_stars: 1\n"
        "# first_model: first of the run\n# stage: all\n" + sections + "DONE\n",
        encoding="utf-8",
    )
    stage_lengths = (10, 10)
    steps_run: list[int] = []
    seen: dict[str, object] = {}

    def fake_run(
        suite: str,
        resolved_case: pathlib.Path,
        out_target: pathlib.Path,
        **kwargs: object,
    ) -> _verdict_types.TraceRunOutcome:
        cap = kwargs.get("max_steps")
        selected = int(os.environ.get("SPYRES_STEPDUMP_STAGE", "0"))
        seen["max_steps"] = cap
        seen["stage"] = selected
        for number, length in enumerate(stage_lengths, start=1):
            run = length if cap is None else min(length, int(str(cap)))
            if number == selected:
                run = min(run, 3)
            steps_run.append(run)
            if number == selected:
                break
        (out_target / "spyres.stepdump").write_text(
            "# steps_per_star: 3\n" + sections + "DONE\n", encoding="utf-8"
        )
        return _verdict_types.TraceRunOutcome(
            suite=suite,
            case=resolved_case.name,
            status="ok",
            termination_code="StepdumpWindowDone",
            steps=sum(steps_run),
            retries=0,
            wall_time_sec=0.01,
            peak_rss_gb=0.1,
            history_path=None,
            numerics_mode="strict",
        )

    monkeypatch.setattr(harness_runner, "run_traced_case", fake_run)
    monkeypatch.delenv("SPYRES_STEPDUMP_STAGE", raising=False)
    rc = cli_trace.trace_main(
        [
            "star",
            str(case_dir),
            "--out",
            str(tmp_path / "out"),
            "--compare",
            str(dump),
        ]
    )
    assert rc == 0
    assert seen == {"max_steps": None, "stage": dumped_stage}
    expected = [stage_lengths[0]] * (dumped_stage - 1) + [3]
    assert steps_run == expected


def test_start_of_run_window_of_binary_case_keeps_the_window_cap(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Binary runners mark no stages, so the window length bounds the run."""
    case_dir = tmp_path / "one_stage_binary"
    case_dir.mkdir()
    (case_dir / "inlist").write_text("&binary_job\n/\n", encoding="utf-8")
    dump = tmp_path / "ref.stepdump"
    dump.write_text(
        "# steps_per_star: 3\n# expected_stars: 1\n# stage: all\nRUN\n"
        + _CALL
        + "DONE\n",
        encoding="utf-8",
    )
    seen: dict[str, object] = {}

    def fake_run(
        suite: str,
        resolved_case: pathlib.Path,
        out_target: pathlib.Path,
        **kwargs: object,
    ) -> _verdict_types.TraceRunOutcome:
        seen["max_steps"] = kwargs.get("max_steps")
        seen["stage"] = os.environ.get("SPYRES_STEPDUMP_STAGE")
        (out_target / "spyres.stepdump").write_text(
            "# steps_per_star: 3\nRUN\n" + _CALL + "DONE\n", encoding="utf-8"
        )
        return _verdict_types.TraceRunOutcome(
            suite=suite,
            case=resolved_case.name,
            status="ok",
            termination_code="MaxStepsCap",
            steps=3,
            retries=0,
            wall_time_sec=0.01,
            peak_rss_gb=0.1,
            history_path=None,
            numerics_mode="strict",
        )

    monkeypatch.setattr(harness_runner, "run_traced_case", fake_run)
    monkeypatch.delenv("SPYRES_STEPDUMP_STAGE", raising=False)
    rc = cli_trace.trace_main(
        [
            "binary",
            str(case_dir),
            "--out",
            str(tmp_path / "out"),
            "--compare",
            str(dump),
        ]
    )
    assert rc == 0
    assert seen == {"max_steps": 3, "stage": None}
