# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the frozen-engine timing harness (``I0.4``, ``#2214``).

The engine is the stand-in ``tests/fixtures/lab_timing/fake_engine.py``,
which sleeps, allocates and writes a fake ``LOGS/history.data``, so these
tests need neither the compiled extension nor a real case. The load probe
is replaced by fixed snapshots.
"""

from __future__ import annotations

import json
import os
import pathlib
import shlex
import sys
from typing import Any

import pytest

from spyres.lab import ledger as lg
from spyres.lab.timing import cli, harness, measure, outputs
from spyres.lab.timing.load import (
    LoadLimits,
    LoadSnapshot,
    ProcessLoad,
    assess,
    probe_load,
)

_FAKE = (
    pathlib.Path(__file__).resolve().parents[1]
    / "fixtures"
    / "lab_timing"
    / "fake_engine.py"
)
_ENGINE = f"{shlex.quote(sys.executable)} {shlex.quote(str(_FAKE))}"


def _snapshot(
    other: float = 0.0, load1: float = 0.5, mem_mib: float = 20_000.0
) -> LoadSnapshot:
    heavy = (ProcessLoad(4242, "experiment", other),) if other else ()
    return LoadSnapshot(
        loadavg=(load1, load1, load1),
        cpu_count=16,
        mem_available_mib=mem_mib,
        other_cpu_cores=other,
        heavy=heavy,
        sample_s=1.0,
    )


def _quiet() -> LoadSnapshot:
    return _snapshot()


def _busy() -> LoadSnapshot:
    return _snapshot(other=6.0, load1=12.0)


def _run(
    tmp_path: pathlib.Path, *extra: str, probe: Any = _quiet
) -> tuple[int, dict[str, Any], lg.Ledger]:
    ledger = tmp_path / "ledger.jsonl"
    record = tmp_path / "record.json"
    argv = [
        "star",
        "timing",
        "--out-root",
        str(tmp_path / "runs"),
        "--engine-cmd",
        _ENGINE,
        "--ledger",
        str(ledger),
        "--json-out",
        str(record),
        "--md-out",
        str(tmp_path / "record.md"),
        *extra,
    ]
    code = cli.main(argv, probe=probe)
    return code, json.loads(record.read_text()), lg.Ledger(ledger)


def test_three_repeats_write_a_start_and_end_row_each_and_valid_ledger(
    tmp_path: pathlib.Path,
) -> None:
    code, record, ledger = _run(tmp_path, "--kind", "micro")
    assert code == 0
    rows = [r for _, r in lg.parse_lines(ledger.read_text())]
    assert [r["kind"] for r in rows if isinstance(r, dict)] == [
        "registration",
        *["run_started", "run_finished"] * 3,
    ]
    summary = ledger.summary()
    assert not summary.problems
    (exp,) = summary.experiments
    assert (exp.experiment, exp.started, exp.finished) == (
        harness.EXPERIMENT,
        3,
        3,
    )
    (series,) = record["series"]
    assert len(series["runs"]) == 3
    for repeat, run in enumerate(series["runs"]):
        m = run["metrics"]
        assert m["repeat"] == repeat and m["threads"] == 1
        assert m["wall_s"] >= 0.15
        assert m["user_s"] > 0.0
        # The fake engine writes and holds 40 MiB.
        assert m["peak_rss_kib"] >= 40 * 1024
        # Five history rows: zones 101..105, iterations 3..7, one retry.
        assert run["cost"] == {
            "steps": 5,
            "retries": 1,
            "iterations": 25,
            "zone_iterations": 101 * 3 + 102 * 4 + 103 * 5 + 104 * 6 + 105 * 7,
        }
        assert m["timers"] == {
            "total": 1.5,
            "net": 1.0,
            "eos": 0.4,
            "mlt": 0.1,
        }
        assert m["show_times"][0]["counts"]["basic.net species"] == 8
        assert m["run_summaries"] == [
            {"minutes": 0.01, "retries": 1, "steps": 5}
        ]
        assert m["load"]["other_cpu_cores"] == 0.0
        assert m["busy_reasons"] == []
    walls = [r["metrics"]["wall_s"] for r in series["runs"]]
    s = harness.Spread.of(walls)
    assert s is not None
    assert series["spread"]["wall_s"]["mean"] == s.mean
    assert series["spread"]["wall_s"]["cv"] == s.cv
    assert series["repeatable"] == (s.cv is not None and s.cv < 0.05)
    assert "Frozen-engine timing" in (tmp_path / "record.md").read_text()


def test_spread_uses_the_sample_standard_deviation() -> None:
    s = harness.Spread.of([1.0, 2.0, 3.0])
    assert s == harness.Spread(n=3, mean=2.0, sd=1.0, cv=0.5)
    one = harness.Spread.of([4.0])
    assert one is not None and (one.sd, one.cv) == (None, None)
    assert harness.Spread.of([]) is None
    zero = harness.Spread.of([0.0, 0.0])
    assert zero is not None and zero.cv is None


def test_every_thread_variable_is_pinned_for_each_series(
    tmp_path: pathlib.Path,
) -> None:
    code, record, _ = _run(tmp_path, "--threads", "1", "4", "--repeats", "1")
    assert code == 0
    assert [s["threads"] for s in record["series"]] == [1, 4]
    for s in record["series"]:
        (run,) = s["runs"]
        env = json.loads(
            (pathlib.Path(run["out_dir"]) / "env.json").read_text()
        )
        assert env["threads"] == {
            v: str(s["threads"]) for v in measure.THREAD_VARS
        }
        assert (
            run["metrics"]["show_times"][0]["counts"]["threads"] == s["threads"]
        )


def test_thread_counts_other_than_one_and_four_are_refused(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path, "--threads", "8")
    assert exc.value.code == 2


def test_a_busy_machine_is_refused_before_any_run_and_the_load_recorded(
    tmp_path: pathlib.Path,
) -> None:
    code, record, ledger = _run(tmp_path, probe=_busy)
    assert code == cli.EXIT_REFUSED
    (series,) = record["series"]
    assert series["refused"] and series["runs"] == []
    refusal = series["refusal"]
    assert refusal["load"]["other_cpu_cores"] == 6.0
    assert any("experiment[4242]" in r for r in refusal["busy_reasons"])
    assert any("load average" in r for r in refusal["busy_reasons"])
    rows = [r for _, r in lg.parse_lines(ledger.read_text())]
    assert [r["kind"] for r in rows if isinstance(r, dict)] == ["registration"]
    assert len(rows) == 1


def test_allow_busy_times_anyway_and_records_the_reasons(
    tmp_path: pathlib.Path,
) -> None:
    code, record, _ = _run(
        tmp_path, "--repeats", "1", "--allow-busy", probe=_busy
    )
    assert code == 0
    (run,) = record["series"][0]["runs"]
    assert run["metrics"]["busy_reasons"]
    assert run["metrics"]["load"]["loadavg"][0] == 12.0


def test_assess_names_each_threshold_exceeded() -> None:
    limits = LoadLimits()
    assert assess(_snapshot(), limits) == []
    reasons = assess(_snapshot(other=2.0, load1=9.0, mem_mib=1024.0), limits)
    assert len(reasons) == 3
    assert "available memory 1.0 GiB" in reasons[2]


def test_probe_load_reads_proc_and_leaves_itself_out() -> None:
    snap = probe_load(0.05)
    assert snap.cpu_count >= 1
    assert snap.sample_s >= 0.05
    assert all(p.pid != os.getpid() for p in snap.heavy)


def test_failed_and_timed_out_runs_are_closed_with_their_status(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_EXIT", "3")
    code, record, ledger = _run(tmp_path, "--repeats", "1")
    assert code == 1
    assert record["series"][0]["runs"][0]["exit_status"] == "failed"
    assert record["series"][0]["runs"][0]["metrics"]["exit_code"] == 3

    monkeypatch.setenv("FAKE_EXIT", "0")
    monkeypatch.setenv("FAKE_SLEEP_S", "30")
    t = tmp_path / "t"
    t.mkdir()
    code, record, ledger = _run(t, "--repeats", "1", "--timeout-sec", "0.5")
    assert code == 1
    (run,) = record["series"][0]["runs"]
    assert run["exit_status"] == "timeout"
    assert run["metrics"]["wall_s"] < 10.0
    finished = [
        r
        for _, r in lg.parse_lines(ledger.read_text())
        if isinstance(r, dict) and r["kind"] == "run_finished"
    ]
    assert [r["exit_status"] for r in finished] == ["timeout"]


def test_an_engine_that_cannot_start_leaves_no_run_without_a_result(
    tmp_path: pathlib.Path,
) -> None:
    ledger = tmp_path / "ledger.jsonl"
    code = cli.main(
        [
            "star",
            "timing",
            "--out-root",
            str(tmp_path / "runs"),
            "--engine-cmd",
            str(tmp_path / "no-such-engine"),
            "--ledger",
            str(ledger),
        ],
        probe=_quiet,
    )
    assert code == 1
    (exp,) = lg.Ledger(ledger).summary().experiments
    assert (exp.started, exp.finished) == (1, 1)


def test_the_engine_command_comes_from_the_option_then_the_environment() -> (
    None
):
    env = {harness.ENGINE_CMD_ENV: "python -m spyres trace"}
    assert harness.resolve_engine_cmd("x y", env) == ["x", "y"]
    assert harness.resolve_engine_cmd(None, env) == [
        "python",
        "-m",
        "spyres",
        "trace",
    ]
    assert harness.resolve_engine_cmd(None, {}) == ["spyres", "trace"]
    with pytest.raises(ValueError):
        harness.resolve_engine_cmd(" ", {})


def test_window_options_and_extra_arguments_reach_the_engine(
    tmp_path: pathlib.Path,
) -> None:
    code, record, _ = _run(
        tmp_path,
        "--kind",
        "long",
        "--max-steps",
        "2",
        "--",
        "--rates-cache",
        "cold",
    )
    assert code == 0
    (run,) = record["series"][0]["runs"]
    env = json.loads((pathlib.Path(run["out_dir"]) / "env.json").read_text())
    assert env["argv"][2:] == [
        "--out",
        run["out_dir"],
        "--numerics-mode",
        "strict",
        "--max-steps",
        "2",
        "--rates-cache",
        "cold",
    ]
    assert run["cost"]["steps"] == 2


def test_profile_wraps_the_run_in_samply_and_records_the_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_samply = bin_dir / "samply"
    fake_samply.write_text(
        '#!/bin/sh\nwhile [ "$1" != "--" ]; do shift; done\nshift\nexec "$@"\n'
    )
    fake_samply.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    code, record, _ = _run(tmp_path, "--repeats", "1", "--profile")
    assert code == 0
    (run,) = record["series"][0]["runs"]
    cmd = run["metrics"]["profile_command"]
    assert cmd.startswith("samply record --save-only -o ")
    assert "profile.json.gz -- " in cmd


def test_a_different_registration_of_the_experiment_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    ledger = lg.Ledger(tmp_path / "l.jsonl")
    request = harness.registration_request()
    request["metrics"] = request["metrics"][:1]
    ledger.register(request)
    with pytest.raises(lg.LedgerError):
        harness.ensure_registered(ledger)


def test_show_times_and_summary_parsing_handles_several_stages() -> None:
    table = (
        f"{'nz':>50}{863:>18}\n"
        f"{'total_num_solver_iterations':>50}{354:>18}\n"
        f"{'threads':>50}{4:>18}\n\n"
        f"{'total':>50}{11.49:9.3f}{1.0:9.3f}\n\n"
        f"{'net':>50}{4.562:9.3f}{0.397:9.3f}\n"
        f"{'matrix':>50}{'*' * 9}{'*' * 9}\n"
        f"{'runtime (minutes), retries, steps':>50}{0.2:12.2f}{0:10d}"
        f"{50:10d}\n"
    )
    tables = outputs.parse_show_times(table + table)
    assert len(tables) == 2
    assert tables[0]["counts"]["nz"] == 863
    assert tables[0]["seconds"] == {"total": 11.49, "net": 4.562}
    assert outputs.sum_show_times(tables) == {"total": 22.98, "net": 9.124}
    assert (
        outputs.parse_run_summaries(table + table)
        == [{"minutes": 0.2, "retries": 0, "steps": 50}] * 2
    )


def test_histories_skip_stage_snapshots_and_put_logs_first(
    tmp_path: pathlib.Path,
) -> None:
    for rel in (
        "LOGS/history.data",
        "binary_history.data",
        "stage_logs/part1/LOGS/history.data",
        "LOGS1/history.data",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    found = [
        p.relative_to(tmp_path).as_posix()
        for p in outputs.find_histories(tmp_path)
    ]
    assert found == [
        "LOGS/history.data",
        "binary_history.data",
        "LOGS1/history.data",
    ]


def test_peak_rss_is_the_exact_rusage_peak_when_it_exceeds_the_launcher(
    tmp_path: pathlib.Path,
) -> None:
    # 256 MiB written by the child: above this test process's own peak, so
    # ru_maxrss is the child's own peak and is used as is.
    code = "b = b'\\x01' * (256 << 20); import time; time.sleep(0.2)"
    m = measure.run_measured(
        [sys.executable, "-c", code],
        env=measure.pinned_env(1),
        cwd=tmp_path,
        stdout_path=tmp_path / "out.txt",
        stderr_path=tmp_path / "err.txt",
    )
    assert m.exit_status == "ok"
    assert m.launcher_peak_rss_kib is not None
    if m.launcher_peak_rss_kib < 256 * 1024:
        assert m.peak_rss_source == "rusage"
        assert m.peak_rss_kib == m.rusage_maxrss_kib >= 256 * 1024
    assert m.tree_peak_rss_kib is not None
    assert m.tree_peak_rss_kib >= 256 * 1024


def test_a_small_child_reports_its_sampled_peak_not_the_launchers(
    tmp_path: pathlib.Path,
) -> None:
    m = measure.run_measured(
        [sys.executable, "-c", "import time; time.sleep(0.3)"],
        env=measure.pinned_env(1),
        cwd=tmp_path,
        stdout_path=tmp_path / "out.txt",
        stderr_path=tmp_path / "err.txt",
    )
    assert m.launcher_peak_rss_kib is not None
    if m.rusage_maxrss_kib <= m.launcher_peak_rss_kib:
        assert m.peak_rss_source == "sampled"
        assert 0 < m.peak_rss_kib <= m.rusage_maxrss_kib


def test_pinned_env_refuses_a_non_positive_thread_count() -> None:
    with pytest.raises(ValueError):
        measure.pinned_env(0)
