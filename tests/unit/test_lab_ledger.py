# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the Python experiment-ledger writer and reader (``#2212``).

The two files under ``tests/fixtures/lab_ledger/`` hold the same scenario
written by the Rust writer (``spyres-next-lab``) and by this module. They
are regression snapshots of our own writers, not upstream references. The
Rust tests build the same rows (``crates/spyres-next-lab/tests/ledger.rs``),
so each side checks that it reads the other's file identically without
building the other.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from spyres.lab import ledger as lg

_FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures"
_RUST_FIXTURE = _FIXTURES / "lab_ledger" / "rust_written.jsonl"
_PYTHON_FIXTURE = _FIXTURES / "lab_ledger" / "python_written.jsonl"


def _fixture_rows(writer: str) -> list[dict[str, Any]]:
    """Build the fixture scenario with fixed times and run ids."""
    request: dict[str, Any] = {
        "experiment": "fixture-solver",
        "hypothesis": (
            'Block solver B needs fewer "factorizations" than A\n'
            "(\u0394t fixed, \u2264 5 % slower)"
        ),
        "arms": [
            {"name": "A", "description": "baseline solver"},
            {"name": "B", "description": "reordered solver\tv2"},
        ],
        "metrics": [
            {
                "name": "wall_s",
                "description": "wall-clock seconds, lower is better",
            },
            {
                "name": "factorizations",
                "description": "linear factorizations, lower is better",
            },
        ],
        "kill_criterion": "stop if B is slower on 2 of 3 windows",
        "author": "lab-fixture",
    }
    reg = lg.make_registration(
        request, registered_at="2026-12-24T10:00:00.000000Z", writer=writer
    )
    recipe = {
        "solver": "A",
        "zones": 800,
        "tolerances": [
            0.1,
            1e-05,
            0.0001,
            1e16,
            1.5e300,
            -0.0,
            123456789.125,
            9999999999999998.0,
        ],
        "flags": {"chord": False, "note": None},
    }
    commit = "ae91a95ca0000000000000000000000000000000"

    def start(exp: str, h: str, run: str, arm: str, at: str) -> dict[str, Any]:
        return lg.make_run_start(
            exp,
            h,
            arm,
            recipe,
            run=run,
            started_at=at,
            git_commit=commit,
            writer=writer,
        )

    a = start(
        "fixture-solver",
        reg["hash"],
        "run-a",
        "A",
        "2026-12-24T10:05:00.000000Z",
    )
    b = start(
        "fixture-solver",
        reg["hash"],
        "run-b",
        "B",
        "2026-12-24T10:06:00.000000Z",
    )
    end = lg.make_run_end(
        a,
        "ok",
        {"wall_s": 12.5, "factorizations": 40},
        cost={
            "steps": 10,
            "tries": 12,
            "iterations": 40,
            "zone_iterations": 32000,
            "jacobians": 40,
            "factorizations": 40,
            "solves": 40,
        },
        finished_at="2026-12-24T10:07:30.250000Z",
        writer=writer,
    )
    late = lg.make_registration(
        {**request, "experiment": "fixture-late"},
        registered_at="2026-12-24T09:00:00.000000Z",
        writer=writer,
    )
    late_run = start(
        "fixture-late",
        late["hash"],
        "run-late",
        "A",
        "2026-12-24T10:08:00.000000Z",
    )
    return [reg, a, b, end, late_run, late]


def _text(rows: list[dict[str, Any]]) -> str:
    return "".join(lg.canonical_json(r) + "\n" for r in rows)


def _check_fixture_summary(text: str) -> None:
    s = lg.summarize(text)
    assert s.rows == 6
    assert s.experiments == (
        lg.ExperimentSummary("fixture-solver", True, 2, 1, 1, 0),
        lg.ExperimentSummary("fixture-late", True, 0, 0, 0, 1),
    )
    assert s.problems == (
        lg.Problem(
            5, "registration comes after the run start (late registration)"
        ),
    )


def test_python_writer_reproduces_the_python_fixture_byte_for_byte() -> None:
    text = _PYTHON_FIXTURE.read_text(encoding="utf-8")
    assert _text(_fixture_rows("spyres.lab.ledger")) == text
    _check_fixture_summary(text)


def test_rust_fixture_reads_identically_to_the_python_rows() -> None:
    text = _RUST_FIXTURE.read_text(encoding="utf-8")
    _check_fixture_summary(text)
    rust_rows = [lg.parse_row(line) for line in text.splitlines()]
    assert rust_rows == _fixture_rows("spyres-next-lab")
    for line, row in zip(text.splitlines(), rust_rows, strict=True):
        assert lg.canonical_json(row) == line


def test_registration_hash_is_sha256_of_the_canonical_hashed_fields() -> None:
    reg = _fixture_rows("t")[0]
    assert reg["hash"] == (
        "989788844a4198690b3cb43f42eb65317fc11a5f65f2f665765c337cac12f26c"
    )
    assert lg.registration_hash({**reg, "writer": "other"}) == reg["hash"]


def _request(experiment: str) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "hypothesis": "Chord Newton halves Jacobian assemblies",
        "arms": [
            {"name": "baseline", "description": "full Newton"},
            {"name": "chord", "description": "chord Newton"},
        ],
        "metrics": [
            {"name": "wall_s", "description": "seconds, lower is better"},
        ],
        "kill_criterion": "stop if steps grow by more than 5 percent",
        "author": "lab-tests",
    }


def test_dry_run_counts_two_started_one_finished_one_without_result(
    tmp_path: pathlib.Path,
) -> None:
    ledger = lg.Ledger(tmp_path / "ledger.jsonl")
    h = ledger.register(_request("demo-chord"))
    a = lg.make_run_start("demo-chord", h, "baseline", {"zones": 800})
    b = lg.make_run_start("demo-chord", h, "chord", {"zones": 800})
    assert a["run"] != b["run"]
    ledger.start_run(a)
    ledger.start_run(b)
    ledger.finish_run(lg.make_run_end(a, "ok", {"wall_s": 1.25}))
    s = ledger.summary()
    assert s.problems == ()
    assert s.experiments == (
        lg.ExperimentSummary("demo-chord", True, 2, 1, 1, 0),
    )
    with pytest.raises(lg.LedgerError, match="already registered"):
        ledger.register(_request("demo-chord"))


def test_run_before_its_registration_is_invalid_as_late_registration(
    tmp_path: pathlib.Path,
) -> None:
    at = "2026-12-24T10:00:00.000000Z"
    reg = lg.make_registration(_request("late-exp"), registered_at=at)
    ledger = lg.Ledger(tmp_path / "ledger.jsonl")
    ledger.start_run(
        lg.make_run_start(
            "late-exp",
            reg["hash"],
            "baseline",
            None,
            started_at="2026-12-24T11:00:00.000000Z",
        )
    )
    ledger.register(_request("late-exp"), registered_at=at)
    s = ledger.summary()
    assert s.experiments == (
        lg.ExperimentSummary("late-exp", True, 0, 0, 0, 1),
    )
    assert len(s.problems) == 1
    assert "late registration" in s.problems[0].message


def test_tampered_registration_and_unregistered_metric_are_rejected() -> None:
    at = "2026-12-24T10:00:00.000000Z"
    reg = lg.make_registration(_request("tamper"), registered_at=at)
    edited = {**reg, "kill_criterion": "stop if steps grow by 50 percent"}
    start = lg.make_run_start(
        "tamper",
        reg["hash"],
        "baseline",
        None,
        run="run-1",
        started_at="2026-12-24T11:00:00.000000Z",
        git_commit="abc",
    )
    s = lg.summarize(_text([edited, start]))
    assert s.experiments[0].registered is False
    assert [p.line for p in s.problems] == [1, 2]

    end = lg.make_run_end(
        start,
        "ok",
        {"made_up": 1},
        finished_at="2026-12-24T12:00:00.000000Z",
    )
    s = lg.summarize(_text([reg, start, end]))
    assert s.problems == (lg.Problem(3, "unregistered metric `made_up`"),)
    assert s.experiments[0].invalid == 1


@pytest.mark.parametrize(
    "bad",
    [
        '{"a":1,"a":2}',
        "1e400",
        "9223372036854775808",
        '"\\ud800"',
        "NaN",
        "01",
        "[1,]",
    ],
)
def test_loads_rejects_values_outside_the_canonical_subset(bad: str) -> None:
    with pytest.raises(lg.LedgerError):
        lg.loads(bad)


def test_malformed_rows_are_reported_with_line_numbers() -> None:
    good = _text(_fixture_rows("t")).splitlines()[:2]
    lines = [
        *good,
        "{not json",
        '{"schema":"spyres-exp-ledger/1","kind":"run_started","writer":"t"}',
    ]
    s = lg.summarize("\n".join(lines) + "\n")
    assert [p.line for p in s.problems] == [3, 4]
    assert all(p.message.startswith("malformed row") for p in s.problems)


def test_timestamps_have_the_fixed_ledger_shape() -> None:
    assert lg.is_timestamp(lg.utc_now())
    assert not lg.is_timestamp("2026-12-24T10:00:00Z")
    assert not lg.is_timestamp("2026-13-24T10:00:00.000000Z")
    # A full-width digit is not an ASCII digit.
    assert not lg.is_timestamp("\uff12026-12-24T10:00:00.000000Z")
