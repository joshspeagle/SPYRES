# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the MESA ``testhub.yml`` table and its generator."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from types import ModuleType

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "mesa_reference" / "extract_testhub.py"
HARNESS = REPO / "benchmarks" / "history_harness"


def _load(name: str, path: pathlib.Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


eth = _load("extract_testhub", SCRIPT)


def _block(model: int, steps: int, extras: str = "") -> str:
    """Return one counter block in the layout of test_suite_extras.inc."""
    return (
        f"      runtime_minutes: {1.25:6.2f}\n"
        f"      model_number: {model:12d}\n"
        f"      star_age: {1.0e9:26.16E}\n"
        f"      num_retries: {2:12d}\n"
        f"      log_rel_run_E_err: {-10.5:26.16f}\n"
        f"      steps: {steps:12d}\n"
        f"      retries: {2:12d}\n"
        f"      redos: {0:12d}\n"
        f"      solver_calls_made: {steps + 2:12d}\n"
        f"      solver_calls_failed: {2:12d}\n"
        f"      solver_iterations: {7 * steps:12d}\n" + extras
    )


_EXTRAS = (
    "      extra_testhub_names:\n"
    "            - 'max_c13'\n"
    "      extra_testhub_vals:\n"
    "            -     7.6242786563206974E-02\n"
)


def test_two_inlists_parse_with_counters_and_extras() -> None:
    text = (
        "    - inlist: inlist_a_header\n"
        + _block(100, 100)
        + "    - inlist: inlist_b_header\n"
        + _block(250, 150, _EXTRAS)
    )
    row = eth.case_row(text, "star/x")
    assert row["complete"] is True
    a, b = row["inlists"]
    assert (a["inlist"], a["block"], a["model_number"]) == (
        "inlist_a_header",
        1,
        100,
    )
    assert (b["steps"], b["solver_calls_made"], b["solver_iterations"]) == (
        150,
        152,
        1050,
    )
    assert b["extra_testhub"] == {"max_c13": "7.6242786563206974E-02"}
    assert "runtime_minutes" not in a and "star_age" not in a


def test_repeated_block_under_one_inlist_is_numbered() -> None:
    text = "    - inlist: inlist\n" + _block(80, 80) + _block(80, 160)
    blocks = eth.case_row(text, "astero/x")["inlists"]
    assert [(e["block"], e["steps"]) for e in blocks] == [(1, 80), (2, 160)]


def test_inlist_without_summary_is_incomplete() -> None:
    row = eth.case_row("    - inlist: inlist_colors_header\n", "star/x")
    assert row["complete"] is False
    assert row["inlists"] == [
        {"inlist": "inlist_colors_header", "complete": False, "block": 1}
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("      steps: 3\n", "before the first inlist"),
        ("    - inlist: a\n      hostname: box\n", "unknown field"),
        ("    - inlist: a\n      steps: 3.5\n", "steps = '3.5'"),
        ("    - inlist: a\n      model_number: 3\n", "missing"),
        (
            "    - inlist: a\n"
            + _block(1, 1)
            + "      extra_testhub_names:\n            - 'x'\n",
            "1 extra names, 0 values",
        ),
        ("    - inlist: a\n/some/path\n", "unexpected line"),
    ],
)
def test_malformed_testhub_is_rejected(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        eth.case_row(text, "star/x")


def test_committed_table_matches_committed_testhub_files() -> None:
    assert eth.main(["--check"]) == 0


def test_testhub_model_numbers_match_mesa_stage_steps() -> None:
    """The two records of the same MESA runs agree on end-of-stage models.

    Known differences, each a property of what the files record:
    ``binary/double_bh`` (testhub reports star 1's model number, the stage
    table the binary model number, #693), ``star/twin_studies``
    (testhub keeps the multi-star run's trailing copy block, the stage table
    drops it) and ``star/custom_colors`` (no summary was printed, so testhub
    has no counters and the stage table uses the last history row).
    """
    table = json.loads(
        (HARNESS / "mesa_testhub_26_4_1.json").read_text(encoding="utf-8")
    )["cases"]
    stages = json.loads(
        (HARNESS / "mesa_stage_steps.json").read_text(encoding="utf-8")
    )["cases"]
    differ = {
        label
        for label, row in table.items()
        if [e["model_number"] for e in row["inlists"] if e["complete"]]
        != stages[label]["stage_steps"]
    }
    assert differ == {
        "binary/double_bh",
        "star/twin_studies",
        "star/custom_colors",
    }
    assert len(table) == 106


def test_committed_testhub_files_carry_no_machine_paths() -> None:
    files = sorted((HARNESS / "reference_histories").glob("*/*.testhub.yml"))
    assert len(files) == 106
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "/" not in text, path.name
