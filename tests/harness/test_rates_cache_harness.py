# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and CLI tests for ``--rates-cache`` and ``star_prewarm_rate_tables``
wiring (#1656).
"""

from __future__ import annotations

import pathlib

import pytest

from spyres import _rust
from spyres.testing.harness import harness_runner
from spyres.testing.harness.cli import trace as cli_trace


def test_prewarm_rates_cache_and_rates_cache_env_report_warm_then_cold(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``_prewarm_rates_cache`` writes ``which = 1`` tables once and
    reports ``warm`` cleanly on a pre-populated directory.
    """
    derived_dir = tmp_path / "derived"
    case_dir = tmp_path / "case"
    case_dir.mkdir(parents=True)
    (case_dir / "inlist").write_text(
        "&star_job\n"
        "  change_net = .true.\n"
        "  new_net_name = 'approx21_cr60_plus_co56.net'\n"
        "/\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SPYRES_CACHE_DIR", str(derived_dir))
    monkeypatch.delenv("SPYRES_DISABLE_RUNTIME_CACHE", raising=False)

    first_state = harness_runner._prewarm_rates_cache(
        case_dir, tmp_path / "prewarm1.jsonl"
    )
    assert first_state.startswith("warm after pre-warm, ")
    assert first_state.endswith(" created")
    assert any(derived_dir.rglob("r_c12_pg_n13_1.bin"))

    second_state = harness_runner._prewarm_rates_cache(
        case_dir, tmp_path / "prewarm2.jsonl"
    )
    assert second_state == "warm"

    with harness_runner._rates_cache_env(
        tmp_path / "cold_cache", tmp_path / "cold.jsonl"
    ):
        created = _rust.star_prewarm_rate_tables(
            ["approx21_cr60_plus_co56.net"], str(case_dir)
        )
        assert created > 0
        assert (tmp_path / "cold_cache" / "r_c12_pg_n13_1.bin").is_file()


def test_trace_cli_parses_and_validates_rates_cache_flag(
    tmp_path: pathlib.Path,
) -> None:
    """Verify ``spyres trace`` accepts ``--rates-cache warm|cold`` and rejects
    invalid values.
    """
    parser = cli_trace._build_trace_parser()
    out_dir = str(tmp_path / "trace_out")
    warm_ns = parser.parse_args(["star", "twin_studies", "--out", out_dir])
    assert warm_ns.rates_cache == "warm"
    cold_ns = parser.parse_args(
        ["star", "twin_studies", "--out", out_dir, "--rates-cache", "cold"]
    )
    assert cold_ns.rates_cache == "cold"

    with pytest.raises(ValueError, match="rates_cache must be warm or cold"):
        harness_runner.run_traced_case(
            "star",
            tmp_path,
            tmp_path / "out",
            rates_cache="bogus",
        )
