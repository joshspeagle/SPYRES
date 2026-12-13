# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and CLI tests for ``--rates-cache`` and ``star_prewarm_rate_tables``
wiring (#1656).
"""

from __future__ import annotations

import os
import pathlib

import pytest

from spyres import _rust
from spyres.testing.harness import _verdict_types, harness_runner
from spyres.testing.harness.cli import trace as cli_trace


def test_prewarm_rates_cache_and_rates_cache_env_report_warm_then_cold(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``_prewarm_rates_cache`` writes ``which = 1`` tables into a
    scoped directory without touching ``SPYRES_CACHE_DIR``, and that
    ``run_traced_case`` pins an isolated scoped cache with no retry.
    """
    derived_dir = tmp_path / "derived"
    scoped_dir = tmp_path / "scoped_warm"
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
    monkeypatch.delenv("SPYRES_RATES_CACHE", raising=False)
    monkeypatch.delenv("SPYRES_RATES_CACHE_SEED", raising=False)
    monkeypatch.delenv("SPYRES_DISABLE_RUNTIME_CACHE", raising=False)

    first_state = harness_runner._prewarm_rates_cache(
        case_dir, tmp_path / "prewarm1.jsonl", scoped_dir
    )
    assert first_state.startswith("warm after pre-warm, ")
    assert first_state.endswith(" created")
    assert (scoped_dir / "r_c12_pg_n13_1.bin").is_file()
    assert not derived_dir.exists()

    second_state = harness_runner._prewarm_rates_cache(
        case_dir, tmp_path / "prewarm2.jsonl", scoped_dir
    )
    assert second_state == "warm"

    seed_copy = tmp_path / "seeded_warm"
    seeded_state = harness_runner._prewarm_rates_cache(
        case_dir, tmp_path / "prewarm3.jsonl", seed_copy, seed_dir=scoped_dir
    )
    assert seeded_state == "warm"
    assert (seed_copy / "r_c12_pg_n13_1.bin").is_file()

    # Persisted user cache is never adopted as a seed even when set in env.
    persisted = _rust.star_rates_cache_dir()
    assert persisted is not None
    persisted_path = pathlib.Path(persisted)
    persisted_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SPYRES_RATES_CACHE", str(persisted_path))
    assert harness_runner._resolve_warm_seed_dir() is None

    with harness_runner._rates_cache_env(
        tmp_path / "cold_cache", tmp_path / "cold.jsonl"
    ):
        created = _rust.star_prewarm_rate_tables(
            ["approx21_cr60_plus_co56.net"], str(case_dir)
        )
        assert created > 0
        assert (tmp_path / "cold_cache" / "r_c12_pg_n13_1.bin").is_file()


def test_run_traced_case_reproduces_manifest_state_without_repeat(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``run_traced_case`` always uses a scoped ``SPYRES_RATES_CACHE``
    directory and does not repeat the run when runtime tables are created.
    """
    derived_dir = tmp_path / "derived"
    monkeypatch.setenv("SPYRES_CACHE_DIR", str(derived_dir))
    monkeypatch.delenv("SPYRES_RATES_CACHE", raising=False)
    case_dir = tmp_path / "case"
    case_dir.mkdir(parents=True)
    (case_dir / "inlist").write_text("&star_job\n/\n", encoding="utf-8")

    calls: list[str] = []

    def fake_once(
        suite: str,
        cdir: pathlib.Path,
        out_target: pathlib.Path,
        **kwargs: object,
    ) -> _verdict_types.TraceRunOutcome:
        del suite, cdir, out_target, kwargs
        cache_env = os.environ.get("SPYRES_RATES_CACHE", "")
        report_env = os.environ.get("SPYRES_RATES_CACHE_REPORT", "")
        calls.append(cache_env)
        pathlib.Path(report_env).write_text(
            '{"created_cacheable": ["r_runtime_1"]}\n', encoding="utf-8"
        )
        return _verdict_types.TraceRunOutcome(
            suite="star",
            case="case",
            status="ok",
            termination_code="max_model_number",
            steps=1,
            retries=0,
            wall_time_sec=0.1,
            peak_rss_gb=0.1,
            history_path=None,
        )

    monkeypatch.setattr(harness_runner, "_run_traced_case_once", fake_once)
    warm_out = harness_runner.run_traced_case(
        "star", case_dir, tmp_path / "warm_out", rates_cache="warm"
    )
    cold_out = harness_runner.run_traced_case(
        "star", case_dir, tmp_path / "cold_out", rates_cache="cold"
    )
    assert len(calls) == 2
    assert all(c and c != str(_rust.star_rates_cache_dir()) for c in calls)
    assert "created at runtime" in warm_out.rates_cache_state
    assert "repeat" not in warm_out.rates_cache_state
    assert cold_out.rates_cache_state == "cold; 1 created at runtime"
    assert not derived_dir.exists()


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
