# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python invariant test for nightly `--ignored` crate coverage."""

from __future__ import annotations

import pathlib
import re
import tomllib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_nightly_ignored_suite_covers_all_declared_rust_crates() -> None:
    """Every ``rust_ignore`` crate in ``known_gaps.toml`` runs in nightly."""
    gaps_doc = tomllib.loads(
        (REPO_ROOT / "benchmarks/history_harness/known_gaps.toml").read_text(
            encoding="utf-8"
        )
    )
    declared_crates = {
        str(entry["crate"])
        for entry in gaps_doc["test_gaps"]
        if entry["kind"] == "rust_ignore"
    }
    campaign_text = (REPO_ROOT / ".github/workflows/campaign.yml").read_text(
        encoding="utf-8"
    )
    job_match = re.search(
        r"\n  rust-ignored-campaign:\n(.*?)"
        r"(?=\n  strict-determinism-uncapped:)",
        campaign_text,
        re.DOTALL,
    )
    assert job_match is not None
    job_text = job_match.group(1)

    covered_crates: set[str] = set()
    for line in job_text.splitlines():
        if "-p " in line:
            covered_crates.update(re.findall(r"-p ([a-zA-Z0-9_-]+)", line))
    missing_crates = declared_crates - covered_crates
    assert not missing_crates, (
        "rust_ignore crates missing from campaign.yml: "
        f"{sorted(missing_crates)}"
    )

    logged = set(
        re.findall(r'tee "\$LOG_DIR/([a-zA-Z0-9_]+_ignored\.log)"', job_text)
    )
    passed = set(
        re.findall(
            r'--cargo-ignored-log "\$LOG_DIR/([a-zA-Z0-9_]+_ignored\.log)"',
            job_text,
        )
    )
    assert logged, "expected *_ignored.log outputs in rust-ignored-campaign"
    assert logged == passed, (
        "ignored log mismatch: "
        f"logged={sorted(logged)}, passed={sorted(passed)}"
    )
    assert "bench_rc=$?" in job_text
    assert 'if [ "${bench_rc:-0}" -ne 0 ]' in job_text
