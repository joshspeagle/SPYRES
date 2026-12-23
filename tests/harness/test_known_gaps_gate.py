# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and gate tests for `spyres.testing.harness.known_gaps_gate`."""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pytest

from spyres.testing.compare.history import types as fhc_types
from spyres.testing.dashboard import _github
from spyres.testing.harness import (
    case_manifest,
    gap_markers,
    known_gaps_gate,
    report_inventory,
    report_json,
)


def _write_fake_repo(
    tmp_path: pathlib.Path,
    *,
    rust_src: str = '#[test]\n#[ignore = "gap (#161)"]\nfn test_alpha() {}\n',
    py_src: str = (
        "import pytest\n\n"
        '@pytest.mark.xfail(strict=True, reason="gap (#153)")\n'
        "def test_beta() -> None:\n"
        "    assert False\n"
    ),
    expect_fail_rust: bool = True,
    issue_states: dict[int, str] | None = None,
) -> pathlib.Path:
    """Create a minimal synthetic repository tree for gate tests."""
    (tmp_path / "crates" / "demo" / "tests").mkdir(parents=True)
    (tmp_path / "tests").mkdir(parents=True)
    (tmp_path / "benchmarks" / "history_harness").mkdir(parents=True)
    (tmp_path / "benchmarks" / "dashboard").mkdir(parents=True)
    (tmp_path / "crates" / "demo" / "tests" / "demo.rs").write_text(
        rust_src, encoding="utf-8"
    )
    (tmp_path / "tests" / "test_demo.py").write_text(py_src, encoding="utf-8")

    states = (
        issue_states if issue_states is not None else {161: "open", 153: "open"}
    )
    snapshot = {
        "tracker_issue": 140,
        "backlog_issue": 169,
        "phases_140": [
            {
                "phase": "Phase C",
                "issues": [
                    {"number": n, "title": f"Issue {n}", "state": st}
                    for n, st in sorted(states.items())
                ],
            }
        ],
        "deferred_169": [],
    }
    (tmp_path / "benchmarks" / "dashboard" / "github_snapshot.json").write_text(
        json.dumps(snapshot), encoding="utf-8"
    )
    toml_text = (
        "[[gaps]]\n"
        'suite = "star"\n'
        'case = "synthetic_case"\n'
        'issue = "#161"\n'
        'reason = "Expected history gap."\n\n'
        "[[test_gaps]]\n"
        'kind = "rust_ignore"\n'
        'crate = "demo"\n'
        'file = "crates/demo/tests/demo.rs"\n'
        'test_name = "test_alpha"\n'
        'issue = "#161"\n'
        'role = "physics_gap"\n'
        f"expect_fail_when_run = {str(expect_fail_rust).lower()}\n"
        'reason = "Expected outcome."\n\n'
        "[[test_gaps]]\n"
        'kind = "python_xfail"\n'
        'file = "tests/test_demo.py"\n'
        'test_name = "test_beta"\n'
        'issue = "#153"\n'
        'role = "physics_gap"\n'
        "expect_fail_when_run = true\n"
        'reason = "Expected xfail."\n'
    )
    (
        tmp_path / "benchmarks" / "history_harness" / "known_gaps.toml"
    ).write_text(toml_text, encoding="utf-8")
    return tmp_path


def test_live_repo_known_test_gaps_gate_passes() -> None:
    """Verify bijective correspondence across live repo markers and manifest."""
    root = case_manifest.repo_root()
    single_ledger = root / "benchmarks" / "history_harness" / "known_gaps.toml"
    assert single_ledger.is_file()
    res = known_gaps_gate.verify_known_gaps_gate(
        root, fail_on_imperative_skips=True
    )
    assert res.declared_count == res.discovered_count
    assert res.declared_count >= 1
    assert res.ok, known_gaps_gate.render_markdown_summary(res)


def test_require_zero_skips_defaults_on_and_respects_explicit_opt_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify SPYRES_REQUIRE_ZERO_SKIPS defaults to active unless disabled."""
    monkeypatch.delenv("SPYRES_REQUIRE_ZERO_SKIPS", raising=False)
    monkeypatch.delenv("MESA_DIR", raising=False)
    assert gap_markers.require_zero_skips_enabled() is True

    missing = tmp_path / "does_not_exist.txt"
    with pytest.raises(AssertionError, match="SPYRES_REQUIRE_ZERO_SKIPS=0"):
        gap_markers.require_upstream_file(missing, label="golden output")

    monkeypatch.setenv("SPYRES_REQUIRE_ZERO_SKIPS", "0")
    assert gap_markers.require_zero_skips_enabled() is False
    assert (
        gap_markers.require_upstream_file(missing, label="golden output")
        is False
    )

    monkeypatch.setenv("MESA_DIR", str(tmp_path))
    with pytest.raises(AssertionError, match="golden output"):
        gap_markers.require_upstream_file(missing, label="golden output")

    present = tmp_path / "present.txt"
    present.write_text("ok", encoding="utf-8")
    assert gap_markers.require_upstream_file(present) is True

    monkeypatch.delenv("SPYRES_REQUIRE_ZERO_SKIPS", raising=False)
    monkeypatch.setenv("MESA_DIR", str(tmp_path / "empty_mesa"))
    with pytest.raises(AssertionError, match="SPYRES_REQUIRE_ZERO_SKIPS=0"):
        gap_markers.require_mesa_test_inputs_dir()

    monkeypatch.setenv("SPYRES_REQUIRE_ZERO_SKIPS", "0")
    monkeypatch.delenv("MESA_DIR", raising=False)
    monkeypatch.setattr(
        "spyres.data.fetch.resolve_mesa_test_inputs_dir",
        lambda: tmp_path / "missing_cache",
    )
    assert gap_markers.require_mesa_test_inputs_dir() is None

    (tmp_path / "star" / "test_suite").mkdir(parents=True)
    monkeypatch.setenv("MESA_DIR", str(tmp_path))
    assert gap_markers.require_mesa_test_inputs_dir() == tmp_path


def test_synthetic_gate_detects_undeclared_and_stale_markers(
    tmp_path: pathlib.Path,
) -> None:
    """Reject undeclared source markers and stale manifest entries."""
    repo = _write_fake_repo(tmp_path)
    res_ok = known_gaps_gate.verify_known_gaps_gate(repo)
    assert res_ok.ok

    py_path = repo / "tests" / "test_demo.py"
    existing = py_path.read_text(encoding="utf-8")
    py_path.write_text(
        f'{existing}\n@pytest.mark.skip(reason="extra (#153)")\n'
        "def test_gamma() -> None:\n    pass\n",
        encoding="utf-8",
    )
    res_undec = known_gaps_gate.verify_known_gaps_gate(repo)
    assert not res_undec.ok
    assert any("test_gamma" in s for s in res_undec.undeclared_markers)

    (repo / "crates" / "demo" / "tests" / "demo.rs").write_text(
        "#[test]\nfn test_alpha() {}\n", encoding="utf-8"
    )
    res_stale = known_gaps_gate.verify_known_gaps_gate(repo)
    assert not res_stale.ok
    assert any("test_alpha" in s for s in res_stale.stale_declarations)


def test_synthetic_gate_rejects_closed_issue_and_unexpected_ignored_outcomes(
    tmp_path: pathlib.Path,
) -> None:
    """Reject closed issues, unexpected passes, failures, and missing runs."""
    repo = _write_fake_repo(tmp_path, issue_states={161: "closed", 153: "open"})
    res_closed = known_gaps_gate.verify_known_gaps_gate(repo)
    assert not res_closed.ok
    assert len(res_closed.closed_issue_violations) == 1

    repo_open = _write_fake_repo(
        tmp_path / "open_case",
        expect_fail_rust=True,
        issue_states={161: "open", 153: "open"},
    )
    log_fail = tmp_path / "ignored_fail.log"
    log_fail.write_text(
        "test nested::test_alpha ... FAILED\n", encoding="utf-8"
    )
    res_expected_fail = known_gaps_gate.verify_known_gaps_gate(
        repo_open,
        cargo_ignored_logs=[log_fail],
        require_all_rust_ignores_executed=True,
    )
    assert res_expected_fail.ok

    log_pass = tmp_path / "ignored_pass.log"
    log_pass.write_text("test nested::test_alpha ... ok\n", encoding="utf-8")
    res_stale_pass = known_gaps_gate.verify_known_gaps_gate(
        repo_open, cargo_ignored_logs=[log_pass]
    )
    assert not res_stale_pass.ok
    assert any("stale_known_gap" in s for s in res_stale_pass.unexpected_passes)
    # #682: an improvement alone is told apart from a regression.
    assert res_stale_pass.only_unexpected_passes

    # When expect_fail_when_run = false, FAILED must fail the gate.
    repo_pass_expected = _write_fake_repo(
        tmp_path / "pass_expected", expect_fail_rust=False
    )
    res_unexpected_fail = known_gaps_gate.verify_known_gaps_gate(
        repo_pass_expected, cargo_ignored_logs=[log_fail]
    )
    assert not res_unexpected_fail.ok
    assert any(
        "unexpected_failure" in s
        for s in res_unexpected_fail.unexpected_failures
    )

    # Requiring all rust_ignores executed must reject empty/missing logs.
    log_empty = tmp_path / "ignored_empty.log"
    log_empty.write_text("error: could not compile\n", encoding="utf-8")
    res_missing = known_gaps_gate.verify_known_gaps_gate(
        repo_pass_expected,
        cargo_ignored_logs=[log_empty],
        require_all_rust_ignores_executed=True,
    )
    assert not res_missing.ok
    assert any("test_alpha" in s for s in res_missing.missing_ignored_runs)


def test_fail_on_imperative_skips_and_live_github_pagination(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify --fail-on-imperative-skips and paginated GitHub API fallback."""
    py_with_skip = (
        "import pytest\n\n"
        '@pytest.mark.xfail(strict=True, reason="gap (#153)")\n'
        "def test_beta() -> None:\n"
        "    if True:\n"
        '        pytest.skip("runtime skip")\n'
    )
    repo = _write_fake_repo(tmp_path, py_src=py_with_skip)

    res_soft = known_gaps_gate.verify_known_gaps_gate(repo)
    assert res_soft.ok
    assert len(res_soft.imperative_python_skips) == 1

    res_strict = known_gaps_gate.verify_known_gaps_gate(
        repo, fail_on_imperative_skips=True
    )
    assert not res_strict.ok
    assert "FAIL" in known_gaps_gate.render_markdown_summary(res_strict)
    assert (
        known_gaps_gate.main(
            ["--repo-root", str(repo), "--fail-on-imperative-skips"]
        )
        == 1
    )

    pages: dict[int, list[dict[str, object]]] = {
        1: [{"number": i, "state": "open"} for i in range(1, 100)]
        + [{"number": 999, "state": "open", "pull_request": {}}],
        2: [{"number": 161, "state": "closed"}],
    }

    def fake_gh_api(
        endpoint: str,
    ) -> tuple[list[dict[str, object]], str | None]:
        if endpoint.endswith("&page=1"):
            return pages[1], f"{endpoint[:-1]}2"
        if endpoint.endswith("&page=2"):
            return pages[2], None
        return [], None

    monkeypatch.setattr(_github, "_gh_api_json_with_next", fake_gh_api)
    states = gap_markers.load_issue_states(repo, fetch_github_api=True)
    assert states[161] == "closed"
    assert 999 not in states


def test_stale_gap_status_only_when_unexpected_passes_are_the_sole_finding(
    tmp_path: pathlib.Path,
) -> None:
    """An ignored test that now passes exits with --stale-gap-status (3).

    Any other finding, such as a declared failure that fails when it is
    expected to pass, still exits 1 (#682).
    """
    repo = _write_fake_repo(
        tmp_path / "improve",
        expect_fail_rust=True,
        issue_states={161: "open", 153: "open"},
    )
    log_pass = tmp_path / "pass.log"
    log_pass.write_text("test nested::test_alpha ... ok\n", encoding="utf-8")
    args = [
        "--repo-root",
        str(repo),
        "--cargo-ignored-log",
        str(log_pass),
        "--stale-gap-status",
        "3",
    ]
    assert known_gaps_gate.main(args) == 3

    repo_bad = _write_fake_repo(tmp_path / "regress", expect_fail_rust=False)
    log_fail = tmp_path / "fail.log"
    log_fail.write_text(
        "test nested::test_alpha ... FAILED\n", encoding="utf-8"
    )
    args_bad = [
        "--repo-root",
        str(repo_bad),
        "--cargo-ignored-log",
        str(log_fail),
        "--stale-gap-status",
        "3",
    ]
    assert known_gaps_gate.main(args_bad) == 1


def _write_harness_report(
    path: pathlib.Path,
    cases: list[dict[str, object]],
    *,
    compare_artifacts: bool | None = True,
) -> pathlib.Path:
    """Write a minimal harness JSON payload containing ``cases``."""
    payload: dict[str, object] = {"cases": cases}
    if compare_artifacts is not None:
        payload["run"] = {
            "numerics_mode": "strict",
            "compare_artifacts": compare_artifacts,
        }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_known_gaps_toml_supports_parity_726_snapshot_and_cluster_metadata(
    tmp_path: pathlib.Path,
) -> None:
    """Check parity_726 snapshot entries and optional cluster gap metadata."""
    _write_fake_repo(tmp_path)
    snap_path = tmp_path / "benchmarks" / "dashboard" / "github_snapshot.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    snap["parity_726"] = [
        {"number": 722, "title": "[Parity] MESA tracker", "state": "open"},
        {"number": 781, "title": "[Parity] Rotation boost", "state": "open"},
        {"number": 799, "title": "[Parity] Closed bug", "state": "closed"},
    ]
    snap_path.write_text(json.dumps(snap), encoding="utf-8")

    gaps_path = tmp_path / "benchmarks" / "history_harness" / "known_gaps.toml"
    base_toml = gaps_path.read_text(encoding="utf-8")
    gaps_path.write_text(
        base_toml
        + "\n[[gaps]]\n"
        + 'suite = "star"\n'
        + 'case = "rot_case"\n'
        + 'issue = "#781"\n'
        + 'cluster = "rotation"\n'
        + 'cluster_issue = "#722"\n'
        + 'gap_kind = "tolerance_pass"\n'
        + 'reason = "Differs in rotational_mdot_boost."\n',
        encoding="utf-8",
    )

    loaded = case_manifest.load_known_gaps(gaps_path)
    rot = loaded[("star", "rot_case")]
    assert rot.cluster == "rotation"
    assert rot.cluster_issue == "#722"
    assert rot.gap_kind == "tolerance_pass"

    res_ok = known_gaps_gate.verify_known_gaps_gate(
        tmp_path, fail_on_imperative_skips=True
    )
    assert res_ok.ok, known_gaps_gate.render_markdown_summary(res_ok)

    # A closed parent cluster_issue fails the gate with a [cluster] violation.
    bad_toml = tmp_path / "bad_gaps.toml"
    bad_toml.write_text(
        gaps_path.read_text(encoding="utf-8").replace(
            'cluster_issue = "#722"', 'cluster_issue = "#799"'
        ),
        encoding="utf-8",
    )
    res_bad = known_gaps_gate.verify_known_gaps_gate(
        tmp_path, history_gaps_path=bad_toml, fail_on_imperative_skips=True
    )
    assert not res_bad.ok
    assert any(
        "[cluster]" in item for item in res_bad.history_gap_issue_violations
    )

    # An invalid gap_kind fails schema parsing immediately.
    invalid_kind = tmp_path / "invalid_kind.toml"
    invalid_kind.write_text(
        base_toml
        + "\n[[gaps]]\n"
        + 'suite = "star"\n'
        + 'case = "rot_case"\n'
        + 'issue = "#781"\n'
        + 'gap_kind = "unsupported"\n'
        + 'reason = "Bad gap kind."\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="gap_kind"):
        case_manifest.load_known_gaps(invalid_kind)


def test_harness_json_gate_separates_tolerance_pass_from_pass(
    tmp_path: pathlib.Path,
) -> None:
    """Enforce zero undeclared non-identical cases and strict pass split."""
    _write_fake_repo(tmp_path)

    # 1. Clean report: declared gap gets tolerance pass; clean case gets pass.
    clean_report = _write_harness_report(
        tmp_path / "clean.json",
        [
            {
                "suite": "star",
                "case": "bit_ok",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": {
                    "status": "ok",
                    "byte_identical": True,
                    "differing_files": 0,
                    "missing_run_files": 0,
                    "extra_run_files": 0,
                },
                "is_undeclared_failure": False,
            },
            {
                "suite": "star",
                "case": "synthetic_case",
                "executed": True,
                "verdict": "tolerance pass",
                "bit_identical": False,
                "is_undeclared_failure": False,
            },
        ],
    )
    res_clean = known_gaps_gate.verify_known_gaps_gate(
        tmp_path,
        harness_report_paths=[clean_report],
        fail_on_imperative_skips=True,
        require_bit_identical_evidence=True,
    )
    assert res_clean.ok, known_gaps_gate.render_markdown_summary(res_clean)
    assert res_clean.history_passes == ("star/bit_ok",)
    assert res_clean.history_tolerance_passes == ("star/synthetic_case (#161)",)
    summary_md = known_gaps_gate.render_markdown_summary(res_clean)
    assert "**Bit-identical passes (`pass`)**: `1`" in summary_md
    assert "**Tolerance passes (declared non-identical)**: `1`" in summary_md

    # 2. Undeclared tolerance pass must fail the gate.
    undecl_report = _write_harness_report(
        tmp_path / "undeclared_tol.json",
        [
            {
                "suite": "star",
                "case": "new_drift",
                "executed": True,
                "verdict": "tolerance pass",
                "bit_identical": False,
                "is_undeclared_failure": True,
            },
        ],
    )
    res_undecl = known_gaps_gate.verify_known_gaps_gate(
        tmp_path, harness_report_paths=[undecl_report]
    )
    assert not res_undecl.ok
    assert any(
        "star/new_drift" in item and "undeclared_non_identical" in item
        for item in res_undecl.undeclared_non_identical_cases
    )

    # 3. Consistency guard: verdict=pass with bit_identical=false fails.
    bogus_pass = _write_harness_report(
        tmp_path / "bogus_pass.json",
        [
            {
                "suite": "star",
                "case": "bad_row",
                "executed": True,
                "verdict": "pass",
                "bit_identical": False,
            },
        ],
    )
    res_bogus = known_gaps_gate.verify_known_gaps_gate(
        tmp_path, harness_report_paths=[bogus_pass]
    )
    assert not res_bogus.ok
    assert any(
        "invalid_non_identical_pass" in item
        for item in res_bogus.undeclared_non_identical_cases
    )

    # 4. Legacy row (no run/bit_identical) passes unless strict evidence asked.
    legacy_pass = _write_harness_report(
        tmp_path / "legacy_pass.json",
        [
            {
                "suite": "star",
                "case": "legacy_ok",
                "executed": True,
                "verdict": "pass",
                "full_history_comparison": {"status": "no_history"},
            },
        ],
        compare_artifacts=None,
    )
    assert known_gaps_gate.verify_known_gaps_gate(
        tmp_path, harness_report_paths=[legacy_pass]
    ).ok
    res_strict = known_gaps_gate.verify_known_gaps_gate(
        tmp_path,
        harness_report_paths=[legacy_pass],
        require_bit_identical_evidence=True,
    )
    assert not res_strict.ok
    assert any(
        "unverified_pass" in item
        for item in res_strict.undeclared_non_identical_cases
    )

    # 4b. 'tolerance pass (#NNN)' checks known_gaps.toml issue & mismatches.
    tol_issue_ok = _write_harness_report(
        tmp_path / "tol_issue_ok.json",
        [
            {
                "suite": "star",
                "case": "synthetic_case",
                "executed": True,
                "verdict": "tolerance pass (#161)",
                "bit_identical": False,
                "is_undeclared_failure": False,
            },
        ],
    )
    res_tol_issue = known_gaps_gate.verify_known_gaps_gate(
        tmp_path,
        harness_report_paths=[tol_issue_ok],
        require_bit_identical_evidence=True,
    )
    assert res_tol_issue.ok
    assert res_tol_issue.history_tolerance_passes == (
        "star/synthetic_case (#161)",
    )

    tol_issue_bad = _write_harness_report(
        tmp_path / "tol_issue_bad.json",
        [
            {
                "suite": "star",
                "case": "synthetic_case",
                "executed": True,
                "verdict": "tolerance pass (#999)",
                "bit_identical": False,
            },
        ],
    )
    res_tol_bad = known_gaps_gate.verify_known_gaps_gate(
        tmp_path, harness_report_paths=[tol_issue_bad]
    )
    assert not res_tol_bad.ok
    assert any(
        "issue_mismatch" in item
        for item in res_tol_bad.undeclared_non_identical_cases
    )

    # 4c. Stored pre-strict baseline rows ('unmeasured (pre-strict)') fail.
    pre_strict = _write_harness_report(
        tmp_path / "pre_strict.json",
        [
            {
                "suite": "star",
                "case": "synthetic_case",
                "executed": True,
                "verdict": "unmeasured (pre-strict)",
                "bit_identical": None,
            },
        ],
    )
    res_pre = known_gaps_gate.verify_known_gaps_gate(
        tmp_path, harness_report_paths=[pre_strict]
    )
    assert not res_pre.ok
    assert res_pre.stale_history_gaps == ()
    assert any(
        "unmeasured_pre_strict" in item
        for item in res_pre.undeclared_non_identical_cases
    )

    # 4d. Untested rows need no gap; undeclared inconclusive fails; declared
    # inconclusive passes cleanly.
    inc_undecl = _write_harness_report(
        tmp_path / "inc_undecl.json",
        [
            {
                "suite": "star",
                "case": "slow_case",
                "executed": True,
                "verdict": "inconclusive (timeout)",
                "bit_identical": False,
            },
        ],
    )
    res_inc = known_gaps_gate.verify_known_gaps_gate(
        tmp_path, harness_report_paths=[inc_undecl]
    )
    assert not res_inc.ok
    assert res_inc.inconclusive_harness_cases == (
        "star/slow_case (inconclusive (timeout) [inconclusive_unverified])",
    )

    inc_decl_and_untested = _write_harness_report(
        tmp_path / "inc_decl_untested.json",
        [
            {
                "suite": "star",
                "case": "synthetic_case",
                "executed": True,
                "verdict": "inconclusive (timeout)",
                "bit_identical": False,
            },
            {
                "suite": "star",
                "case": "untested_case",
                "executed": False,
                "verdict": "untested",
            },
        ],
    )
    res_decl_inc = known_gaps_gate.verify_known_gaps_gate(
        tmp_path, harness_report_paths=[inc_decl_and_untested]
    )
    assert res_decl_inc.ok
    assert res_decl_inc.history_declared_gaps == (
        "star/synthetic_case (inconclusive (timeout))",
    )

    # 4e. Canary empty harness guard fails when zero executed cases exist.
    empty_canary = _write_harness_report(
        tmp_path / "empty_canary.json",
        [
            {
                "suite": "star",
                "case": "untested_case",
                "executed": False,
                "verdict": "untested",
            }
        ],
    )
    assert (
        known_gaps_gate.main(
            [
                "--repo-root",
                str(tmp_path),
                "--require-bit-identical-evidence",
                "--require-non-empty-harness",
                "--harness-json",
                str(empty_canary),
            ]
        )
        == 1
    )

    # 5. A declared gap that achieves bit-identical pass triggers stale gap.
    stale_report = _write_harness_report(
        tmp_path / "stale.json",
        [
            {
                "suite": "star",
                "case": "synthetic_case",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": {
                    "status": "ok",
                    "byte_identical": True,
                    "differing_files": 0,
                    "missing_run_files": 0,
                    "extra_run_files": 0,
                },
            },
        ],
    )
    res_stale = known_gaps_gate.verify_known_gaps_gate(
        tmp_path, harness_report_paths=[stale_report]
    )
    assert not res_stale.ok
    assert res_stale.only_unexpected_passes
    assert res_stale.stale_history_gaps == (
        "star/synthetic_case (#161) passes bit-identically [stale_known_gap]",
    )
    assert (
        known_gaps_gate.main(
            [
                "--repo-root",
                str(tmp_path),
                "--harness-json",
                str(stale_report),
                "--stale-gap-status",
                "3",
            ]
        )
        == 3
    )


def test_gate_accepts_real_case_report_payload_with_ci_flags(
    tmp_path: pathlib.Path,
) -> None:
    """Verify CI gate flags against real strict and pre-strict payloads.

    Under #143, committed strict baseline inventory rows pass
    ``--require-bit-identical-evidence``, whereas stripping that evidence
    produces ``unmeasured (pre-strict)`` rows that fail the gate with
    ``[unmeasured_pre_strict]`` even without the flag.
    """
    manifest, gaps, records = (
        report_inventory.build_manifest_inventory_records()
    )
    payload = report_json.build_report_payload(manifest, records, gaps)
    report_path = tmp_path / "case_table.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    root = case_manifest.repo_root()
    live_gate_json = tmp_path / "gate_live.json"
    assert (
        known_gaps_gate.main(
            [
                "--repo-root",
                str(root),
                "--fail-on-imperative-skips",
                "--require-bit-identical-evidence",
                "--harness-json",
                str(report_path),
                "--json-out",
                str(live_gate_json),
            ]
        )
        == 0
    )

    pre_strict_records = [
        dataclasses.replace(
            rec,
            verdict=(
                "unmeasured (pre-strict)"
                if rec.verdict in ("pass", "pass (history only)")
                else rec.verdict
            ),
            full_comparison=None,
            artifact_comparison=None,
        )
        if rec.executed
        else rec
        for rec in records
    ]
    pre_strict_payload = report_json.build_report_payload(
        manifest, pre_strict_records, gaps
    )
    pre_strict_report = tmp_path / "case_table_pre_strict.json"
    pre_strict_report.write_text(
        json.dumps(pre_strict_payload), encoding="utf-8"
    )
    pre_strict_json = tmp_path / "gate_pre_strict.json"
    assert (
        known_gaps_gate.main(
            [
                "--repo-root",
                str(root),
                "--fail-on-imperative-skips",
                "--harness-json",
                str(pre_strict_report),
                "--json-out",
                str(pre_strict_json),
            ]
        )
        == 1
    )
    pre_strict_data = json.loads(pre_strict_json.read_text(encoding="utf-8"))
    assert pre_strict_data["undeclared_non_identical_cases"]
    assert all(
        "unmeasured_pre_strict" in item
        for item in pre_strict_data["undeclared_non_identical_cases"]
    )

    fc_pass_base = fhc_types.FullHistoryComparison(
        suite="star",
        case="demo",
        status="bit_identical",
        bit_identical=True,
        byte_identical=True,
        judged_part="LOGS/history.data",
        identical_rows=2,
        total_ref_rows=2,
        total_run_rows=2,
        compared_rows=2,
        identical_cols=2,
        total_ref_cols=2,
        total_run_cols=2,
        columns_only_in_ref=(),
        columns_only_in_run=(),
        first_diff=None,
        max_abs_diff_per_col={"extra_col": 0.0},
        max_rel_diff_per_col={"extra_col": 0.0},
        max_ulp_diff_per_col={"extra_col": 0},
        differing_columns=(),
        parts=(),
    )
    fc_diff_base = dataclasses.replace(
        fc_pass_base,
        status="diverged",
        bit_identical=False,
        byte_identical=False,
        identical_rows=1,
        identical_cols=1,
        first_diff=fhc_types.FirstDiff(
            part="LOGS/history.data",
            kind="value",
            model_number=2,
            row_index=1,
            run_row_index=1,
            column="extra_col",
            ref_value=1.0,
            run_value=1.0001,
            abs_diff=1.0e-4,
            rel_diff=1.0e-4,
            ulp_diff=1000,
        ),
        max_abs_diff_per_col={"extra_col": 1.0e-4},
        max_rel_diff_per_col={"extra_col": 1.0e-4},
        max_ulp_diff_per_col={"extra_col": 1000},
        differing_columns=("extra_col",),
    )

    strict_records = []
    for rec in records:
        if not rec.executed:
            strict_records.append(rec)
            continue
        gap = gaps.get((rec.suite, rec.case))
        if gap is not None and gap.gap_kind not in (
            "artifact",
            "photo_restart",
        ):
            new_verdict = (
                rec.verdict
                if rec.verdict.startswith(
                    ("tolerance pass (", "declared gap (", "inconclusive")
                )
                else f"tolerance pass ({gap.issue})"
            )
            strict_records.append(
                dataclasses.replace(
                    rec,
                    verdict=new_verdict,
                    full_comparison=dataclasses.replace(
                        fc_diff_base, suite=rec.suite, case=rec.case
                    ),
                    artifact_comparison=None,
                )
            )
        else:
            new_verdict = (
                "pass (history only)"
                if rec.verdict
                in ("unmeasured (pre-strict)", "pass", "pass (history only)")
                else rec.verdict
            )
            strict_records.append(
                dataclasses.replace(
                    rec,
                    verdict=new_verdict,
                    full_comparison=dataclasses.replace(
                        fc_pass_base, suite=rec.suite, case=rec.case
                    ),
                    artifact_comparison=None,
                )
            )

    strict_payload = report_json.build_report_payload(
        manifest, strict_records, gaps
    )
    strict_path = tmp_path / "case_table_strict.json"
    strict_path.write_text(json.dumps(strict_payload), encoding="utf-8")
    assert (
        known_gaps_gate.main(
            [
                "--repo-root",
                str(root),
                "--fail-on-imperative-skips",
                "--require-bit-identical-evidence",
                "--harness-json",
                str(strict_path),
            ]
        )
        == 0
    )


def test_issue_states_read_known_gaps_issues_and_missing_issue_still_fails(
    tmp_path: pathlib.Path,
) -> None:
    """An issue only in `known_gaps_issues` resolves; an absent one fails."""
    repo = _write_fake_repo(tmp_path, issue_states={161: "open"})
    snap_path = repo / gap_markers.DEFAULT_GITHUB_SNAPSHOT_REL
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    # 153 is cited by the ledger but is in no tracker list.
    assert 153 not in gap_markers.load_issue_states(repo)
    res_absent = known_gaps_gate.verify_known_gaps_gate(repo)
    assert not res_absent.ok

    snap["known_gaps_issues"] = [{"number": 153, "state": "open"}]
    snap_path.write_text(json.dumps(snap), encoding="utf-8")
    assert gap_markers.load_issue_states(repo)[153] == "open"
    assert known_gaps_gate.verify_known_gaps_gate(repo).ok

    snap["known_gaps_issues"] = [{"number": 153, "state": "closed"}]
    snap_path.write_text(json.dumps(snap), encoding="utf-8")
    res_closed = known_gaps_gate.verify_known_gaps_gate(repo)
    assert not res_closed.ok
    assert len(res_closed.closed_issue_violations) == 1


def _snapshot_with(repo: pathlib.Path, **extra: object) -> None:
    path = repo / gap_markers.DEFAULT_GITHUB_SNAPSHOT_REL
    snap = json.loads(path.read_text(encoding="utf-8"))
    snap.update(extra)
    path.write_text(json.dumps(snap), encoding="utf-8")


def test_issue_states_reject_conflicting_states_and_malformed_entries(
    tmp_path: pathlib.Path,
) -> None:
    """Two states for one issue and malformed lists raise clear errors."""
    repo = _write_fake_repo(tmp_path, issue_states={161: "open", 153: "open"})
    _snapshot_with(repo, known_gaps_issues=[{"number": 161, "state": "closed"}])
    with pytest.raises(ValueError, match="#161 two states"):
        gap_markers.load_issue_states(repo)
    for bad, text in (
        (None, "must be a list"),
        ({"number": 1}, "must be a list"),
        ([{"number": 153}], "must be a list"),
        ([{"number": "153", "state": "open"}], "not an integer"),
        ([{"number": 153.9, "state": "open"}], "not an integer"),
        ([{"number": True, "state": "open"}], "not an integer"),
        ([{"number": 153, "state": None}], "not a string"),
    ):
        _snapshot_with(repo, known_gaps_issues=bad)
        with pytest.raises(ValueError, match=text):
            gap_markers.load_issue_states(repo)


def test_known_gaps_gate_enforces_artifact_gaps_and_comparisons(
    tmp_path: pathlib.Path,
) -> None:
    """Enforce ``gap_kind = "artifact"`` and declared artifact comparisons."""
    repo = _write_fake_repo(tmp_path)
    gaps_path = repo / "benchmarks" / "history_harness" / "known_gaps.toml"
    gaps_path.write_text(
        gaps_path.read_text(encoding="utf-8")
        + '\n[[gaps]]\nsuite = "star"\ncase = "art_case"\n'
        'issue = "#161"\ngap_kind = "artifact"\n'
        'reason = "Expected artifact gap."\n',
        encoding="utf-8",
    )

    def _write_rep(name: str, rows: list[dict[str, object]]) -> pathlib.Path:
        p = tmp_path / name
        p.write_text(json.dumps({"cases": rows}), encoding="utf-8")
        return p

    # 1. History-only pass on an artifact gap is NOT stale.
    hist_only = _write_rep(
        "hist_only.json",
        [
            {
                "suite": "star",
                "case": "art_case",
                "executed": True,
                "verdict": "pass (history only)",
                "bit_identical": True,
            }
        ],
    )
    res_hist = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[hist_only],
        require_bit_identical_evidence=True,
    )
    assert res_hist.ok, known_gaps_gate.render_markdown_summary(res_hist)
    assert res_hist.history_only_passes == ("star/art_case",)
    assert res_hist.stale_history_gaps == ()

    # 2. Artifact gap passing WITH artifacts_comparison IS stale (status 3).
    art_pass = _write_rep(
        "art_pass.json",
        [
            {
                "suite": "star",
                "case": "art_case",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": {
                    "status": "ok",
                    "byte_identical": True,
                    "total_ref_files": 2,
                    "total_run_files": 2,
                    "differing_files": 0,
                    "missing_run_files": 0,
                    "extra_run_files": 0,
                },
            }
        ],
    )
    res_stale = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[art_pass],
        require_bit_identical_evidence=True,
    )
    assert not res_stale.ok
    assert res_stale.only_unexpected_passes
    assert len(res_stale.stale_history_gaps) == 1
    assert (
        known_gaps_gate.main(
            [
                "--repo-root",
                str(repo),
                "--harness-json",
                str(art_pass),
                "--stale-gap-status",
                "3",
            ]
        )
        == 3
    )

    # 3. Artifact gap covers declared gap when artifacts fail or lack ref.
    art_declared = _write_rep(
        "art_declared.json",
        [
            {
                "suite": "star",
                "case": "art_case",
                "executed": True,
                "verdict": "declared gap (#161)",
                "bit_identical": True,
                "artifacts_comparison": {
                    "status": "no_reference",
                    "byte_identical": False,
                    "total_ref_files": 0,
                    "total_run_files": 4,
                },
            }
        ],
    )
    res_decl = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[art_declared],
        require_bit_identical_evidence=True,
    )
    assert res_decl.ok, known_gaps_gate.render_markdown_summary(res_decl)
    assert res_decl.history_declared_gaps == (
        "star/art_case (declared gap (#161))",
    )

    # 4. Artifact gap never excuses a history failure or tolerance pass.
    art_hist_fail = _write_rep(
        "art_hist_fail.json",
        [
            {
                "suite": "star",
                "case": "art_case",
                "executed": True,
                "verdict": "tolerance pass (#161)",
                "bit_identical": False,
            }
        ],
    )
    res_hist_fail = known_gaps_gate.verify_known_gaps_gate(
        repo, harness_report_paths=[art_hist_fail]
    )
    assert not res_hist_fail.ok
    assert res_hist_fail.undeclared_non_identical_cases

    # 5. Undeclared fail (artifact) and pass with differing/missing-ref
    # artifacts fail closed.
    bad_art = _write_rep(
        "bad_art.json",
        [
            {
                "suite": "star",
                "case": "other_case",
                "executed": True,
                "verdict": "fail (artifact)",
                "bit_identical": True,
                "artifacts_comparison": {
                    "status": "differs",
                    "byte_identical": False,
                    "total_ref_files": 1,
                    "total_run_files": 1,
                },
            },
            {
                "suite": "star",
                "case": "sneaky_pass",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": {
                    "status": "no_reference",
                    "byte_identical": False,
                    "total_ref_files": 0,
                    "total_run_files": 3,
                },
            },
        ],
    )
    res_bad = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[bad_art],
        require_bit_identical_evidence=True,
    )
    assert not res_bad.ok
    assert len(res_bad.undeclared_non_identical_cases) == 2
    assert any(
        "star/other_case" in s for s in res_bad.undeclared_non_identical_cases
    )
    assert any(
        "star/sneaky_pass" in s for s in res_bad.undeclared_non_identical_cases
    )


def test_gate_and_merge_fail_closed_on_missing_artifact_fields(
    tmp_path: pathlib.Path,
) -> None:
    """Gate and shard merge fail closed on incomplete or history-only rows."""
    from spyres.testing.harness import harness_shards
    from spyres.testing.harness.cli import harness as cli_harness

    repo = _write_fake_repo(tmp_path)
    gaps_path = repo / "benchmarks" / "history_harness" / "known_gaps.toml"
    gaps_path.write_text(
        gaps_path.read_text(encoding="utf-8")
        + '\n[[gaps]]\nsuite = "star"\ncase = "art_case"\n'
        'issue = "#161"\ngap_kind = "artifact"\n'
        'reason = "Expected artifact gap."\n',
        encoding="utf-8",
    )

    def _write_run_rep(
        name: str,
        rows: list[dict[str, object]],
        *,
        compare_artifacts: bool,
    ) -> pathlib.Path:
        p = tmp_path / name
        p.write_text(
            json.dumps(
                {
                    "run": {"compare_artifacts": compare_artifacts},
                    "cases": rows,
                }
            ),
            encoding="utf-8",
        )
        return p

    # 1. pass without artifacts_comparison fails when compare_artifacts=True.
    missing_arts = _write_run_rep(
        "missing_arts.json",
        [
            {
                "suite": "star",
                "case": "bit_ok",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
            }
        ],
        compare_artifacts=True,
    )
    r_miss = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[missing_arts],
        require_bit_identical_evidence=True,
    )
    assert not r_miss.ok
    assert any(
        "missing_artifacts_comparison" in item
        for item in r_miss.undeclared_non_identical_cases
    )

    # 2. pass with incomplete artifacts_comparison or zero-file no_reference.
    incomplete_arts = _write_run_rep(
        "incomplete_arts.json",
        [
            {
                "suite": "star",
                "case": "bit_ok",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": {
                    "status": "ok",
                    "byte_identical": True,
                },
            },
            {
                "suite": "star",
                "case": "zero_noref",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": {
                    "status": "no_reference",
                    "byte_identical": False,
                    "total_ref_files": 0,
                    "total_run_files": 0,
                },
            },
        ],
        compare_artifacts=True,
    )
    r_inc = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[incomplete_arts],
        require_bit_identical_evidence=True,
    )
    assert not r_inc.ok
    assert len(r_inc.undeclared_non_identical_cases) == 2

    # 3. pass (history only) allowed iff compare_artifacts is False.
    hist_row = [
        {
            "suite": "star",
            "case": "bit_ok",
            "executed": True,
            "verdict": "pass (history only)",
            "bit_identical": True,
        }
    ]
    r_hist_ok = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[
            _write_run_rep("h_ok.json", hist_row, compare_artifacts=False)
        ],
        require_bit_identical_evidence=True,
    )
    assert r_hist_ok.ok
    assert r_hist_ok.history_passes == ()
    assert r_hist_ok.history_only_passes == ("star/bit_ok",)

    r_hist_bad = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[
            _write_run_rep("h_bad.json", hist_row, compare_artifacts=True)
        ],
        require_bit_identical_evidence=True,
    )
    assert not r_hist_bad.ok
    assert any(
        "history_only_in_artifact_run" in item
        for item in r_hist_bad.undeclared_non_identical_cases
    )

    # 4. declared gap row for an artifact gap whose artifacts passed is stale.
    stale_decl = _write_run_rep(
        "stale_decl.json",
        [
            {
                "suite": "star",
                "case": "art_case",
                "executed": True,
                "verdict": "declared gap (#161)",
                "bit_identical": True,
                "artifacts_comparison": {
                    "status": "ok",
                    "byte_identical": True,
                    "total_ref_files": 1,
                    "total_run_files": 1,
                    "differing_files": 0,
                    "missing_run_files": 0,
                    "extra_run_files": 0,
                },
            }
        ],
        compare_artifacts=True,
    )
    r_stale_decl = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[stale_decl],
        require_bit_identical_evidence=True,
    )
    assert not r_stale_decl.ok
    assert r_stale_decl.only_unexpected_passes
    assert len(r_stale_decl.stale_history_gaps) == 1

    # 5. Shard merge rejects reports lacking boolean run.compare_artifacts.
    bad_shard = tmp_path / "bad_shard.json"
    bad_shard.write_text(
        json.dumps(
            {
                "cases": [],
                "run": {
                    "shard": [1, 1],
                    "numerics_mode": "strict",
                    "max_steps": None,
                    "allow_unsupported_controls": False,
                    "timeout_sec": 600.0,
                    "short_budget_sec": None,
                    "max_rss_gb": 5.5,
                    "enforce_step_counts": True,
                    "selected_cases": [],
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="compare_artifacts"):
        harness_shards.merge_shard_payloads(
            [json.loads(bad_shard.read_text(encoding="utf-8"))]
        )
    assert cli_harness.harness_main(["merge", str(bad_shard)]) == 1


def test_known_gaps_gate_enforces_photo_restart_and_declared_gaps(
    tmp_path: pathlib.Path,
) -> None:
    """Enforce photo_restart checks, declared gaps, stale detection, and CLI."""
    repo = _write_fake_repo(tmp_path)
    gaps_path = repo / "benchmarks" / "history_harness" / "known_gaps.toml"
    gaps_path.write_text(
        gaps_path.read_text(encoding="utf-8")
        + '\n[[gaps]]\nsuite = "star"\ncase = "pr_gap"\n'
        'issue = "#161"\ngap_kind = "photo_restart"\n'
        'reason = "Expected photo restart difference."\n',
        encoding="utf-8",
    )

    def _ok_arts() -> dict[str, object]:
        return {
            "status": "ok",
            "byte_identical": True,
            "total_ref_files": 1,
            "total_run_files": 1,
            "differing_files": 0,
            "missing_run_files": 0,
            "extra_run_files": 0,
        }

    def _write_pr_rep(
        name: str,
        rows: list[dict[str, object]],
        *,
        include_summary: bool = True,
        photo_restart_check: bool = True,
    ) -> pathlib.Path:
        summary: dict[str, object] = {}
        if include_summary:
            passed_count = 0
            for r in rows:
                pr_val = r.get("photo_restart")
                if isinstance(pr_val, dict) and pr_val.get("status") == "pass":
                    passed_count += 1
            summary["photo_restart_summary"] = {
                "total": len(rows),
                "checked": len(rows),
                "passed": passed_count,
            }
        p = tmp_path / name
        p.write_text(
            json.dumps(
                {
                    "summary": summary,
                    "run": {
                        "compare_artifacts": True,
                        "photo_restart_check": photo_restart_check,
                    },
                    "cases": rows,
                }
            ),
            encoding="utf-8",
        )
        return p

    # 1. Clean pass + not restarted upstream passes --require-photo-restart.
    ok_rep = _write_pr_rep(
        "pr_ok.json",
        [
            {
                "suite": "star",
                "case": "bit_ok",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {
                    "status": "pass",
                    "controls_ignored": False,
                    "artifact_verified": True,
                    "termination_matches": True,
                },
            },
            {
                "suite": "astero",
                "case": "no_rst",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {"status": "not restarted upstream"},
            },
        ],
    )
    res_ok = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[ok_rep],
        require_bit_identical_evidence=True,
        require_photo_restart=True,
    )
    assert res_ok.ok
    assert res_ok.require_photo_restart is True
    assert res_ok.to_dict()["require_photo_restart"] is True
    assert "Require photo-restart evidence" in (
        known_gaps_gate.render_markdown_summary(res_ok)
    )

    # 2. Missing summary.photo_restart_summary fails --require-photo-restart.
    no_sum = _write_pr_rep(
        "no_sum.json",
        [
            {
                "suite": "star",
                "case": "bit_ok",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {"status": "pass"},
            }
        ],
        include_summary=False,
    )
    res_no_sum = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[no_sum],
        require_photo_restart=True,
    )
    assert not res_no_sum.ok
    assert any(
        "missing_photo_restart_summary" in item
        for item in res_no_sum.undeclared_non_identical_cases
    )

    # 3. Missing row photo_restart or skipped/error fails fail-closed.
    bad_states = _write_pr_rep(
        "bad_states.json",
        [
            {
                "suite": "star",
                "case": "missing_pr",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
            },
            {
                "suite": "star",
                "case": "skip_pr",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {"status": "skipped"},
            },
            {
                "suite": "star",
                "case": "err_pr",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {"status": "error"},
            },
            {
                "suite": "star",
                "case": "diag_pr",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {
                    "status": "diagnostic (2 controls ignored)",
                    "controls_ignored": True,
                },
            },
            {
                "suite": "star",
                "case": "unk_pr",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {"status": "unknown"},
            },
            {
                "suite": "star",
                "case": "unsup_pr",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {"status": "unsupported"},
            },
        ],
    )
    res_bad = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[bad_states],
        require_photo_restart=True,
    )
    assert not res_bad.ok
    assert len(res_bad.inconclusive_harness_cases) == 2
    assert len(res_bad.undeclared_non_identical_cases) == 4

    # 4. gap_kind="photo_restart" excuses fail, rejects cold fail, flags stale.
    excused_rep = _write_pr_rep(
        "excused_pr.json",
        [
            {
                "suite": "star",
                "case": "pr_gap",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {"status": "fail", "reason": "step mismatch"},
            }
        ],
    )
    res_excused = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[excused_rep],
        require_bit_identical_evidence=True,
        require_photo_restart=True,
    )
    assert res_excused.ok
    assert len(res_excused.history_declared_gaps) == 1
    assert res_excused.history_passes == ()
    assert res_excused.stale_history_gaps == ()

    cold_fail_pr_gap = _write_pr_rep(
        "cold_fail_pr_gap.json",
        [
            {
                "suite": "star",
                "case": "pr_gap",
                "executed": True,
                "verdict": "declared gap (#161)",
                "bit_identical": False,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {"status": "fail"},
            }
        ],
    )
    res_cold_fail = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[cold_fail_pr_gap],
        require_photo_restart=True,
    )
    assert not res_cold_fail.ok
    assert len(res_cold_fail.undeclared_non_identical_cases) == 1

    stale_pr = _write_pr_rep(
        "stale_pr.json",
        [
            {
                "suite": "star",
                "case": "pr_gap",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": _ok_arts(),
                "photo_restart": {"status": "pass"},
            }
        ],
    )
    res_stale = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[stale_pr],
        require_bit_identical_evidence=True,
        require_photo_restart=True,
    )
    assert not res_stale.ok
    assert res_stale.only_unexpected_passes
    assert len(res_stale.stale_history_gaps) == 1

    # 5. The committed baseline records photo-restart evidence for every
    #    case since the rebaseline from campaign 50299262442 (#1868), so it
    #    passes both by default and under --require-photo-restart. A report
    #    without that evidence failing --require is covered by res_no_sum.
    real_root = case_manifest.repo_root()
    baseline = (
        real_root
        / "benchmarks"
        / "history_harness"
        / "baseline_run_26_4_1.json"
    )
    rc_default = known_gaps_gate.main(
        [
            "--fail-on-imperative-skips",
            "--require-bit-identical-evidence",
            "--harness-json",
            str(baseline),
        ]
    )
    assert rc_default == 0
    rc_req = known_gaps_gate.main(
        [
            "--fail-on-imperative-skips",
            "--require-photo-restart",
            "--harness-json",
            str(baseline),
        ]
    )
    assert rc_req == 0


def test_known_gaps_gate_enforces_min_photo_restarts(
    tmp_path: pathlib.Path,
) -> None:
    """Fail when passing photo restarts fall below --min-photo-restarts."""
    repo = _write_fake_repo(tmp_path)

    def _write_report(name: str, passed: int) -> pathlib.Path:
        rows: list[dict[str, object]] = []
        for idx in range(passed):
            rows.append(
                {
                    "suite": "star",
                    "case": f"pass_{idx}",
                    "executed": True,
                    "verdict": "pass",
                    "bit_identical": True,
                    "artifacts_comparison": {
                        "status": "ok",
                        "byte_identical": True,
                        "total_ref_files": 1,
                        "total_run_files": 1,
                        "differing_files": 0,
                        "missing_run_files": 0,
                        "extra_run_files": 0,
                    },
                    "photo_restart": {
                        "status": "pass",
                        "artifact_verified": True,
                    },
                }
            )
        rows.append(
            {
                "suite": "star",
                "case": "not_restarted",
                "executed": True,
                "verdict": "pass",
                "bit_identical": True,
                "artifacts_comparison": {
                    "status": "ok",
                    "byte_identical": True,
                    "total_ref_files": 1,
                    "total_run_files": 1,
                    "differing_files": 0,
                    "missing_run_files": 0,
                    "extra_run_files": 0,
                },
                "photo_restart": {"status": "not restarted upstream"},
            }
        )
        p = tmp_path / name
        p.write_text(
            json.dumps(
                {
                    "summary": {
                        "photo_restart_summary": {
                            "total": len(rows),
                            "checked": passed,
                            "passed": passed,
                        }
                    },
                    "run": {
                        "compare_artifacts": True,
                        "photo_restart_check": True,
                    },
                    "cases": rows,
                }
            ),
            encoding="utf-8",
        )
        return p

    rep_67 = _write_report("pr_67.json", 67)
    rep_66 = _write_report("pr_66.json", 66)

    assert (
        known_gaps_gate.main(
            [
                "--repo-root",
                str(repo),
                "--require-photo-restart",
                "--min-photo-restarts",
                "67",
                "--harness-json",
                str(rep_67),
            ]
        )
        == 0
    )

    out_66 = tmp_path / "gate_66.json"
    assert (
        known_gaps_gate.main(
            [
                "--repo-root",
                str(repo),
                "--require-photo-restart",
                "--min-photo-restarts",
                "67",
                "--harness-json",
                str(rep_66),
                "--json-out",
                str(out_66),
            ]
        )
        == 1
    )
    payload = json.loads(out_66.read_text(encoding="utf-8"))
    assert any(
        "insufficient_photo_restarts" in item
        for item in payload["undeclared_non_identical_cases"]
    )
    assert (
        known_gaps_gate.main(
            [
                "--repo-root",
                str(repo),
                "--min-photo-restarts",
                "67",
                "--harness-json",
                str(rep_67),
            ]
        )
        == 1
    )
