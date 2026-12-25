# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the Phase B per-module scorecard and renderer (`#1104`)."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

import pytest
import yaml

from spyres.testing.dashboard import _coverage, _scorecard, dashboard
from spyres.testing.inventory import (
    _oracle_provenance,
    port_manifest,
    routine_inventory,
    routine_table,
    taxonomy_types,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "docs" / "render_module_scorecard.py"


def _load_renderer() -> Any:
    spec = importlib.util.spec_from_file_location(
        "render_module_scorecard", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_module_scorecard_render_is_deterministic(
    tmp_path: pathlib.Path,
) -> None:
    """Two renders agree, and the CLI's `--check` accepts its own output.

    The page is generated when the site is built and is not committed
    (`#1179`), so there is no committed copy to compare with.
    """
    renderer = _load_renderer()
    expected = _scorecard.render_module_scorecard_markdown(REPO_ROOT)
    assert expected == _scorecard.render_module_scorecard_markdown(REPO_ROOT)
    out = tmp_path / "module-scorecard.md"
    args = ["--repo-root", str(REPO_ROOT), "--output", str(out)]
    assert renderer.main(args) == 0
    assert out.read_text(encoding="utf-8") == expected
    assert renderer.main([*args, "--check"]) == 0


def test_live_scorecard_snapshot_partitions_and_prose_hygiene() -> None:
    """Live scorecard reconciles routine, coverage, parity, and prose gates."""
    snap = _scorecard.collect_scorecard_snapshot(REPO_ROOT)
    rt, op = _scorecard._load_routine_table_and_provenance(REPO_ROOT)
    bl = json.loads(
        (REPO_ROOT / _scorecard.BASELINE_JSON_REL).read_text(encoding="utf-8")
    )
    cov = json.loads(
        (REPO_ROOT / _scorecard.COVERAGE_SUMMARY_JSON_REL).read_text(
            encoding="utf-8"
        )
    )

    assert len(snap.modules) == len(rt["modules"])
    by_mod = {row.module: row for row in snap.modules}
    for row in snap.modules:
        assert (
            row.routines_full
            + row.routines_partial
            + row.routines_deferred_scope
            + row.routines_na
            + row.routines_unmapped
            == row.routines
        ), row.module
        assert (
            row.lines_full
            + row.lines_partial
            + row.lines_deferred_scope
            + row.lines_na
            + row.lines_unmapped
            + row.lines_outside_routines
            == row.upstream_lines
        ), row.module

    all_m = snap.all_modules
    assert all_m.routines == sum(r.routines for r in snap.modules)
    assert all_m.upstream_lines == sum(r.upstream_lines for r in snap.modules)
    assert snap.oracle_claims == op["claims"]
    assert snap.oracle_claims_verified == op["claims_verified"]
    assert snap.baseline_passing == bl["summary"]["passing_mesa_26_4_1"]
    assert snap.baseline_total == bl["summary"]["total_cases"]
    assert snap.coverage_run_date != "unknown"
    assert snap.coverage_rust_overall[1] == cov["rust"]["overall"]["lines"]
    assert (
        snap.coverage_python_overall[1]
        == cov["python"]["overall"]["statements"]
    )
    assert (
        all_m.open_parity_issues + snap.open_parity_unassigned
        == snap.open_parity_total
    )
    assert snap.open_parity_total > 0

    rust_by_crate = {entry["crate"]: entry for entry in cov["rust"]["by_crate"]}
    py_by_pkg = {
        entry["subpackage"]: entry for entry in cov["python"]["by_subpackage"]
    }

    # Multi-crate & N/A coverage aggregation checks.
    assert by_mod["math"].rust_lines_total == (
        rust_by_crate["spyres-math"]["lines"]
        + rust_by_crate["spyres-crlibm-sys"]["lines"]
    )
    assert by_mod["math"].rust_lines_covered == (
        rust_by_crate["spyres-math"]["covered"]
        + rust_by_crate["spyres-crlibm-sys"]["covered"]
    )
    assert by_mod["utils"].rust_lines_total == (
        rust_by_crate["spyres-utils"]["lines"]
        + rust_by_crate["spyres-schema"]["lines"]
        + rust_by_crate["spyres-data"]["lines"]
    )
    assert by_mod["utils"].python_statements_total == (
        py_by_pkg["spyres.utils"]["statements"]
        + py_by_pkg["spyres.schema"]["statements"]
        + py_by_pkg["spyres.data"]["statements"]
    )
    assert by_mod["plotting"].rust_lines_total is None
    assert (
        by_mod["plotting"].python_statements_total
        == py_by_pkg["spyres.plotting"]["statements"]
    )
    assert (
        by_mod["gyre"].rust_lines_total == rust_by_crate["spyres-gyre"]["lines"]
    )
    assert (
        by_mod["adipls"].rust_lines_total
        == rust_by_crate["spyres-adipls"]["lines"]
    )
    assert (
        by_mod["stella"].rust_lines_total
        == rust_by_crate["spyres-stella"]["lines"]
    )
    assert by_mod["stella"].python_statements_total is None
    assert all_m.rust_lines_total == sum(
        r.rust_lines_total
        for r in snap.modules
        if r.rust_lines_total is not None
    )

    text = _scorecard.render_module_scorecard_markdown(REPO_ROOT)
    assert text.splitlines()[1] == "# Phase B Module Scorecard"
    assert "Verification Scorecard" not in text
    assert "unmapped" not in text.lower()
    for required_col in (
        "Full",
        "Partial",
        "Deferred Scope",
        "Out-of-Scope N/A",
        "Not Yet Mapped",
        "Oracle (`exact` / `print`)",
        "Open `[Parity]`",
        "Rust Cov",
        "Py Cov",
    ):
        assert required_col in text
    assert snap.coverage_run_date in text
    assert not re.search(r"DECISIONS?\s*#\d+", text)
    assert "\u2014" not in text

    for line in text.splitlines():
        if not line or line.startswith(("#", "|", "<!--")):
            continue
        plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line).strip()
        for sent in re.split(r"(?<=[.!?])\s+", plain):
            if sent.strip():
                assert len(sent.split()) <= 25, sent


def test_parity_label_and_title_fallback_and_coverage_timestamp(
    tmp_path: pathlib.Path,
) -> None:
    """Parity classifier reads labels or titles; coverage stamps UTC."""
    assert (
        _scorecard.classify_parity_issue_module(
            {"title": "[Parity] generic", "labels": ["parity", "eos"]}
        )
        == "eos"
    )
    assert (
        _scorecard.classify_parity_issue_module(
            {"title": "[Parity] kap_eval: bug", "labels": []}
        )
        == "kap"
    )
    assert (
        _scorecard.classify_parity_issue_module(
            {
                "title": (
                    "[Parity] AESOPUS: extra binary_search guards vs "
                    "kap_aesopus.f90"
                )
            }
        )
        == "kap"
    )
    assert (
        _scorecard.classify_parity_issue_module(
            {"title": "[Parity] star: atm eos_proc clamp"}
        )
        == "star"
    )

    rust_raw = tmp_path / "rust.json"
    py_raw = tmp_path / "py.json"
    out = tmp_path / "coverage_summary.json"
    rust_raw.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "files": [
                            {
                                "filename": (
                                    "/repo/crates/spyres-math/src/lib.rs"
                                ),
                                "summary": {
                                    "lines": {"count": 10, "covered": 9}
                                },
                            }
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    py_raw.write_text(
        json.dumps(
            {
                "files": {
                    "src/spyres/math/ops.py": {
                        "summary": {"num_statements": 5, "covered_lines": 5}
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    summary = _coverage.write_coverage_summary(
        rust_raw,
        py_raw,
        out,
        measured_at_utc="2026-12-05T14:00:00Z",
        measured_commit="deadbeef",
    )
    assert summary["measured_at_utc"] == "2026-12-05T14:00:00Z"
    assert summary["measured_commit"] == "deadbeef"
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["measured_at_utc"] == "2026-12-05T14:00:00Z"


@pytest.mark.parametrize("nested_deferred", [False, True])
def test_scorecard_handles_optional_deferred_scope_and_missing_extras(
    tmp_path: pathlib.Path, *, nested_deferred: bool
) -> None:
    """Deferred scope shows `0` when absent and `#172` cleanly when present."""
    stella_row: dict[str, Any] = {
        "files": 109,
        "routines": 238,
        "upstream_lines": 45351,
        "lines_in_routines": 39716,
        "lines_outside_routines": 5635,
        "routines_full": 0,
        "lines_full": 0,
        "routines_partial": 0,
        "lines_partial": 0,
        "routines_na": 0,
        "lines_na": 0,
        "routines_unmapped": 0,
        "lines_unmapped": 0,
        "routines_oracle_exact": 0,
        "lines_oracle_exact": 0,
        "routines_oracle_print": 0,
        "lines_oracle_print": 0,
    }
    if nested_deferred:
        stella_row["deferred_scope"] = {
            "routines": 238,
            "lines": 39716,
            "issue": "#172",
        }
    else:
        stella_row["routines_deferred_scope"] = 238
        stella_row["lines_deferred_scope"] = 39716

    parsed_stella = _scorecard._row_from_mapping("stella", stella_row)
    assert parsed_stella.routines_deferred_scope == 238
    assert parsed_stella.lines_deferred_scope == 39716
    assert parsed_stella.deferred_scope_issue == "#172"

    repo = tmp_path / f"repo_{int(nested_deferred)}"
    _write_minimal_scorecard_repo(repo, include_stella=True)

    snap = _scorecard.collect_scorecard_snapshot(repo)
    assert snap.core_engine.routines_deferred_scope == 0
    assert snap.core_engine.pct_routines_full_excl_na_deferred == 100.0
    assert snap.all_modules.routines_deferred_scope == 1
    assert snap.all_modules.lines_deferred_scope == 35
    assert snap.deferred_scope_declared == 1
    assert snap.coverage_run_date == "unknown"
    assert snap.open_parity_total == 0

    md = _scorecard.render_module_scorecard_markdown(repo)
    assert "1 ([#172](https://github.com/joshspeagle/SPYRES/issues/172))" in md
    assert "35 ([#172](https://github.com/joshspeagle/SPYRES/issues/172))" in md
    assert "unmapped" not in md.lower()


def test_renderer_cli_output_and_drift_detection(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`render_module_scorecard` CLI writes outputs and flags stale drift."""
    renderer = _load_renderer()
    out_file = tmp_path / "scorecard.md"
    assert (
        renderer.main(
            ["--repo-root", str(REPO_ROOT), "--output", str(out_file)]
        )
        == 0
    )
    assert out_file.is_file()
    assert (
        renderer.main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--output",
                str(out_file),
                "--check",
            ]
        )
        == 0
    )
    out_file.write_text("stale content\n", encoding="utf-8")
    assert (
        renderer.main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--output",
                str(out_file),
                "--check",
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "out of date" in captured.err
    assert "benchmarks/module-scorecard.md" in (
        REPO_ROOT / "mkdocs.yml"
    ).read_text(encoding="utf-8")


def _git(repo: pathlib.Path, args: list[str], *, date: str = "") -> None:
    env = dict(os.environ)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    if date:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def _write_minimal_scorecard_repo(
    root: pathlib.Path, *, include_stella: bool = False
) -> None:
    dash = root / "benchmarks" / "dashboard"
    pm_dir = dash / "port_manifest"
    pm_dir.mkdir(parents=True, exist_ok=True)
    tax_dir = dash / "test_taxonomy"
    tax_dir.mkdir(parents=True, exist_ok=True)
    hh_dir = root / "benchmarks" / "history_harness"
    hh_dir.mkdir(parents=True, exist_ok=True)
    rs_src = root / "crates" / "spyres-star" / "src" / "s.rs"
    rs_src.parent.mkdir(parents=True, exist_ok=True)
    rs_src.write_text("pub fn one() {}\npub fn two() {}\n", encoding="utf-8")

    star_entry = port_manifest.PortManifestEntry(
        upstream_path="star/private/s.f90",
        module="star",
        upstream_lines=20,
        upstream_sha256="a" * 64,
        spyres_files=("crates/spyres-star/src/s.rs",),
        routine_map=(
            ("One", "crates/spyres-star/src/s.rs::one"),
            ("Two", "crates/spyres-star/src/s.rs::two"),
        ),
    )
    (pm_dir / "_metadata.toml").write_text(
        port_manifest.dump_port_manifest_metadata(
            1,
            port_manifest.EXPECTED_UPSTREAM_VERSION,
            port_manifest.EXPECTED_UPSTREAM_COMMIT,
            port_manifest.EXPECTED_ARCHIVE_MD5,
        ),
        encoding="utf-8",
    )
    (pm_dir / "star.toml").write_text(
        port_manifest.dump_port_manifest_entries((star_entry,), "star"),
        encoding="utf-8",
    )
    inv_files: dict[str, Any] = {
        "star/private/s.f90": {
            "lines": 20,
            "outside": 2,
            "sha256": "a" * 64,
            "routines": [
                ["One", "subroutine", "", 1, 9],
                ["Two", "subroutine", "", 10, 18],
            ],
        }
    }
    if include_stella:
        stella_entry = port_manifest.PortManifestEntry(
            upstream_path="stella/src/st.f90",
            module="stella",
            upstream_lines=40,
            upstream_sha256="b" * 64,
        )
        (pm_dir / "stella.toml").write_text(
            port_manifest.dump_port_manifest_entries((stella_entry,), "stella"),
            encoding="utf-8",
        )
        inv_files["stella/src/st.f90"] = {
            "lines": 40,
            "outside": 5,
            "sha256": "b" * 64,
            "routines": [["St_One", "subroutine", "", 1, 35]],
        }
    inv = {
        "header": {
            "mesa_version": port_manifest.EXPECTED_UPSTREAM_VERSION,
            "upstream_commit": port_manifest.EXPECTED_UPSTREAM_COMMIT,
            "schema_version": routine_inventory.SCHEMA_VERSION,
            "files": len(inv_files),
            "routines": sum(len(f["routines"]) for f in inv_files.values()),
        },
        "files": inv_files,
    }
    (dash / "routine_inventory.json").write_text(
        routine_inventory.render_inventory(inv), encoding="utf-8"
    )
    (tax_dir / "_metadata.toml").write_text(
        taxonomy_types.dump_test_taxonomy_metadata(1), encoding="utf-8"
    )
    (hh_dir / "known_gaps.toml").write_text("", encoding="utf-8")


def test_scorecard_coverage_date_reads_file_only_no_git_fallback(
    tmp_path: pathlib.Path,
) -> None:
    """Coverage date comes solely from `measured_at_utc`, never git log."""
    assert not hasattr(_scorecard, "_git_date")

    plain = tmp_path / "plain_no_git"
    _write_minimal_scorecard_repo(plain)
    cov_path = plain / _scorecard.COVERAGE_SUMMARY_JSON_REL
    cov_path.parent.mkdir(parents=True, exist_ok=True)
    cov_path.write_text(
        json.dumps(
            {
                "measured_at_utc": "2026-11-15T23:59:59Z",
                "measured_commit": "abc1234567",
                "rust": {"overall": {"lines": 10, "covered": 8}},
                "python": {"overall": {"statements": 5, "covered": 4}},
            }
        ),
        encoding="utf-8",
    )
    snap = _scorecard.collect_scorecard_snapshot(plain)
    assert snap.coverage_run_date == "2026-11-15"
    assert snap.coverage_commit == "abc1234567"

    git_no_ts = tmp_path / "git_without_measured_at_utc"
    _write_minimal_scorecard_repo(git_no_ts)
    cov_no_ts = git_no_ts / _scorecard.COVERAGE_SUMMARY_JSON_REL
    cov_no_ts.parent.mkdir(parents=True, exist_ok=True)
    cov_no_ts.write_text(
        json.dumps(
            {
                "rust": {"overall": {"lines": 10, "covered": 8}},
                "python": {"overall": {"statements": 5, "covered": 4}},
            }
        ),
        encoding="utf-8",
    )
    _git(git_no_ts, ["init"])
    _git(git_no_ts, ["config", "user.name", "Test Bot"])
    _git(git_no_ts, ["config", "user.email", "test@example.com"])
    _git(git_no_ts, ["add", "."])
    _git(
        git_no_ts,
        ["commit", "-m", "commit coverage without timestamp"],
        date="2099-01-02T01:00:00Z",
    )
    snap_no_ts = _scorecard.collect_scorecard_snapshot(git_no_ts)
    assert snap_no_ts.coverage_run_date == "unknown"


def test_scorecard_renders_identically_in_shallow_clone_across_utc_day(
    tmp_path: pathlib.Path,
) -> None:
    """A shallow clone a UTC day later renders the same scorecard (#1174).

    The coverage date comes from `coverage_summary.json`, not from git, so
    the build-time render (`#1179`) does not depend on clone depth.
    """
    src_repo = tmp_path / "src_repo"
    _write_minimal_scorecard_repo(src_repo, include_stella=True)
    rels = (
        _scorecard.BASELINE_JSON_REL,
        _scorecard.COVERAGE_SUMMARY_JSON_REL,
        _scorecard.COVERAGE_COMMIT_REL,
        _scorecard.GITHUB_SNAPSHOT_JSON_REL,
    )
    for rel in rels:
        dst = src_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)

    _git(src_repo, ["init"])
    _git(src_repo, ["config", "user.name", "Test Bot"])
    _git(src_repo, ["config", "user.email", "test@example.com"])
    _git(src_repo, ["add", "."])
    _git(
        src_repo,
        ["commit", "-m", "coverage snapshot on previous UTC day"],
        date="2026-12-05T18:56:50Z",
    )
    (src_repo / "utc_boundary.txt").write_text("next day\n", encoding="utf-8")
    _git(src_repo, ["add", "utc_boundary.txt"])
    _git(
        src_repo,
        ["commit", "-m", "PR commit on later UTC day"],
        date="2099-01-02T01:00:00Z",
    )

    shallow_repo = tmp_path / "shallow_repo"
    _git(
        tmp_path,
        [
            "clone",
            "--depth=1",
            f"file://{src_repo}",
            str(shallow_repo),
        ],
    )

    measured_at = json.loads(
        (REPO_ROOT / _scorecard.COVERAGE_SUMMARY_JSON_REL).read_text(
            encoding="utf-8"
        )
    )["measured_at_utc"]
    snap = _scorecard.collect_scorecard_snapshot(shallow_repo)
    assert snap.coverage_run_date == measured_at[:10]
    assert _scorecard.render_module_scorecard_markdown(
        shallow_repo
    ) == _scorecard.render_module_scorecard_markdown(src_repo)


def test_scorecard_fails_loudly_without_routine_inventory_or_manifest(
    tmp_path: pathlib.Path,
) -> None:
    """Stale local audit JSON never substitutes for missing inventory inputs."""
    stale_payload = json.dumps({"header": {}, "modules": {}})
    for name in ("no_inventory", "no_manifest", "incomplete_manifest_dir"):
        repo = tmp_path / name
        _write_minimal_scorecard_repo(repo)
        for rel in (
            routine_table.JSON_RELPATH,
            _oracle_provenance.REPORT_JSON_RELPATH,
        ):
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(stale_payload, encoding="utf-8")

        if name == "no_inventory":
            (repo / routine_inventory.INVENTORY_RELPATH).unlink()
            with pytest.raises(
                FileNotFoundError, match="Routine inventory JSON"
            ):
                _scorecard.collect_scorecard_snapshot(repo)
        elif name == "no_manifest":
            shutil.rmtree(repo / "benchmarks" / "dashboard" / "port_manifest")
            with pytest.raises(FileNotFoundError, match="Port manifest"):
                _scorecard.collect_scorecard_snapshot(repo)
        else:
            (
                repo
                / "benchmarks"
                / "dashboard"
                / "port_manifest"
                / "_metadata.toml"
            ).unlink()
            with pytest.raises(FileNotFoundError, match=r"_metadata\.toml"):
                _scorecard.collect_scorecard_snapshot(repo)


def test_dashboard_collect_coverage_cli_writes_measured_metadata(
    tmp_path: pathlib.Path,
) -> None:
    """`dashboard collect-coverage` persists commit and UTC timestamp."""
    rust_raw = tmp_path / "rust.json"
    py_raw = tmp_path / "py.json"
    rust_raw.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "files": [
                            {
                                "filename": (
                                    "/repo/crates/spyres-math/src/lib.rs"
                                ),
                                "summary": {
                                    "lines": {"count": 10, "covered": 9}
                                },
                            }
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    py_raw.write_text(
        json.dumps(
            {
                "files": {
                    "src/spyres/math/ops.py": {
                        "summary": {"num_statements": 5, "covered_lines": 5}
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    rc = dashboard.dashboard_main(
        [
            "collect-coverage",
            "--repo-root",
            str(tmp_path),
            "--rust-json",
            str(rust_raw),
            "--python-json",
            str(py_raw),
            "--measured-commit",
            "deadbeef1234",
            "--measured-at-utc",
            "2026-12-05T18:56:50Z",
        ]
    )
    assert rc == 0
    saved = json.loads(
        (tmp_path / _scorecard.COVERAGE_SUMMARY_JSON_REL).read_text(
            encoding="utf-8"
        )
    )
    assert saved["measured_at_utc"] == "2026-12-05T18:56:50Z"
    assert saved["measured_commit"] == "deadbeef1234"

    cases_raw = tmp_path / "rust_with_cases.json"
    cases_raw.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "files": [
                            {
                                "filename": (
                                    "/repo/crates/spyres-math/src/lib.rs"
                                ),
                                "summary": {
                                    "lines": {"count": 10, "covered": 10}
                                },
                            }
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rc_cases = dashboard.dashboard_main(
        [
            "collect-coverage",
            "--repo-root",
            str(tmp_path),
            "--rust-json",
            str(rust_raw),
            "--python-json",
            str(py_raw),
            "--rust-with-cases-json",
            str(cases_raw),
            "--case-mode",
            "short",
            "--cases-measured",
            "16",
            "--measured-commit",
            "deadbeef1234",
            "--measured-at-utc",
            "2026-12-05T18:56:50Z",
        ]
    )
    assert rc_cases == 0
    saved_cases = json.loads(
        (tmp_path / _scorecard.COVERAGE_SUMMARY_JSON_REL).read_text(
            encoding="utf-8"
        )
    )
    assert saved_cases["rust_with_cases"]["overall"] == {
        "lines": 10,
        "covered": 10,
        "percent": 100.0,
    }
    assert saved_cases["rust_with_cases"]["case_mode"] == "short"
    assert saved_cases["rust_with_cases"]["cases_measured"] == 16


def test_dashboard_workflow_checks_scorecard_before_pushing_coverage() -> None:
    """Refresh job runs ``test_module_scorecard.py`` before pushing to main."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "dashboard.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    steps = wf["jobs"]["refresh-coverage"]["steps"]
    push_step = next(s for s in steps if s.get("id") == "push_dash")
    run_script = str(push_step["run"])
    pytest_pos = run_script.find(
        "tests/dashboard_docs/test_module_scorecard.py"
    )
    add_pos = run_script.find("git add benchmarks/dashboard/")
    push_pos = run_script.find("git push origin HEAD:main")
    assert pytest_pos != -1
    assert add_pos != -1
    assert push_pos != -1
    assert pytest_pos < add_pos < push_pos
    assert "pytest" in run_script[:add_pos]
