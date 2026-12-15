# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and gate tests for the P6 (#1736) unported-branch inventory."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

from spyres.testing.inventory import (
    port_manifest,
    routine_inventory,
    routine_table,
)
from spyres.testing.inventory import unported_branches as ub

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS_AUDIT = REPO_ROOT / "scripts" / "audit"
if str(SCRIPTS_AUDIT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_AUDIT))

import render_unported_branches  # noqa: E402


def _write_file(root: pathlib.Path, rel: str, text: str) -> pathlib.Path:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def _write_snapshot(root: pathlib.Path, states: dict[int, str]) -> None:
    payload = {
        "tracker_issue": 140,
        "backlog_issue": 169,
        "phases_140": [
            {
                "phase": "P6",
                "issues": [
                    {"number": n, "title": f"Issue {n}", "state": st}
                    for n, st in sorted(states.items())
                ],
            }
        ],
        "deferred_169": [],
        "known_gaps_issues": [],
    }
    _write_file(
        root,
        "benchmarks/dashboard/github_snapshot.json",
        json.dumps(payload),
    )


def _write_declarations(root: pathlib.Path, entries_toml: str) -> None:
    _write_file(
        root,
        "benchmarks/dashboard/unported_branches_declarations.toml",
        f"schema_version = 1\n\n{entries_toml}",
    )


def _write_manifest(root: pathlib.Path, files_toml: str) -> None:
    _write_file(
        root,
        "benchmarks/dashboard/port_manifest.toml",
        files_toml,
    )


def _write_inventory(
    root: pathlib.Path,
    files_map: dict[str, list[list[object]]],
) -> None:
    payload = {
        "files": {
            up: {
                "sha256": "0000",
                "lines": max((int(str(r[4])) for r in rows), default=0),
                "outside": 0,
                "routines": rows,
            }
            for up, rows in sorted(files_map.items())
        }
    }
    _write_file(
        root,
        str(routine_inventory.INVENTORY_RELPATH),
        json.dumps(payload),
    )


def test_lexer_ignores_comments_and_handles_char_and_raw_strings(
    tmp_path: pathlib.Path,
) -> None:
    """Comments never emit code hits; char/raw tokens keep lexer aligned."""
    _write_snapshot(tmp_path, {})
    _write_declarations(tmp_path, "")
    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/demo.rs",
        "/// Doc comment saying unimplemented and not ported.\n"
        "pub fn clean_helper(x: &'static str) -> bool {\n"
        "    // Inline comment: unsupported physics is not ported here.\n"
        "    /* Outer /* nested not ported */ still comment */\n"
        "    let quote = '\"';\n"
        "    let escaped = '\\'';\n"
        '    let _raw = r#"clean literal containing // not a comment"#;\n'
        "    quote != escaped && !x.is_empty()\n"
        "}\n",
    )
    report = ub.analyze_repo(tmp_path)
    assert report.undeclared == ()
    assert len(report.branches) == 0
    assert len(report.comment_hits) == 3
    assert len(report.stale_comment_hits) == 3


def test_lexer_joins_line_continuations_and_concat_macro(
    tmp_path: pathlib.Path,
) -> None:
    """Backslash-newline continuations and concat!() strings match Tier 1."""
    _write_snapshot(tmp_path, {})
    _write_declarations(tmp_path, "")
    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/eqns.rs",
        "pub fn broken_branch(flag: bool) -> Result<(), String> {\n"
        "    if flag {\n"
        '        return Err(String::from("hydro solver \\\n'
        '            is not ported"));\n'
        "    }\n"
        '    Err(String::from(concat!("second branch ", "not ", "ported")))\n'
        "}\n",
    )
    report = ub.analyze_repo(tmp_path)
    assert len(report.undeclared) == 2
    assert {h.pattern_tag for h in report.undeclared} == {"str:not_ported"}
    assert {h.line for h in report.undeclared} == {3, 6}
    assert all(h.symbol == "broken_branch" for h in report.undeclared)


def test_cfg_test_external_modules_and_unit_tests_excluded(
    tmp_path: pathlib.Path,
) -> None:
    """Inline #[cfg(test)], #[path] modules, and unit_tests/ are skipped."""
    _write_snapshot(tmp_path, {})
    _write_declarations(tmp_path, "")
    _write_file(
        tmp_path,
        "crates/spyres-star/src/lib.rs",
        "pub mod unit_tests;\n"
        "pub mod unwired;\n"
        "#[cfg(test)]\n"
        '#[path = "external_tests.rs"]\n'
        "mod external_tests;\n"
        "#[cfg(test)]\n"
        "mod inline_tests {\n"
        '    fn t() -> &\'static str { "not ported in test" }\n'
        "}\n",
    )
    _write_file(
        tmp_path,
        "crates/spyres-star/src/external_tests.rs",
        'pub fn check() -> &\'static str { "unsupported only in test" }\n',
    )
    _write_file(
        tmp_path,
        "crates/spyres-star/src/unit_tests/helper.rs",
        'pub fn helper() -> &\'static str { "not ported in unit_tests" }\n',
    )
    _write_file(
        tmp_path,
        "crates/spyres-star/src/unwired_extra.rs",
        'pub fn dead_fn() -> &\'static str { "unwired path is not ported" }\n',
    )
    report = ub.analyze_repo(tmp_path)
    assert report.test_files_excluded >= 2
    assert len(report.undeclared) == 1
    assert (
        report.undeclared[0].path == "crates/spyres-star/src/unwired_extra.rs"
    )
    assert report.undeclared[0].is_unwired is True


def test_tier1_fail_closed_on_synthetic_physics_branches(
    tmp_path: pathlib.Path,
) -> None:
    """Undeclared physics 'not ported' and 'unsupported' fail closed."""
    _write_snapshot(tmp_path, {})
    _write_declarations(tmp_path, "")
    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/eqns.rs",
        "pub fn eval_hydro() -> Result<(), String> {\n"
        '    Err(String::from("synthetic hydro term not ported"))\n'
        "}\n",
    )
    _write_file(
        tmp_path,
        "crates/spyres-binary/src/physics/tide.rs",
        "pub fn eval_tide() -> Result<(), String> {\n"
        '    Err(String::from("unsupported physics tide branch"))\n'
        "}\n",
    )
    _write_file(
        tmp_path,
        "crates/spyres-rates/src/custom.rs",
        "pub fn eval_custom() { unimplemented!() }\n",
    )
    report = ub.analyze_repo(tmp_path)
    assert len(report.undeclared) == 3
    errors = ub.gate_errors(report, fail_on_full_mismatch=True)
    assert len(errors) == 3
    rc = render_unported_branches.main(
        ["--repo-root", str(tmp_path), "--check"]
    )
    assert rc == 1


def test_tier2_allowlist_accepts_147_and_rejects_physics_abuse(
    tmp_path: pathlib.Path,
) -> None:
    """Tier 2 suppresses validator guards and rejects non-matching text."""
    _write_snapshot(tmp_path, {})
    _write_declarations(tmp_path, "")
    _write_file(
        tmp_path,
        "crates/spyres-star/src/inlist/populate.rs",
        "pub fn validate_ctrl(bad: bool) -> Result<(), String> {\n"
        "    if bad {\n"
        "        let msg = \"unsupported '&controls::x' = 1\";\n"
        "        return Err(String::from(msg));\n"
        "    }\n"
        "    Ok(())\n"
        "}\n",
    )
    _write_file(
        tmp_path,
        "crates/spyres-hdf5/src/layout.rs",
        "pub fn check_layout() -> Result<(), Hdf5Error> {\n"
        '    Err(Hdf5Error::Unsupported("HDF5 virtual layout".into()))\n'
        "}\n",
    )
    clean_report = ub.analyze_repo(tmp_path)
    assert clean_report.suppressed_tier2_count == 2
    assert clean_report.undeclared == ()
    assert ub.gate_errors(clean_report) == []

    # Now add a non-validator phrase inside an allowlisted validator path.
    _write_file(
        tmp_path,
        "crates/spyres-star/src/inlist/populate.rs",
        "pub fn validate_ctrl() -> Result<(), String> {\n"
        '    Err(String::from("unsupported physics convection model"))\n'
        "}\n",
    )
    bad_report = ub.analyze_repo(tmp_path)
    assert len(bad_report.undeclared) == 1
    assert bad_report.undeclared[0].tier == "tier2_unallowed"


def test_tier3_full_manifest_contradiction_and_cli_gate(
    tmp_path: pathlib.Path,
) -> None:
    """Tier 3 --fail-on-full-mismatch enforces must_mark_partial demotion."""
    _write_snapshot(tmp_path, {501: "open"})
    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/eqns.rs",
        "pub fn step_eqns() -> Result<(), String> {\n"
        "    helper_gap()\n"
        "}\n"
        "fn helper_gap() -> Result<(), String> {\n"
        '    Err(String::from("synthetic branch not ported"))\n'
        "}\n",
    )
    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/riemann_eqns.rs",
        "pub fn step_riemann() {}\n",
    )
    _write_manifest(
        tmp_path,
        "[[files]]\n"
        'upstream_path = "star/private/hydro_eqns.f90"\n'
        'module = "star"\n'
        "upstream_lines = 100\n"
        'upstream_sha256 = "0000"\n'
        'spyres_files = ["crates/spyres-star/src/hydro/eqns.rs"]\n'
        'notes = "full"\n'
        "[files.routine_map]\n"
        '"eval_eqns" = "crates/spyres-star/src/hydro/eqns.rs::step_eqns"\n\n'
        "[[files]]\n"
        'upstream_path = "star/private/hydro_riemann.f90"\n'
        'module = "star"\n'
        "upstream_lines = 80\n"
        'upstream_sha256 = "1111"\n'
        'spyres_files = ["crates/spyres-star/src/hydro/riemann_eqns.rs"]\n'
        'notes = "full"\n'
        "[files.routine_map]\n"
        '"riemann_step" = '
        '"crates/spyres-star/src/hydro/riemann_eqns.rs::step_riemann"\n',
    )
    _write_inventory(
        tmp_path,
        {
            "star/private/hydro_eqns.f90": [
                ["eval_eqns", "subroutine", "", 1, 100],
            ],
            "star/private/hydro_riemann.f90": [
                ["riemann_step", "subroutine", "", 1, 80],
            ],
        },
    )

    # allow_full_with_issue is removed and must be rejected.
    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::step_eqns_gap"\n'
        'crate = "spyres-star"\n'
        'symbol = "helper_gap"\n'
        'literal_fragment = "synthetic branch not ported"\n'
        'file_hint = "crates/spyres-star/src/hydro/eqns.rs"\n'
        'classification = "unported_branch"\n'
        'issue = "#501"\n'
        'manifest_files = ["star/private/hydro_eqns.f90"]\n'
        'manifest_policy = "allow_full_with_issue"\n'
        'manifest_routines = ["star/private/hydro_eqns.f90::eval_eqns"]\n',
    )
    legacy_errs = ub.gate_errors(ub.analyze_repo(tmp_path))
    assert any("allow_full_with_issue" in e for e in legacy_errs)
    assert (
        render_unported_branches.main(["--repo-root", str(tmp_path), "--check"])
        == 1
    )

    # Non-empty manifest_files requires non-empty manifest_routines.
    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::step_eqns_gap"\n'
        'crate = "spyres-star"\n'
        'symbol = "helper_gap"\n'
        'literal_fragment = "synthetic branch not ported"\n'
        'file_hint = "crates/spyres-star/src/hydro/eqns.rs"\n'
        'classification = "unported_branch"\n'
        'issue = "#501"\n'
        'manifest_files = ["star/private/hydro_eqns.f90"]\n'
        'manifest_policy = "must_mark_partial"\n',
    )
    empty_mr_errs = ub.gate_errors(ub.analyze_repo(tmp_path))
    assert any("manifest_routines" in e for e in empty_mr_errs)

    # If manifest_routines omits a full file in manifest_files,
    # --fail-on-full-mismatch catches the remaining full manifest entry.
    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::step_eqns_gap"\n'
        'crate = "spyres-star"\n'
        'symbol = "helper_gap"\n'
        'literal_fragment = "synthetic branch not ported"\n'
        'file_hint = "crates/spyres-star/src/hydro/eqns.rs"\n'
        'classification = "unported_branch"\n'
        'issue = "#501"\n'
        "manifest_files = ["
        '"star/private/hydro_eqns.f90", '
        '"star/private/hydro_riemann.f90"]\n'
        'manifest_policy = "must_mark_partial"\n'
        "manifest_routines = ["
        '"star/private/hydro_riemann.f90::riemann_step"]\n',
    )
    assert (
        render_unported_branches.main(["--repo-root", str(tmp_path), "--write"])
        == 0
    )
    assert (
        render_unported_branches.main(["--repo-root", str(tmp_path), "--check"])
        == 0
    )
    assert (
        render_unported_branches.main(
            [
                "--repo-root",
                str(tmp_path),
                "--check",
                "--fail-on-full-mismatch",
            ]
        )
        == 1
    )

    # Demoting hydro_eqns.f90::eval_eqns turns it partial and passes full check.
    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::step_eqns_gap"\n'
        'crate = "spyres-star"\n'
        'symbol = "helper_gap"\n'
        'literal_fragment = "synthetic branch not ported"\n'
        'file_hint = "crates/spyres-star/src/hydro/eqns.rs"\n'
        'classification = "unported_branch"\n'
        'issue = "#501"\n'
        'manifest_files = ["star/private/hydro_eqns.f90"]\n'
        'manifest_policy = "must_mark_partial"\n'
        'manifest_routines = ["star/private/hydro_eqns.f90::eval_eqns"]\n',
    )
    assert (
        render_unported_branches.main(["--repo-root", str(tmp_path), "--write"])
        == 0
    )
    assert (
        render_unported_branches.main(
            [
                "--repo-root",
                str(tmp_path),
                "--check",
                "--fail-on-full-mismatch",
            ]
        )
        == 0
    )

    # not_applicable fails when the hit file maps to a full manifest entry.
    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::step_eqns_gap"\n'
        'crate = "spyres-star"\n'
        'symbol = "helper_gap"\n'
        'literal_fragment = "synthetic branch not ported"\n'
        'file_hint = "crates/spyres-star/src/hydro/eqns.rs"\n'
        'classification = "unported_branch"\n'
        'issue = "#501"\n'
        "manifest_files = []\n"
        'manifest_policy = "not_applicable"\n',
    )
    assert (
        render_unported_branches.main(
            [
                "--repo-root",
                str(tmp_path),
                "--check",
                "--fail-on-full-mismatch",
            ]
        )
        == 1
    )


def test_closed_and_missing_issue_rejection(tmp_path: pathlib.Path) -> None:
    """Closed issues fail unless upstream_faithful or resolved."""
    _write_snapshot(tmp_path, {502: "closed"})
    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/eqns.rs",
        "pub fn branch_a() -> Result<(), String> {\n"
        '    Err(String::from("branch a not ported"))\n'
        "}\n",
    )
    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::branch_a"\n'
        'crate = "spyres-star"\n'
        'symbol = "branch_a"\n'
        'literal_fragment = "branch a not ported"\n'
        'classification = "unported_branch"\n'
        'issue = "#502"\n'
        'manifest_policy = "not_applicable"\n',
    )
    closed_report = ub.analyze_repo(tmp_path)
    assert len(closed_report.snapshot_errors) == 1
    assert "closed" in closed_report.snapshot_errors[0]

    # upstream_faithful permits closed issue reference (with evidence).
    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::branch_a"\n'
        'crate = "spyres-star"\n'
        'symbol = "branch_a"\n'
        'literal_fragment = "branch a not ported"\n'
        'classification = "upstream_faithful"\n'
        'issue = "#502"\n'
        'manifest_policy = "allow_full"\n'
        'evidence = "MESA 26.4.1 star/private/hydro_eqns.f90:82-83."\n',
    )
    faithful_report = ub.analyze_repo(tmp_path)
    assert faithful_report.snapshot_errors == ()
    assert ub.gate_errors(faithful_report, fail_on_full_mismatch=True) == []

    # Missing snapshot issue fails cleanly.
    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::branch_a"\n'
        'crate = "spyres-star"\n'
        'symbol = "branch_a"\n'
        'literal_fragment = "branch a not ported"\n'
        'classification = "unported_branch"\n'
        'issue = "#9999"\n'
        'manifest_policy = "not_applicable"\n',
    )
    missing_report = ub.analyze_repo(tmp_path)
    assert any(
        "missing from github_snapshot.json" in e
        for e in missing_report.snapshot_errors
    )


def test_stale_declaration_and_resolved_still_hitting_rejected(
    tmp_path: pathlib.Path,
) -> None:
    """Unused declarations and resolved entries still in Rust are rejected."""
    _write_snapshot(tmp_path, {503: "open"})
    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/eqns.rs",
        "pub fn branch_b() -> Result<(), String> {\n"
        '    Err(String::from("still present not ported"))\n'
        "}\n",
    )
    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::branch_b"\n'
        'crate = "spyres-star"\n'
        'symbol = "branch_b"\n'
        'literal_fragment = "still present not ported"\n'
        'classification = "resolved"\n'
        'issue = "#503"\n'
        'manifest_policy = "not_applicable"\n\n'
        "[[entries]]\n"
        'id = "star::hydro::gone_branch"\n'
        'crate = "spyres-star"\n'
        'symbol = "missing_fn"\n'
        'literal_fragment = "never seen"\n'
        'classification = "unported_branch"\n'
        'issue = "#503"\n'
        'manifest_policy = "not_applicable"\n',
    )
    report = ub.analyze_repo(tmp_path)
    assert report.stale_declarations == ("star::hydro::gone_branch",)
    assert any("resolved" in e for e in report.declaration_errors)
    assert len(ub.gate_errors(report)) >= 2


def test_empty_evidence_and_invalid_manifest_routines_rejected(
    tmp_path: pathlib.Path,
) -> None:
    """Missing evidence and invalid manifest_routines fail checks."""
    _write_snapshot(tmp_path, {504: "open"})
    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/eqns.rs",
        "pub fn branch_c() -> Result<(), String> {\n"
        '    Err(String::from("branch c not ported"))\n'
        "}\n",
    )
    _write_manifest(
        tmp_path,
        "[[files]]\n"
        'upstream_path = "star/private/hydro_eqns.f90"\n'
        'module = "star"\n'
        "upstream_lines = 40\n"
        'upstream_sha256 = "0000"\n'
        'spyres_files = ["crates/spyres-star/src/hydro/eqns.rs"]\n'
        'notes = "full"\n'
        "[files.routine_map]\n"
        '"eval_eqns" = "crates/spyres-star/src/hydro/eqns.rs::branch_c"\n',
    )
    _write_inventory(
        tmp_path,
        {
            "star/private/hydro_eqns.f90": [
                ["eval_eqns", "subroutine", "", 1, 40],
            ],
        },
    )

    for cls in ("api_subset", "stale_scaffolding", "upstream_faithful"):
        _write_declarations(
            tmp_path,
            "[[entries]]\n"
            'id = "star::hydro::branch_c"\n'
            'crate = "spyres-star"\n'
            'symbol = "branch_c"\n'
            'literal_fragment = "branch c not ported"\n'
            f'classification = "{cls}"\n'
            'manifest_policy = "allow_full"\n'
            'evidence = "   "\n',
        )
        _, decl_errs = ub.load_declarations(tmp_path)
        assert any("'evidence'" in e for e in decl_errs), cls

    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::branch_c"\n'
        'crate = "spyres-star"\n'
        'symbol = "branch_c"\n'
        'literal_fragment = "branch c not ported"\n'
        'classification = "unported_branch"\n'
        'issue = "#504"\n'
        'manifest_files = ["star/private/hydro_eqns.f90"]\n'
        'manifest_policy = "must_mark_partial"\n'
        "manifest_routines = ["
        '"star/private/hydro_eqns.f90::nonexistent_routine"]\n',
    )
    report = ub.analyze_repo(tmp_path)
    assert any(
        "not found in port_manifest routine_map" in e
        for e in report.declaration_errors
    )
    assert any(
        "not found in routine_inventory.json" in e
        for e in report.declaration_errors
    )


def test_routine_table_demotes_unported_branch_routines(
    tmp_path: pathlib.Path,
) -> None:
    """routine_table.build_table demotes refusing routines via tomllib."""
    assert routine_table.load_unported_branch_routines(tmp_path) == set()

    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/eqns.rs",
        "pub fn outer() {}\npub fn inner() {}\n",
    )
    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/riemann_eqns.rs",
        "pub fn ok_fn() {}\n",
    )
    _write_manifest(
        tmp_path,
        "[[files]]\n"
        'upstream_path = "star/private/hydro_eqns.f90"\n'
        'module = "star"\n'
        "upstream_lines = 100\n"
        'upstream_sha256 = "0000"\n'
        'spyres_files = ["crates/spyres-star/src/hydro/eqns.rs"]\n'
        "[files.routine_map]\n"
        '"outer" = "crates/spyres-star/src/hydro/eqns.rs::outer"\n'
        '"outer::inner" = "crates/spyres-star/src/hydro/eqns.rs::inner"\n\n'
        "[[files]]\n"
        'upstream_path = "star/private/hydro_riemann.f90"\n'
        'module = "star"\n'
        "upstream_lines = 50\n"
        'upstream_sha256 = "1111"\n'
        'spyres_files = ["crates/spyres-star/src/hydro/riemann_eqns.rs"]\n'
        "[files.routine_map]\n"
        '"riemann_ok" = '
        '"crates/spyres-star/src/hydro/riemann_eqns.rs::ok_fn"\n',
    )
    _write_inventory(
        tmp_path,
        {
            "star/private/hydro_eqns.f90": [
                ["outer", "subroutine", "", 1, 100],
                ["inner", "subroutine", "outer", 20, 60],
            ],
            "star/private/hydro_riemann.f90": [
                ["riemann_ok", "subroutine", "", 1, 50],
            ],
        },
    )
    manifest = port_manifest.load_port_manifest(
        tmp_path / "benchmarks/dashboard/port_manifest.toml"
    )
    inv = routine_inventory.load_inventory(
        tmp_path / routine_inventory.INVENTORY_RELPATH
    )
    before_tbl = routine_table.build_table(
        manifest,
        inv,
        tmp_path,
        oracle_ids=(set(), set()),
        gaps=[],
        reach_demoted={},
        case_reached=("missing", {}, 0),
    )
    before_statuses = {
        str(row["upstream_path"]): str(row["status"])
        for row in before_tbl["files"]
    }
    assert before_statuses["star/private/hydro_eqns.f90"] == "full"
    assert before_statuses["star/private/hydro_riemann.f90"] == "full"

    _write_file(
        tmp_path,
        "benchmarks/dashboard/unported_branches.toml",
        "[[branches]]\n"
        'id = "star::hydro::inner_gap"\n'
        'classification = "unported_branch"\n'
        'manifest_routines = ["star/private/hydro_eqns.f90::outer::inner"]\n\n'
        "[[branches]]\n"
        'id = "star::hydro::riemann_ok"\n'
        'classification = "upstream_faithful"\n'
        'manifest_routines = ["star/private/hydro_riemann.f90::riemann_ok"]\n',
    )

    loaded = routine_table.load_unported_branch_routines(tmp_path)
    assert loaded == {("star/private/hydro_eqns.f90", "outer::inner")}

    table = routine_table.build_table(
        manifest,
        inv,
        tmp_path,
        oracle_ids=(set(), set()),
        gaps=[],
        reach_demoted={},
        case_reached=("missing", {}, 0),
    )
    statuses = {
        str(row["upstream_path"]): str(row["status"]) for row in table["files"]
    }
    assert statuses["star/private/hydro_eqns.f90"] == "partial"
    assert statuses["star/private/hydro_riemann.f90"] == "full"


def test_line_shift_invariance_preserves_rendered_outputs(
    tmp_path: pathlib.Path,
) -> None:
    """Line shifts keep TOML/Markdown byte-identical while gate keeps lines."""
    _write_snapshot(tmp_path, {505: "open"})
    _write_manifest(
        tmp_path,
        "[[files]]\n"
        'upstream_path = "star/private/hydro_eqns.f90"\n'
        'module = "star"\n'
        "upstream_lines = 40\n"
        'upstream_sha256 = "0000"\n'
        'spyres_files = ["crates/spyres-star/src/hydro/eqns.rs"]\n'
        "[files.routine_map]\n"
        '"eval_eqns" = "crates/spyres-star/src/hydro/eqns.rs::step_eqns"\n',
    )
    _write_declarations(
        tmp_path,
        "[[entries]]\n"
        'id = "star::hydro::branch_alpha"\n'
        'crate = "spyres-star"\n'
        'symbol = "helper_alpha"\n'
        'literal_fragment = "alpha not ported"\n'
        'classification = "unported_branch"\n'
        'issue = "#505"\n'
        'manifest_files = ["star/private/hydro_eqns.f90"]\n'
        'manifest_policy = "must_mark_partial"\n'
        'manifest_routines = ["star/private/hydro_eqns.f90::eval_eqns"]\n',
    )
    body = (
        "/// Advisory stale not ported comment.\n"
        "pub fn helper_alpha() -> Result<(), String> {\n"
        '    Err(String::from("alpha not ported"))\n'
        "}\n"
        "pub fn helper_undeclared() -> Result<(), String> {\n"
        '    Err(String::from("undeclared branch not ported"))\n'
        "}\n"
    )
    _write_file(tmp_path, "crates/spyres-star/src/hydro/eqns.rs", body)
    before = ub.analyze_repo(tmp_path)
    toml_before = ub.render_toml(before)
    md_before = ub.render_markdown(before)
    errs_before = ub.gate_errors(before, fail_on_full_mismatch=True)
    assert "eqns.rs:6" in "\n".join(errs_before)

    _write_file(
        tmp_path,
        "crates/spyres-star/src/hydro/eqns.rs",
        "\n" * 15 + body,
    )
    after = ub.analyze_repo(tmp_path)
    assert ub.render_toml(after) == toml_before
    assert ub.render_markdown(after) == md_before
    assert "line =" not in toml_before
    assert "eqns.rs:" not in md_before
    errs_after = ub.gate_errors(after, fail_on_full_mismatch=True)
    assert "eqns.rs:21" in "\n".join(errs_after)


def test_real_repo_unported_branches_gate() -> None:
    """Live repository passes --check --fail-on-full-mismatch cleanly."""
    rc = render_unported_branches.main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--check",
            "--fail-on-full-mismatch",
        ]
    )
    assert rc == 0
