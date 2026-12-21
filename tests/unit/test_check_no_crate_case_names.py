# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and live-repo tests for ``check_no_crate_case_names.py``."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from typing import Any

import pytest

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "audit" / "check_no_crate_case_names.py"


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "check_no_crate_case_names_under_test", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_repo(
    root: pathlib.Path,
    *,
    rs_body: str,
    cargo_extra: str = "",
) -> pathlib.Path:
    manifest_dir = root / "benchmarks" / "history_harness"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "case_manifest.toml").write_text(
        "\n".join(
            [
                "[[cases]]",
                'suite = "star"',
                'case = "synth_case_alpha"',
                "",
                "[[cases]]",
                'suite = "binary"',
                'case = "evolve_both_stars"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    keys_dir = root / "crates" / "spyres-schema" / "data"
    keys_dir.mkdir(parents=True, exist_ok=True)
    (keys_dir / "mesa_26_4_1_namelist_keys.txt").write_text(
        "evolve_both_stars\n", encoding="utf-8"
    )
    crate_dir = root / "crates" / "spyres-demo"
    src_dir = crate_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (crate_dir / "Cargo.toml").write_text(
        '[package]\nname = "spyres-demo"\nversion = "0.1.0"\n'
        'edition = "2021"\n' + cargo_extra,
        encoding="utf-8",
    )
    (src_dir / "lib.rs").write_text(rs_body, encoding="utf-8")
    return root


def test_live_repository_passes_zero_case_name_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Live repository has zero violations and all allowlist entries hit."""
    mod = _load_script()
    exit_code = mod.main(["--check"])
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    assert "OK: 0 violations across" in captured.out
    assert "106 manifest cases" in captured.out
    assert "accreted_material_j=" in captured.out
    assert "evolve_both_stars=" in captured.out


def test_forbidden_case_literals_fail_with_remediation(
    tmp_path: pathlib.Path,
) -> None:
    """Exact case, suite/case, raw string, and test_suite/<case> paths fail."""
    mod = _load_script()
    rs_body = "\n".join(
        [
            "pub fn f() -> [&'static str; 4] {",
            '    let _ctrl = "evolve_both_stars";',
            "    [",
            '        "synth_case_alpha",',
            '        "star/synth_case_alpha",',
            '        r#"star/test_suite/synth_case_alpha/inlist"#,',
            '        "ok_identifier_not_a_case",',
            "    ]",
            "}",
        ]
    )
    repo = _write_synthetic_repo(tmp_path, rs_body=rs_body)
    report = mod.check_repository(
        repo,
        allowlist={"evolve_both_stars": "MESA binary_job control name"},
    )
    assert not report.ok
    assert [v.kind for v in report.violations] == [
        "forbidden_case_literal",
        "forbidden_suite_case_literal",
        "forbidden_test_suite_path",
    ]
    assert [v.line for v in report.violations] == [4, 5, 6]
    assert report.allowlist_hits == {"evolve_both_stars": 1}
    for violation in report.violations:
        rendered = violation.format_text()
        assert "crates/spyres-demo/src/lib.rs:" in rendered
        assert "star/synth_case_alpha" in rendered
        assert "examples/extras/" in rendered


def test_comments_and_cfg_test_blocks_are_excluded_without_masking_code(
    tmp_path: pathlib.Path,
) -> None:
    """Comments and inline cfg(test) blocks skip; code outside still scans."""
    mod = _load_script()
    rs_body = "\n".join(
        [
            "// Provenance: star/test_suite/synth_case_alpha/inlist",
            '/* nested /* "synth_case_alpha" */ comment */',
            'pub const CTRL: &str = "evolve_both_stars";',
            "#[cfg(test)]",
            '#[path = "synth_case_alpha_tests.rs"]',
            "mod tests {",
            '    const OK: &str = "synth_case_alpha";',
            "    #[test]",
            "    fn t() {",
            "        let _brace = '{';",
            "        let _s = OK;",
            "    }",
            "}",
            "pub fn after_test_mod() -> &'static str {",
            '    "synth_case_alpha"',
            "}",
        ]
    )
    repo = _write_synthetic_repo(tmp_path, rs_body=rs_body)
    report = mod.check_repository(
        repo,
        allowlist={"evolve_both_stars": "MESA binary_job control name"},
    )
    assert not report.ok
    assert len(report.violations) == 1
    assert report.violations[0].line == 15
    assert report.violations[0].literal == "synth_case_alpha"


def test_allowed_colliding_control_passes_and_stale_allowlist_fails(
    tmp_path: pathlib.Path,
) -> None:
    """Allowlisted colliding control passes; unused allowlist entry fails."""
    mod = _load_script()
    repo_ok = _write_synthetic_repo(
        tmp_path / "ok",
        rs_body='pub const K: &str = "evolve_both_stars";\n',
    )
    ok_report = mod.check_repository(
        repo_ok,
        allowlist={"evolve_both_stars": "MESA binary_job control name"},
    )
    assert ok_report.ok
    assert ok_report.allowlist_hits == {"evolve_both_stars": 1}

    repo_stale = _write_synthetic_repo(
        tmp_path / "stale",
        rs_body='pub const K: &str = "other";\n',
    )
    stale_report = mod.check_repository(
        repo_stale,
        allowlist={"evolve_both_stars": "MESA binary_job control name"},
    )
    assert not stale_report.ok
    assert [v.kind for v in stale_report.violations] == [
        "stale_allowlist_entry"
    ]


def test_examples_extras_cargo_dependency_fails(
    tmp_path: pathlib.Path,
) -> None:
    """A Cargo.toml referencing examples/extras fails."""
    mod = _load_script()
    repo = _write_synthetic_repo(
        tmp_path,
        rs_body='pub const K: &str = "evolve_both_stars";\n',
        cargo_extra=(
            "\n[dev-dependencies]\n"
            'spyres-ex = { path = "../../examples/extras" }\n'
        ),
    )
    report = mod.check_repository(
        repo,
        allowlist={"evolve_both_stars": "MESA binary_job control name"},
    )
    assert not report.ok
    assert [v.kind for v in report.violations] == ["forbidden_dependency"]
    assert report.violations[0].path == "crates/spyres-demo/Cargo.toml"
    assert report.violations[0].line == 7
    assert "examples/extras/" in report.violations[0].format_text()


def test_allowlist_entry_missing_from_namelist_keys_fails(
    tmp_path: pathlib.Path,
) -> None:
    """Allowlist entries not present in mesa_26_4_1_namelist_keys.txt fail."""
    mod = _load_script()
    repo = _write_synthetic_repo(
        tmp_path,
        rs_body='pub const K: &str = "synth_case_alpha";\n',
    )
    report = mod.check_repository(
        repo,
        allowlist={"synth_case_alpha": "bogus entry"},
    )
    assert not report.ok
    assert [v.kind for v in report.violations] == ["invalid_allowlist_entry"]
