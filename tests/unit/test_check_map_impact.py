# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and CLI tests for ``scripts/ci/check_map_impact.py`` (#1837)."""

from __future__ import annotations

import importlib.util
import io
import pathlib
import sys
from typing import Any

import pytest

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "check_map_impact.py"


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "check_map_impact_under_test", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    map_dir = tmp_path / "benchmarks" / "migration_map"
    map_dir.mkdir(parents=True)
    for name in (
        "controls.toml",
        "controls_kap.toml",
        "fields.toml",
        "routines.toml",
        "routines_eos.toml",
        "routines_kap.toml",
    ):
        (map_dir / name).write_text("schema_version = 1\nrows = []\n")
    (map_dir / "README.md").write_text("# Migration map\n")
    (
        tmp_path / "benchmarks" / "migration_map_evidence_allowlist.toml"
    ).write_text("fragments = []\n")
    (
        tmp_path / "benchmarks" / "migration_map_unevidenced_ratchet.toml"
    ).write_text("schema_version = 1\n")
    return tmp_path


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("benchmarks/migration_map/controls.toml", True),
        ("benchmarks/migration_map/README.md", True),
        ("benchmarks/migration_map_evidence_allowlist.toml", True),
        ("benchmarks/migration_map_unevidenced_ratchet.toml", True),
        ("crates/spyres-star/src/lib.rs", True),
        ("crates/spyres-star/src/controls/mod.rs", True),
        ("src/spyres/migrate/cli.py", True),
        ("src/spyres/cli.py", True),
        ("crates/spyres-star/tests/foo.rs", False),
        ("crates/spyres-star/Cargo.toml", False),
        ("docs/guides/inlists-and-models.md", False),
        ("tests/unit/test_check_map_impact.py", False),
        (".github/workflows/map-impact.yml", False),
    ],
)
def test_is_map_impact_trigger_matches_expected_paths(
    path: str, expected: bool
) -> None:
    """Only map, allowlist, crate src/, and src/spyres/ paths trigger."""
    mod = _load_script()
    assert mod.is_map_impact_trigger(path) is expected


def test_triggering_pr_rejects_missing_template_fenced_and_duplicate_trailers(
    tmp_path: pathlib.Path,
) -> None:
    """Missing, untouched comment, fenced, commented, and duplicate fail."""
    mod = _load_script()
    repo = _make_repo(tmp_path)
    paths = ["crates/spyres-star/src/lib.rs"]

    assert not mod.check_map_impact(paths, "", repo_root=repo).ok
    assert not mod.check_map_impact(
        paths,
        "Closes #1\nMap-Impact: <!-- none | <fragment>: <summary> -->\n",
        repo_root=repo,
    ).ok
    assert not mod.check_map_impact(
        paths,
        "```markdown\nMap-Impact: none\n```\n",
        repo_root=repo,
    ).ok
    assert not mod.check_map_impact(
        paths,
        "~~~text\nMap-Impact: none\n~~~\n",
        repo_root=repo,
    ).ok
    assert not mod.check_map_impact(
        paths,
        "<!--\nMap-Impact: none\n-->\n",
        repo_root=repo,
    ).ok
    assert not mod.check_map_impact(
        paths,
        "Map-Impact: none\nMap-Impact: none (duplicate)\n",
        repo_root=repo,
    ).ok


def test_none_form_passes_without_map_diff_and_rejects_bad_or_contradictory(
    tmp_path: pathlib.Path,
) -> None:
    """Valid none forms pass; empty/placeholder reasons and map diffs fail."""
    mod = _load_script()
    repo = _make_repo(tmp_path)
    code_paths = ["crates/spyres-star/src/lib.rs"]

    for body in (
        "Map-Impact: none",
        "Map-Impact: NONE",
        "Map-Impact: none (internal refactor only)",
        "Map-Impact: none: no schema or control changes",
        "Map-Impact: none - comment tweak only",
        "Map-Impact: none <!-- trailing comment -->",
    ):
        res = mod.check_map_impact(code_paths, body, repo_root=repo)
        assert res.ok, f"expected pass for {body!r}: {res.errors}"

    for bad in (
        "Map-Impact: none ()",
        "Map-Impact: none:   ",
        "Map-Impact: none - <reason>",
        "Map-Impact: none (TBD)",
        "Map-Impact: none (TODO)",
        "Map-Impact: none (N/A)",
        "Map-Impact: none (...)",
        "Map-Impact: <fragment>: updated row",
    ):
        assert not mod.check_map_impact(code_paths, bad, repo_root=repo).ok

    assert not mod.check_map_impact(
        ["benchmarks/migration_map/controls.toml"],
        "Map-Impact: none",
        repo_root=repo,
    ).ok
    assert not mod.check_map_impact(
        ["benchmarks/migration_map/README.md"],
        "Map-Impact: none (docs only)",
        repo_root=repo,
    ).ok
    assert not mod.check_map_impact(
        ["benchmarks/migration_map_evidence_allowlist.toml"],
        "Map-Impact: none",
        repo_root=repo,
    ).ok


def test_fragment_targets_accept_stem_filename_path_glob_aggregate_allowlist(
    tmp_path: pathlib.Path,
) -> None:
    """All valid fragment target forms pass when matching changed map files."""
    mod = _load_script()
    repo = _make_repo(tmp_path)

    cases = [
        (
            ["benchmarks/migration_map/controls.toml"],
            "Map-Impact: controls: add initial_mass note",
        ),
        (
            ["benchmarks/migration_map/controls.toml"],
            "Map-Impact: controls.toml: add initial_mass note",
        ),
        (
            ["benchmarks/migration_map/controls.toml"],
            "Map-Impact: benchmarks/migration_map/controls.toml: add row",
        ),
        (
            [
                "benchmarks/migration_map/controls.toml",
                "benchmarks/migration_map/fields.toml",
            ],
            "Map-Impact: controls: add row; fields: update mapping",
        ),
        (
            [
                "benchmarks/migration_map/controls.toml",
                "benchmarks/migration_map/fields.toml",
            ],
            "Map-Impact: controls: add row, fields: update mapping",
        ),
        (
            [
                "benchmarks/migration_map/routines_eos.toml",
                "benchmarks/migration_map/routines_kap.toml",
            ],
            "Map-Impact: routines_*.toml: refresh line refs",
        ),
        (
            [
                "benchmarks/migration_map/controls.toml",
                "benchmarks/migration_map_evidence_allowlist.toml",
            ],
            "Map-Impact: benchmarks/migration_map: refresh; allowlist: lower",
        ),
        (
            ["benchmarks/migration_map/controls.toml"],
            "Map-Impact: migration_map: update controls entry",
        ),
        (
            ["benchmarks/migration_map_evidence_allowlist.toml"],
            (
                "Map-Impact: "
                "benchmarks/migration_map_evidence_allowlist.toml: trim"
            ),
        ),
        (
            ["benchmarks/migration_map_unevidenced_ratchet.toml"],
            "Map-Impact: ratchet: lower unevidenced ceiling",
        ),
        (
            [
                "benchmarks/migration_map/controls.toml",
                "benchmarks/migration_map_unevidenced_ratchet.toml",
            ],
            "Map-Impact: benchmarks/migration_map: refresh; "
            "benchmarks/migration_map_unevidenced_ratchet.toml: lower",
        ),
    ]
    for paths, body in cases:
        res = mod.check_map_impact(paths, body, repo_root=repo)
        assert res.ok, f"expected pass for {paths} / {body!r}: {res.errors}"


def test_fragment_targets_fail_closed_on_uncovered_unmodified_or_unknown(
    tmp_path: pathlib.Path,
) -> None:
    """Uncovered diffs, unmodified claims, empty globs, and typos fail."""
    mod = _load_script()
    repo = _make_repo(tmp_path)

    bad_cases = [
        (
            [
                "benchmarks/migration_map/controls.toml",
                "benchmarks/migration_map/fields.toml",
            ],
            "Map-Impact: controls: add row",
            "not covered",
        ),
        (
            ["crates/spyres-star/src/lib.rs"],
            "Map-Impact: controls: claimed without diff",
            "did not change",
        ),
        (
            ["benchmarks/migration_map/controls.toml"],
            "Map-Impact: controls: ok; fields: did not change",
            "did not change",
        ),
        (
            ["benchmarks/migration_map/controls.toml"],
            "Map-Impact: routines_*.toml: no match",
            "zero changed",
        ),
        (
            ["benchmarks/migration_map/controls.toml"],
            "Map-Impact: nonexistent_frag: bad target",
            "does not match any existing fragment",
        ),
        (
            ["benchmarks/migration_map/controls.toml"],
            "Map-Impact: controls: TBD",
            "placeholder",
        ),
        (
            ["benchmarks/migration_map/controls.toml"],
            "Map-Impact: controls: updated; ",
            "empty clause",
        ),
        (
            ["benchmarks/migration_map/controls.toml"],
            "Map-Impact: controls without colon",
            "missing '<target>: <summary>' colon",
        ),
    ]
    for paths, body, needle in bad_cases:
        res = mod.check_map_impact(paths, body, repo_root=repo)
        assert not res.ok
        assert needle in " ".join(res.errors), res.errors


def test_converter_and_extras_targets_require_migrate_diff(
    tmp_path: pathlib.Path,
) -> None:
    """converter and extras require changes under src/spyres/migrate/."""
    mod = _load_script()
    repo = _make_repo(tmp_path)

    assert mod.check_map_impact(
        ["src/spyres/migrate/convert.py"],
        "Map-Impact: converter: handle new key",
        repo_root=repo,
    ).ok
    assert mod.check_map_impact(
        ["src/spyres/migrate/extras_skeleton.py"],
        "Map-Impact: extras: add stub field",
        repo_root=repo,
    ).ok
    assert not mod.check_map_impact(
        ["src/spyres/cli.py"],
        "Map-Impact: converter: no migrate diff",
        repo_root=repo,
    ).ok
    assert not mod.check_map_impact(
        ["crates/spyres-star/src/lib.rs"],
        "Map-Impact: extras: no migrate diff",
        repo_root=repo,
    ).ok
    # converter does not cover a changed map file.
    assert not mod.check_map_impact(
        [
            "src/spyres/migrate/convert.py",
            "benchmarks/migration_map/controls.toml",
        ],
        "Map-Impact: converter: update converter only",
        repo_root=repo,
    ).ok


def test_non_triggering_pr_and_cli_edge_cases(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cover non-triggering PRs, empty paths, stdin, env body, non-PR event."""
    mod = _load_script()
    repo = _make_repo(tmp_path)

    # Non-triggering PRs pass with 0 or valid trailer; fail on duplicate/empty.
    non_trig = ["docs/guides/inlists-and-models.md"]
    assert mod.check_map_impact(non_trig, "", repo_root=repo).ok
    assert mod.check_map_impact(non_trig, "Map-Impact: none", repo_root=repo).ok
    assert not mod.check_map_impact(
        non_trig,
        "Map-Impact: <!-- none | <fragment>: <summary> -->",
        repo_root=repo,
    ).ok
    assert not mod.check_map_impact(
        non_trig,
        "Map-Impact: none\nMap-Impact: none",
        repo_root=repo,
    ).ok

    # Non-pull_request event exits 0 without reading files.
    rc_push = mod.main(
        [
            "--event",
            "push",
            "--paths-file",
            str(tmp_path / "missing.txt"),
            "--body-env",
            "MISSING_BODY_VAR",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc_push == 0
    assert "skipped" in capsys.readouterr().out

    # Empty paths file fails closed.
    empty_paths = tmp_path / "empty.txt"
    empty_paths.write_text("\n\n", encoding="utf-8")
    body_file = tmp_path / "body.md"
    body_file.write_text("Map-Impact: none\n", encoding="utf-8")
    rc_empty = mod.main(
        [
            "--paths-file",
            str(empty_paths),
            "--body-file",
            str(body_file),
            "--repo-root",
            str(repo),
        ]
    )
    assert rc_empty == 1
    assert "empty" in capsys.readouterr().err

    # Unset body env var on triggering PR fails closed.
    trig_paths = tmp_path / "trig.txt"
    trig_paths.write_text("src/spyres/cli.py\n", encoding="utf-8")
    monkeypatch.delenv("TEST_PR_BODY", raising=False)
    rc_unset = mod.main(
        [
            "--paths-file",
            str(trig_paths),
            "--body-env",
            "TEST_PR_BODY",
            "--repo-root",
            str(repo),
        ]
    )
    assert rc_unset == 1
    assert "no Map-Impact: line" in capsys.readouterr().err

    # Live repo root with stdin paths and env var succeeds.
    monkeypatch.setattr("sys.stdin", io.StringIO("src/spyres/cli.py\n"))
    monkeypatch.setenv("TEST_PR_BODY", "Map-Impact: none (docs/check)\n")
    rc_ok = mod.main(
        [
            "--paths-file",
            "-",
            "--body-env",
            "TEST_PR_BODY",
            "--repo-root",
            str(REPO_ROOT),
        ]
    )
    assert rc_ok == 0
    assert "accepted" in capsys.readouterr().out
