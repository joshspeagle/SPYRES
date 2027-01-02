# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for migration-map departure schema and ledger checks (#2209)."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from spyres.lab import ledger as lg
from spyres.migrate import check, cli, schema, store

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _make_mini_map(
    tmp_path: pathlib.Path,
    departures_toml: str,
    *,
    departures_filename: str = "departures.toml",
) -> tuple[pathlib.Path, pathlib.Path]:
    repo = tmp_path / "repo"
    rust_file = repo / "crates" / "spyres-star" / "src" / "lib.rs"
    rust_file.parent.mkdir(parents=True)
    rust_file.write_text("pub fn mesh_delta_coeff() {}\n", encoding="utf-8")

    manifest = repo / "benchmarks" / "history_harness" / "case_manifest.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '[[cases]]\nsuite = "star"\ncase = "timing"\n',
        encoding="utf-8",
    )

    map_dir = repo / "benchmarks" / "migration_map"
    map_dir.mkdir(parents=True)
    (map_dir / "controls.toml").write_text(
        "schema_version = 1\n"
        "[[rows]]\n"
        'kind = "control"\n'
        'namelist = "controls"\n'
        'mesa_name = "mesh_delta_coeff"\n'
        'mesa_source = "star/defaults/controls.defaults:1"\n'
        'rust_target = "crates/spyres-star/src/lib.rs::mesh_delta_coeff"\n'
        'python_name = "controls.mesh_delta_coeff"\n'
        'status = "ported"\n'
        'transform = "identity"\n'
        'evidence = "case:star/timing"\n'
        "issues = []\n",
        encoding="utf-8",
    )
    (map_dir / "routines.toml").write_text(
        "schema_version = 1\n"
        "[[rows]]\n"
        'kind = "routine"\n'
        'mesa_name = "star/private/mesh_adjust.f90::remesh_model"\n'
        'mesa_source = "star/private/mesh_adjust.f90:10"\n'
        'rust_target = "crates/spyres-star/src/lib.rs::mesh_delta_coeff"\n'
        'python_name = ""\n'
        'status = "ported"\n'
        'transform = "identity"\n'
        'evidence = "case:star/timing"\n'
        "issues = []\n",
        encoding="utf-8",
    )
    (map_dir / departures_filename).write_text(
        departures_toml, encoding="utf-8"
    )
    return (map_dir, repo)


def _dep_block(**overrides: object) -> str:
    data: dict[str, object] = {
        "id": "dep-001",
        "kind": "physics",
        "migration_map_row": "control:controls:mesh_delta_coeff",
        "batch": "batch-1",
        "mechanism": "Adaptive remeshing predicate differs from MESA 26.4.1",
        "affected_controls": ["controls.mesh_delta_coeff"],
        "affected_outputs": ["num_zones"],
        "evidence": ["case:star/timing"],
        "approval_status": "approved",
        "approved_by": "project-lead",
        "mesa_shift": "dlogL=+0.0001 at matched Xc; adaptive remesh boundary",
        "physics_argument": "Conserves mass and internal energy per zone.",
        "algorithm_name": "spyres_adaptive_remesh",
    }
    data.update(overrides)
    lines = ["[[departures]]"]
    for key, val in data.items():
        if val is None:
            continue
        if isinstance(val, list):
            items = ", ".join(f'"{item}"' for item in val)
            lines.append(f"{key} = [{items}]")
        else:
            lines.append(f'{key} = "{val}"')
    return "\n".join(lines) + "\n"


def _make_reg(experiment: str = "exp-remesh-01") -> dict[str, Any]:
    request: dict[str, Any] = {
        "experiment": experiment,
        "hypothesis": "Adaptive remeshing stays within band with fewer zones",
        "arms": [{"name": "A", "description": "baseline"}],
        "metrics": [{"name": "wall_s", "description": "seconds"}],
        "kill_criterion": "stop if outside band",
        "author": "test-author",
    }
    return lg.make_registration(
        request, registered_at="2026-12-25T10:00:00.000000Z"
    )


def _write_jsonl(
    path: pathlib.Path, rows: list[dict[str, Any]]
) -> pathlib.Path:
    text = "".join(lg.canonical_json(row) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")
    return path


def test_repo_initial_departures_pass_with_zero_warnings() -> None:
    """Repo's initial ``departures.toml`` proposed rows pass cleanly."""
    map_dir = REPO_ROOT / "benchmarks" / "migration_map"
    report = check.check_migration_map(map_dir, REPO_ROOT)
    assert report.ok, report.errors
    assert report.warnings == ()
    assert report.departure_count >= 3
    payload = report.to_dict()
    assert payload["departure_count"] == report.departure_count
    assert payload["ledger_entries_checked"] == 0
    assert payload["ledger_error_count"] == 0
    loaded = store.load_migration_map(map_dir)
    for dep_id in (
        "dep-2239-approx21-capture-derivs",
        "dep-181-surf-avg-opacity",
        "dep-244-adjust1-roundoff-overshoot",
    ):
        row = loaded.get_departure(dep_id)
        assert row is not None
        assert row.approval_status == "proposed"


def test_cli_warns_when_no_ledger_given(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``spyres map check`` prints a notice when no ledger is passed."""
    map_dir, repo = _make_mini_map(
        tmp_path, "schema_version = 1\ndepartures = []\n"
    )
    rc = cli.main(
        [
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(repo),
            "--no-routines",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "no ledger given: 0 entries checked" in captured.err


def test_valid_departure_and_real_open_ledger_pass(
    tmp_path: pathlib.Path,
) -> None:
    """Approved and flagged departures pass against a real ledger file."""
    toml = (
        "schema_version = 1\n"
        + _dep_block()
        + _dep_block(
            id="dep-002",
            approval_status="proposed",
            evidence=[],
            flag_name="exp_fast_remesh",
            flag_expires="v0.3.0",
            ledger_id="exp-remesh-01",
            deferred_issue="#2209",
        )
    )
    map_dir, repo = _make_mini_map(tmp_path, toml)
    ledger_file = _write_jsonl(tmp_path / "ledger.jsonl", [_make_reg()])

    report = check.check_migration_map(
        map_dir,
        repo,
        include_routines=False,
        ledger_path=ledger_file,
    )
    assert report.ok, report.errors
    assert report.departure_count == 2
    assert report.ledger_entries_checked == 1
    assert report.ledger_error_count == 0

    loaded = store.load_migration_map(map_dir, include_routines=False)
    assert loaded.get_departure("DEP-002") is not None


def test_departure_schema_rejects_malformed_and_policy_violations(
    tmp_path: pathlib.Path,
) -> None:
    """Malformed rows, duplicate ids, routine reuse, and flags fail closed."""
    cases = [
        (
            "missing batch",
            "schema_version = 1\n" + _dep_block(batch=None),
            "missing required field",
        ),
        (
            "missing approval_status",
            "schema_version = 1\n" + _dep_block(approval_status=None),
            "missing required field",
        ),
        (
            "unknown field",
            "schema_version = 1\n" + _dep_block(unexpected_key="oops"),
            "unknown field(s)",
        ),
        (
            "missing mechanism",
            "schema_version = 1\n" + _dep_block(mechanism=None),
            "missing required field",
        ),
        (
            "bad approval_status",
            "schema_version = 1\n" + _dep_block(approval_status="draft"),
            "invalid approval_status",
        ),
        (
            "approved without evidence",
            "schema_version = 1\n" + _dep_block(evidence=[]),
            "must be non-empty when approval_status == 'approved'",
        ),
        (
            "approved without approved_by",
            "schema_version = 1\n" + _dep_block(approved_by=None),
            (
                "'approved_by' must be non-empty when "
                "approval_status == 'approved'"
            ),
        ),
        (
            "approved without mesa_shift",
            "schema_version = 1\n" + _dep_block(mesa_shift=None),
            (
                "'mesa_shift' must be non-empty when "
                "approval_status == 'approved'"
            ),
        ),
        (
            "blank mesa_shift",
            "schema_version = 1\n" + _dep_block(mesa_shift="   "),
            "'mesa_shift' must be non-empty when approval_status == 'approved'",
        ),
        (
            "missing kind",
            "schema_version = 1\n" + _dep_block(kind=None),
            "missing required field(s): ['kind']",
        ),
        (
            "unknown kind",
            "schema_version = 1\n" + _dep_block(kind="other"),
            "invalid departure kind 'other'",
        ),
        (
            "approved physics departure without an argument",
            "schema_version = 1\n"
            + _dep_block(kind="physics", physics_argument=None),
            "'physics_argument' must be non-empty when a departure of kind",
        ),
        (
            "blank physics_argument",
            "schema_version = 1\n" + _dep_block(physics_argument="   "),
            "'physics_argument' must not be whitespace-only",
        ),
        (
            "bad deferred_issue",
            "schema_version = 1\n" + _dep_block(deferred_issue="not-an-issue"),
            "issue",
        ),
        (
            "bad flag_expires",
            "schema_version = 1\n"
            + _dep_block(
                flag_name="f", ledger_id="exp-1", flag_expires="next-week"
            ),
            "invalid flag_expires",
        ),
        (
            "live flag missing ledger_id",
            "schema_version = 1\n"
            + _dep_block(flag_name="exp_flag", flag_expires="v0.3.0"),
            "requires a non-empty 'ledger_id'",
        ),
        (
            "live flag missing flag_expires",
            "schema_version = 1\n"
            + _dep_block(flag_name="exp_flag", ledger_id="exp-1"),
            "requires a non-empty 'flag_expires'",
        ),
        (
            "duplicate id",
            "schema_version = 1\n" + _dep_block() + _dep_block(id="DEP-001"),
            "duplicate departure id",
        ),
        (
            "unknown migration_map_row",
            "schema_version = 1\n"
            + _dep_block(migration_map_row="control:controls:does_not_exist"),
            "does not exist in the migration map",
        ),
        (
            "reuses upstream routine name",
            "schema_version = 1\n" + _dep_block(algorithm_name="remesh_model"),
            "reuses an upstream MESA routine name",
        ),
    ]
    for label, text, needle in cases:
        sub = tmp_path / label.replace(" ", "_")
        map_dir, repo = _make_mini_map(sub, text)
        report = check.check_migration_map(
            map_dir, repo, include_routines=False
        )
        assert not report.ok, label
        assert any(needle in err for err in report.errors), (
            label,
            report.errors,
        )


def test_real_ledger_rejects_broken_hash_unknown_field_and_unregistered(
    tmp_path: pathlib.Path,
) -> None:
    """Real ``spyres.lab.ledger`` rejects bad hash, extra key, missing exp."""
    flagged_dir, flagged_repo = _make_mini_map(
        tmp_path / "flagged",
        "schema_version = 1\n"
        + _dep_block(
            approval_status="proposed",
            evidence=[],
            flag_name="exp_live",
            flag_expires="2027-01-31",
            ledger_id="exp-remesh-01",
        ),
    )

    # 1. Broken hash on registration row -> not open & ledger error.
    tampered = _make_reg("exp-remesh-01")
    tampered["hypothesis"] = "tampered after hashing"
    bad_hash_file = _write_jsonl(tmp_path / "bad_hash.jsonl", [tampered])
    r_hash = check.check_migration_map(
        flagged_dir,
        flagged_repo,
        include_routines=False,
        ledger_path=bad_hash_file,
    )
    assert not r_hash.ok
    assert r_hash.ledger_error_count >= 1
    assert any("not a registered experiment" in e for e in r_hash.errors)

    # 2. Unknown field in ledger JSONL row.
    extra = _make_reg("exp-remesh-01")
    extra["unexpected_field"] = "nope"
    extra_file = tmp_path / "extra_field.jsonl"
    extra_file.write_text(
        json.dumps(extra, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    r_extra = check.check_migration_map(
        flagged_dir,
        flagged_repo,
        include_routines=False,
        ledger_path=extra_file,
    )
    assert not r_extra.ok
    assert r_extra.ledger_error_count >= 1

    # 3. Valid ledger holding a different experiment -> missing open entry.
    other_file = _write_jsonl(
        tmp_path / "other.jsonl", [_make_reg("exp-other")]
    )
    r_other = check.check_migration_map(
        flagged_dir,
        flagged_repo,
        include_routines=False,
        ledger_path=other_file,
    )
    assert not r_other.ok
    assert r_other.ledger_error_count == 0
    assert any("not a registered experiment" in e for e in r_other.errors)

    # 4. Release mode rejects live flags and proposed departures.
    rel_report = check.check_migration_map(
        flagged_dir,
        flagged_repo,
        include_routines=False,
        release_mode=True,
    )
    assert not rel_report.ok
    assert any("forbidden at a release tag" in e for e in rel_report.errors)
    assert any("approval_status == 'proposed'" in e for e in rel_report.errors)


def test_departure_mixing_and_wrong_stem_rejected(
    tmp_path: pathlib.Path,
) -> None:
    """Mixing tables or using non-``departures*.toml`` stems fails closed."""
    mix_dir, mix_repo = _make_mini_map(
        tmp_path / "mix",
        "schema_version = 1\n"
        + _dep_block()
        + "[[rows]]\n"
        + 'kind = "field"\nmesa_name = "x"\n'
        + 'mesa_source = "star/defaults/controls.defaults:1"\n'
        + 'rust_target = ""\npython_name = ""\nstatus = "unused"\n'
        + 'transform = ""\nevidence = "case:star/timing"\nissues = []\n',
    )
    mix_report = check.check_migration_map(
        mix_dir, mix_repo, include_routines=False
    )
    assert not mix_report.ok
    assert any("cannot contain 'rows'" in e for e in mix_report.errors)

    wrong_dir, wrong_repo = _make_mini_map(
        tmp_path / "wrong_stem",
        "schema_version = 1\n" + _dep_block(),
        departures_filename="custom_deps.toml",
    )
    wrong_report = check.check_migration_map(
        wrong_dir, wrong_repo, include_routines=False
    )
    assert not wrong_report.ok
    assert any(
        "only allowed in departures*.toml" in e for e in wrong_report.errors
    )

    assert schema.parse_migration_map_row_key("control:controls:x") == (
        "control",
        "controls",
        "x",
    )
    assert schema.parse_migration_map_row_key("bad") is None
