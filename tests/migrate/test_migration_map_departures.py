# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for v0.3.0 departure-row schema validation (#2209, §6)."""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from spyres.migrate import check, schema, store


def _base_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "dep-001",
        "kind": "new_algorithm",
        "mechanism": "Replace solver damping rule with trust-region step.",
        "status": "proposed",
        "controls": ["newton_target"],
        "outputs": ["log_L", "log_Teff"],
        "evidence": ["ledger:exp-001"],
    }
    row.update(overrides)
    return row


def _write_frag(
    tmp_path: pathlib.Path, filename: str, text: str
) -> pathlib.Path:
    map_dir = tmp_path / "map"
    map_dir.mkdir(exist_ok=True)
    path = map_dir / filename
    path.write_text(text, encoding="utf-8")
    return map_dir


def test_repo_departures_toml_is_valid_and_empty() -> None:
    map_dir = store.default_map_dir()
    loaded = store.load_migration_map(map_dir)
    assert "departures.toml" in loaded.files
    assert loaded.departures == ()
    report = check.check_migration_map(map_dir, store.default_repo_root())
    assert report.ok, report.errors
    assert report.departure_count == 0
    assert report.to_dict()["departure_count"] == 0


@pytest.mark.parametrize(
    "kind",
    [
        "new_algorithm",
        "changed_control",
        "fixed_upstream_bug",
        "different_default",
    ],
)
def test_parse_departure_accepts_all_valid_kinds(kind: str) -> None:
    entry, errors = schema.parse_departure_mapping(
        _base_row(kind=kind), origin="departures.toml#departures[0]"
    )
    assert errors == []
    assert entry is not None
    assert entry.kind.value == kind


@pytest.mark.parametrize("status", ["proposed", "rejected", "retired"])
def test_parse_departure_accepts_non_approved_statuses(status: str) -> None:
    entry, errors = schema.parse_departure_mapping(
        _base_row(status=status, evidence=[]),
        origin="departures.toml#departures[0]",
    )
    assert errors == []
    assert entry is not None
    assert entry.status.value == status


def test_parse_departure_accepts_approved_with_batch_and_evidence() -> None:
    entry, errors = schema.parse_departure_mapping(
        _base_row(
            status="approved",
            approval_batch="batch-2206-1",
            evidence=["scorecard:sb12", "ledger:exp-042"],
            deferred_issue=2058,
            notes="Approved after matched-resolution check.",
        ),
        origin="departures.toml#departures[0]",
    )
    assert errors == []
    assert entry is not None
    assert entry.approval_batch == "batch-2206-1"
    assert entry.deferred_issue == 2058
    assert entry.notes == "Approved after matched-resolution check."


def test_parse_departure_accepts_live_experiment_flag() -> None:
    entry, errors = schema.parse_departure_mapping(
        _base_row(
            experiment_flag="use_fast_newton",
            experiment_expiry="2027-03-01",
            ledger_id="exp-099",
        ),
        origin="departures.toml#departures[0]",
    )
    assert errors == []
    assert entry is not None
    assert entry.experiment_flag == "use_fast_newton"
    assert entry.experiment_expiry == "2027-03-01"
    assert entry.ledger_id == "exp-099"


@pytest.mark.parametrize(
    ("overrides", "expected_substr"),
    [
        ({"unknown_key": 1}, "unknown field"),
        ({"id": ""}, "must not be empty"),
        ({"id": "   "}, "must not be empty"),
        ({"mechanism": "  "}, "must not be empty"),
        ({"id": 123}, "must be str"),
        ({"kind": "bogus_kind"}, "invalid kind"),
        ({"status": "merged"}, "invalid status"),
        ({"controls": "newton_target"}, "must be a list of strings"),
        ({"controls": ["ok", 42]}, "must be str"),
        ({"outputs": ["   "]}, "must not be empty"),
        ({"evidence": "ledger:1"}, "must be a list of strings"),
        ({"status": "approved"}, "approval_batch"),
        ({"status": "approved", "approval_batch": "  "}, "approval_batch"),
        (
            {"status": "approved", "approval_batch": "b1", "evidence": []},
            "non-empty 'evidence'",
        ),
        (
            {"experiment_flag": "exp_a", "ledger_id": "l1"},
            "experiment_expiry",
        ),
        (
            {"experiment_flag": "exp_a", "experiment_expiry": "2027-01-01"},
            "ledger_id",
        ),
        ({"experiment_flag": True}, "must be str"),
        ({"deferred_issue": 0}, "positive int"),
        ({"deferred_issue": -3}, "positive int"),
        ({"deferred_issue": True}, "positive int"),
        ({"deferred_issue": "2058"}, "positive int"),
        ({"notes": "   "}, "whitespace-only"),
    ],
)
def test_parse_departure_rejects_malformed_rows(
    overrides: dict[str, Any], expected_substr: str
) -> None:
    entry, errors = schema.parse_departure_mapping(
        _base_row(**overrides), origin="departures.toml#departures[0]"
    )
    assert entry is None
    assert any(expected_substr in err for err in errors), errors


def test_parse_departure_rejects_missing_required_fields() -> None:
    entry, errors = schema.parse_departure_mapping(
        {"id": "dep-only"}, origin="departures.toml#departures[0]"
    )
    assert entry is None
    assert any("missing required field" in err for err in errors), errors


def test_store_rejects_duplicate_departure_ids_and_mixed_stems(
    tmp_path: pathlib.Path,
) -> None:
    dup_dir = _write_frag(
        tmp_path,
        "departures.toml",
        """
schema_version = 1

[[departures]]
id = "dep-Dup"
kind = "new_algorithm"
mechanism = "First."
status = "proposed"
controls = []
outputs = []
evidence = []

[[departures]]
id = "dep-dup"
kind = "different_default"
mechanism = "Second."
status = "proposed"
controls = []
outputs = []
evidence = []
""",
    )
    loaded, errs = store.load_migration_map_with_errors(
        dup_dir, include_routines=False
    )
    assert loaded is None
    assert any("duplicate departure id" in e for e in errs), errs

    mix_dir = tmp_path / "mix"
    mix_dir.mkdir()
    (mix_dir / "departures.toml").write_text(
        """
schema_version = 1

[[rows]]
kind = "field"
mesa_name = "star_age"
mesa_source = "star/public/star_data_step_work.inc:1"
rust_target = ""
python_name = ""
status = "unimplemented"
transform = ""
evidence = ""
issues = ["#1"]
""",
        encoding="utf-8",
    )
    loaded_mix, errs_mix = store.load_migration_map_with_errors(
        mix_dir, include_routines=False
    )
    assert loaded_mix is None
    assert any("cannot contain 'rows'" in e for e in errs_mix), errs_mix
