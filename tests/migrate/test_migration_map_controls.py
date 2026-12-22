"""Invariant tests for MESA 26.4.1 namelist control coverage (#1818)."""

from __future__ import annotations

import collections
import json
import tomllib
from pathlib import Path

import pytest

from spyres.migrate.check import check_migration_map
from spyres.migrate.schema import EntryKind, MigrationStatus
from spyres.migrate.store import load_migration_map

pytestmark = pytest.mark.invariant

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_MAP_DIR = REPO_ROOT / "benchmarks" / "migration_map"
NAMELIST_KEYS_PATH = (
    REPO_ROOT
    / "crates"
    / "spyres-schema"
    / "data"
    / "mesa_26_4_1_namelist_keys.txt"
)
UNSUPPORTED_CONTROLS_PATH = (
    REPO_ROOT
    / "benchmarks"
    / "history_harness"
    / "unsupported_controls_26_4_1.json"
)

EXPECTED_NAMELIST_COUNTS: dict[str, int] = {
    "star_job": 455,
    "controls": 1448,
    "eos": 102,
    "kap": 51,
    "pgstar": 2984,
    "binary_job": 37,
    "binary_controls": 179,
    "pgbinary": 1330,
    "astero_search_controls": 154,
    "astero_pgstar_controls": 45,
    "colors": 12,
}


def _parse_namelist_keys(path: Path) -> dict[str, set[str]]:
    keys_by_section: dict[str, set[str]] = {}
    current_section: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = line[1:-1]
            keys_by_section[current_section] = set()
            continue
        if current_section is not None:
            keys_by_section[current_section].add(line.lower())
    return keys_by_section


def test_real_migration_map_passes_check() -> None:
    """Repository migration map passes all structural and Rust checks."""
    report = check_migration_map(REAL_MAP_DIR, REPO_ROOT)
    assert report.ok, f"Unexpected check errors: {report.errors}"
    assert report.errors == ()
    assert report.counts_by_kind[EntryKind.CONTROL] == 6797

    loaded = load_migration_map(REAL_MAP_DIR)
    assert loaded.get_control("controls", "initial_mass") is not None
    zbase = loaded.get_control("kap", "zbase")
    assert zbase is not None
    assert zbase.status is MigrationStatus.INERT_UNLESS_ENABLED
    assert zbase.read_when


def test_controls_bijective_with_mesa_26_4_1_namelist_keys() -> None:
    """Control rows match all 6,797 MESA 26.4.1 namelist keys 1-to-1."""
    keys_from_txt = _parse_namelist_keys(NAMELIST_KEYS_PATH)
    assert {sec: len(ks) for sec, ks in keys_from_txt.items()} == (
        EXPECTED_NAMELIST_COUNTS
    )

    loaded = load_migration_map(REAL_MAP_DIR)
    control_rows = loaded.by_kind(EntryKind.CONTROL)
    assert len(control_rows) == sum(EXPECTED_NAMELIST_COUNTS.values())

    loaded_keys: dict[str, set[str]] = {}
    for row in control_rows:
        bucket = loaded_keys.setdefault(row.namelist, set())
        key_lower = row.mesa_name.lower()
        assert key_lower not in bucket, (
            f"Duplicate control {row.namelist}::{row.mesa_name}"
        )
        bucket.add(key_lower)

    assert set(loaded_keys) == set(keys_from_txt)
    for sec, expected_keys in keys_from_txt.items():
        actual_keys = loaded_keys[sec]
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        assert actual_keys == expected_keys, (
            f"Mismatch in {sec}: missing={missing}, extra={extra}"
        )

    expected_shards: dict[str, set[str]] = {
        "controls.toml": {"controls"},
        "controls_star_job.toml": {"star_job"},
        "controls_micro.toml": {"eos", "kap", "colors"},
        "controls_binary.toml": {"binary_job", "binary_controls"},
        "controls_astero.toml": {
            "astero_search_controls",
            "astero_pgstar_controls",
        },
        "controls_pgstar.toml": {"pgstar"},
        "controls_pgbinary.toml": {"pgbinary"},
    }
    for filename, expected_secs in expected_shards.items():
        raw = tomllib.loads(
            (REAL_MAP_DIR / filename).read_text(encoding="utf-8")
        )
        found_secs = {str(item["namelist"]) for item in raw["rows"]}
        assert found_secs == expected_secs


def test_unsupported_controls_and_gating_invariants() -> None:
    """Audit entries, headless flags, and inert controls carry full metadata."""
    loaded = load_migration_map(REAL_MAP_DIR)
    audit = json.loads(UNSUPPORTED_CONTROLS_PATH.read_text(encoding="utf-8"))

    for item in audit.get("unsupported_controls", []):
        row = loaded.get_control(str(item["section"]), str(item["key"]))
        assert row is not None
        assert row.status in {
            MigrationStatus.UNIMPLEMENTED,
            MigrationStatus.PARTIAL,
            MigrationStatus.DEFERRED,
            MigrationStatus.UNUSED,
        }
        assert row.notes or row.evidence

    for item in audit["terminal_output_controls"]["keys"]:
        row = loaded.get_control(str(item["section"]), str(item["key"]))
        assert row is not None
        assert row.status is MigrationStatus.NOT_APPLICABLE
        assert row.evidence
        assert row.notes

    for item in audit["headless_plotting_issue_173"]["plotting_keys"]:
        row = loaded.get_control(str(item["section"]), str(item["key"]))
        assert row is not None
        assert row.status is MigrationStatus.HEADLESS_PLOTTING
        assert row.evidence

    use_other_e2 = loaded.get_control("binary_controls", "use_other_e2")
    assert use_other_e2 is not None
    assert use_other_e2.status is MigrationStatus.UNIMPLEMENTED
    assert "#1711" in use_other_e2.issues

    fill_nans = loaded.get_control("controls", "fill_arrays_with_nans")
    assert fill_nans is not None
    assert fill_nans.status is MigrationStatus.PARTIAL
    assert "#1704" in fill_nans.issues

    for row in loaded.by_kind(EntryKind.CONTROL):
        if row.status is MigrationStatus.INERT_UNLESS_ENABLED:
            assert row.read_when.strip(), (
                f"inert_unless_enabled missing read_when: "
                f"{row.namelist}::{row.mesa_name}"
            )
        if row.status in {
            MigrationStatus.PARTIAL,
            MigrationStatus.UNIMPLEMENTED,
            MigrationStatus.DEFERRED,
        }:
            assert row.issues, (
                f"{row.status.value} missing issues: "
                f"{row.namelist}::{row.mesa_name}"
            )
        if row.namelist in {
            "pgstar",
            "pgbinary",
            "astero_pgstar_controls",
        }:
            assert row.status is MigrationStatus.HEADLESS_PLOTTING
            assert row.plot_support in {
                "honoured",
                "approximated",
                "ignored",
            }
            if row.plot_support in {"honoured", "approximated"}:
                assert row.plot_option.startswith("spyres.plotting.")
            else:
                assert row.plot_option == ""
                assert "#804" in row.issues


def test_controls_carry_declared_fortran_types() -> None:
    """All 6,797 control rows carry declared MESA 26.4.1 Fortran types."""
    loaded = load_migration_map(REAL_MAP_DIR)
    control_rows = loaded.by_kind(EntryKind.CONTROL)
    assert len(control_rows) == 6797

    base_counts: collections.Counter[str] = collections.Counter()
    scalar_count = 0
    array_count = 0
    for row in control_rows:
        assert row.fortran_type, (
            f"missing fortran_type: {row.namelist}::{row.mesa_name}"
        )
        if ", dimension(" in row.fortran_type:
            array_count += 1
        else:
            scalar_count += 1
        base = row.fortran_type.split(", dimension(", 1)[0]
        base_counts["character" if base.startswith("character") else base] += 1

    assert dict(sorted(base_counts.items())) == {
        "character": 903,
        "integer": 746,
        "logical": 1546,
        "real": 2235,
        "real(dp)": 1367,
    }
    assert scalar_count == 5872
    assert array_count == 925

    expected_samples = {
        ("kap", "Zbase"): "real(dp)",
        ("controls", "abs_diff_lg_LH_lg_Ls_limit"): "real(dp)",
        ("binary_controls", "initial_bh_spin"): "real(dp)",
        ("star_job", "change_mass_years_for_dt"): "real(dp)",
        ("astero_search_controls", "chi2_delta_nu_limit"): "real(dp)",
        ("pgstar", "Abundance_file_width"): "real",
        ("pgbinary", "annotation1_side"): "character",
    }
    for (nl, name), expected in expected_samples.items():
        entry = loaded.get_control(nl, name)
        assert entry is not None
        assert entry.fortran_type == expected
