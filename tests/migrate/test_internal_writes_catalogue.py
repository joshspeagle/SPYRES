# SPDX-License-Identifier: GPL-3.0-or-later
"""Invariant tests for ``benchmarks/migration_map/internal_writes.toml``."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

from spyres import cli
from spyres.migrate import check, schema, store

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
REAL_MAP_DIR: pathlib.Path = REPO_ROOT / "benchmarks" / "migration_map"
KEYS_FILE: pathlib.Path = (
    REPO_ROOT
    / "crates"
    / "spyres-schema"
    / "data"
    / "mesa_26_4_1_namelist_keys.txt"
)
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "ctrls_io",
    "test_suite",
    "pgstar",
    "pgbinary",
)


def _load_namelist_keys() -> dict[str, frozenset[str]]:
    """Load lowercase MESA 26.4.1 namelist keys grouped by namelist name."""
    grouped: dict[str, set[str]] = {}
    current_nl: str | None = None
    for line in KEYS_FILE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            current_nl = stripped[1:-1].strip()
            grouped.setdefault(current_nl, set())
        elif current_nl is not None:
            grouped[current_nl].add(stripped.lower())
    return {nl: frozenset(keys) for nl, keys in grouped.items()}


def test_internal_writes_catalogue_loads_and_passes_map_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify internal_writes.toml loads and passes ``spyres map check``."""
    toml_path = REAL_MAP_DIR / "internal_writes.toml"
    assert toml_path.is_file()

    loaded = store.load_migration_map(REAL_MAP_DIR)
    assert len(loaded.internal_writes) >= 100

    report = check.check_migration_map(REAL_MAP_DIR, REPO_ROOT)
    assert report.ok, f"migration map check failed: {report.errors}"
    assert report.errors == ()

    capsys.readouterr()
    rc = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(REAL_MAP_DIR),
            "--repo-root",
            str(REPO_ROOT),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["internal_write_count"] == len(loaded.internal_writes)


def test_internal_writes_keys_exist_in_mesa_namelist_inventory() -> None:
    """Verify every (namelist, mesa_name) exists in MESA namelist keys."""
    nl_keys = _load_namelist_keys()
    loaded = store.load_migration_map(REAL_MAP_DIR)

    for entry in loaded.internal_writes:
        assert entry.namelist in nl_keys, (
            f"{entry.site_id}: unknown namelist {entry.namelist!r}"
        )
        assert entry.mesa_name.lower() in nl_keys[entry.namelist], (
            f"{entry.site_id}: {entry.mesa_name!r} not in "
            f"[{entry.namelist}] inventory"
        )


def test_internal_writes_invariants_and_exclusions() -> None:
    """Check uniqueness, triggers, evidence, ordering, and path exclusions."""
    loaded = store.load_migration_map(REAL_MAP_DIR)
    entries = loaded.internal_writes
    assert len(entries) >= 100

    seen_ids: set[str] = set()
    prefixes: set[str] = set()
    for entry in entries:
        assert entry.trigger.strip(), f"{entry.site_id}: empty trigger"
        assert entry.evidence.strip(), f"{entry.site_id}: empty evidence"

        key = entry.site_id.lower()
        assert key not in seen_ids, f"duplicate site_id: {entry.site_id}"
        seen_ids.add(key)

        src = schema.parse_mesa_source(entry.mesa_source)
        low_path = src.path.lower()
        for tok in FORBIDDEN_PATH_TOKENS:
            assert tok not in low_path, (
                f"{entry.site_id}: excluded source path {entry.mesa_source}"
            )
        prefixes.add(src.path.split("/", 1)[0])

        if entry.status in schema.ISSUES_REQUIRED_STATUSES:
            assert entry.issues, (
                f"{entry.site_id}: status {entry.status.value!r} needs issues"
            )

    assert "star" in prefixes
    assert "binary" in prefixes
    assert "astero" in prefixes
    assert list(entries) == sorted(
        entries, key=lambda item: (item.mesa_source, item.mesa_name)
    )


def test_internal_writes_r7_landed_sites_are_ported_and_no_closed_issues() -> (
    None
):
    """All 11 R7-landed sites are ported with test evidence and open issues."""
    r7_sites = {
        "astero_run_support:max_years_for_timestep:l231",
        "astero_support:delta_nu:l641",
        "astero_support:delta_nu_sigma:l642",
        "astero_support:l0_n_obs:l658",
        "astero_support:l0_n_obs:l661",
        "binary_evolve:initial_bh_spin:l145",
        "binary_evolve:initial_bh_spin:l148",
        "binary_mdot:solver_type:l347",
        "run_star_support:save_photo_number:l789",
        "run_star_support:save_model_number:l791",
        "run_star_support:save_pulse_data_for_model_number:l793",
    }
    closed_issues = {"#1915", "#1918", "#1919", "#1920"}
    loaded = store.load_migration_map(REAL_MAP_DIR)
    entries = loaded.internal_writes
    assert len(entries) >= 100

    by_id = {entry.site_id: entry for entry in entries}
    for site_id in r7_sites:
        row = by_id[site_id]
        assert row.status is schema.MigrationStatus.PORTED, site_id
        assert row.rust_target, site_id
        assert all(tok.startswith("test:") for tok in row.evidence.split()), (
            site_id,
            row.evidence,
        )

    for entry in entries:
        assert not (set(entry.issues) & closed_issues), (
            entry.site_id,
            entry.issues,
        )
        assert entry.status is not schema.MigrationStatus.PARTIAL, entry.site_id

    unimpl = [
        entry
        for entry in entries
        if entry.status is schema.MigrationStatus.UNIMPLEMENTED
    ]
    assert len(unimpl) == 1
    assert unimpl[0].site_id == "run_star_support:fill_arrays_with_nans:l3629"
    assert "#1704" in unimpl[0].issues


def test_count_migration_map_script_matches_internal_writes_toml() -> None:
    """Committed row-counting script matches ``internal_writes.toml``."""
    script = REPO_ROOT / "scripts" / "audit" / "count_migration_map.py"
    toml_path = REAL_MAP_DIR / "internal_writes.toml"
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(toml_path), "--json"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, f"Script failed: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert len(payload["fragments"]) == 1
    frag = payload["fragments"][0]

    entries = store.load_migration_map(REAL_MAP_DIR).internal_writes
    expected_total = len(entries)
    expected_unique_keys = len(
        {(entry.namelist.lower(), entry.mesa_name.lower()) for entry in entries}
    )
    expected_by_status: dict[str, int] = {}
    for entry in entries:
        key = entry.status.value
        expected_by_status[key] = expected_by_status.get(key, 0) + 1

    assert frag["fragment"] == "internal_writes.toml"
    assert frag["internal_writes_total"] == expected_total
    assert frag["internal_writes_unique_keys"] == expected_unique_keys
    assert frag["internal_writes_by_status"] == expected_by_status
    assert "column_evidence_summary" not in frag
