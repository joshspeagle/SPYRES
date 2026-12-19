# SPDX-License-Identifier: GPL-3.0-or-later
"""Invariant tests for ``benchmarks/migration_map/internal_writes.toml``."""

from __future__ import annotations

import json
import pathlib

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
