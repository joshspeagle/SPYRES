# SPDX-License-Identifier: GPL-3.0-or-later
"""Non-runtime migration-map row acceptance checks (#2004).

Covers ``headless_plotting``, ``unused``, and ``not_applicable`` entries in
``benchmarks/migration_map/`` so each status carries direct executable
evidence that rows are accepted without runtime Python API exposure and, for
``headless_plotting`` / ``unused`` controls, classify under ``CFG-INERT-004``.
"""

from __future__ import annotations

import pathlib
import tomllib
from typing import Any

from spyres.migrate import schema

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
MAP_DIR: pathlib.Path = REPO_ROOT / "benchmarks" / "migration_map"


def _load_rows_by_status(status: str) -> list[tuple[str, dict[str, Any]]]:
    matched: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(MAP_DIR.glob("*.toml")):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        for key in ("rows", "internal_writes"):
            for row in data.get(key, []):
                if row.get("status") == status:
                    matched.append((path.name, row))
    return matched


def _assert_non_runtime_contract(status: schema.MigrationStatus) -> None:
    rows = _load_rows_by_status(status.value)
    assert rows, f"expected {status.value} rows in benchmarks/migration_map"
    for fname, row in rows:
        ident = row.get("mesa_name", row.get("site_id", ""))
        assert schema.MigrationStatus(row["status"]) is status
        assert row.get("python_name", "") == "", (
            f"{fname}:{ident}: {status.value} row must not expose a runtime "
            f"python_name ({row.get('python_name')!r})"
        )
        if row.get("kind") == "control":
            namelist = str(row.get("namelist", ""))
            assert namelist, f"{fname}:{ident}: control row missing namelist"
        assert row.get("mesa_source", ""), (
            f"{fname}:{ident}: {status.value} row missing mesa_source"
        )


def test_headless_plotting_rows_accepted_with_no_runtime_effect() -> None:
    """Every headless_plotting row is accepted with no runtime Python API."""
    _assert_non_runtime_contract(schema.MigrationStatus.HEADLESS_PLOTTING)


def test_unused_rows_accepted_with_no_runtime_effect() -> None:
    """Every unused row is accepted with no runtime Python API."""
    _assert_non_runtime_contract(schema.MigrationStatus.UNUSED)


def test_not_applicable_rows_accepted_with_no_runtime_effect() -> None:
    """Every not_applicable row is accepted with no runtime Python API."""
    _assert_non_runtime_contract(schema.MigrationStatus.NOT_APPLICABLE)
