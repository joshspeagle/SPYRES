# SPDX-License-Identifier: GPL-3.0-or-later
"""MESA-to-SPYRES migration map data model, TOML store, and validator."""

from __future__ import annotations

from spyres.migrate.check import ValidationReport, check_migration_map
from spyres.migrate.cli import build_parser, main
from spyres.migrate.schema import (
    ALLOWED_INTERNAL_WRITE_KEYS,
    ALLOWED_ROW_KEYS,
    ALLOWED_TOP_LEVEL_KEYS,
    EVIDENCE_REQUIRED_STATUSES,
    ISSUES_REQUIRED_STATUSES,
    OPTIONAL_INTERNAL_WRITE_KEYS,
    OPTIONAL_ROW_KEYS,
    REQUIRED_INTERNAL_WRITE_KEYS,
    REQUIRED_ROW_KEYS,
    RUST_REQUIRED_STATUSES,
    SCHEMA_VERSION,
    STANDARD_STEM_TO_KIND,
    TRANSFORM_REQUIRED_STATUSES,
    EntryKind,
    InternalWriteEntry,
    MigrationEntry,
    MigrationStatus,
    RustTarget,
    SourceCitation,
)
from spyres.migrate.store import (
    MigrationLoadError,
    MigrationMap,
    default_map_dir,
    default_repo_root,
    dump_fragment_toml,
    load_migration_map,
    load_migration_map_with_errors,
)

__all__ = [
    "ALLOWED_INTERNAL_WRITE_KEYS",
    "ALLOWED_ROW_KEYS",
    "ALLOWED_TOP_LEVEL_KEYS",
    "EVIDENCE_REQUIRED_STATUSES",
    "ISSUES_REQUIRED_STATUSES",
    "OPTIONAL_INTERNAL_WRITE_KEYS",
    "OPTIONAL_ROW_KEYS",
    "REQUIRED_INTERNAL_WRITE_KEYS",
    "REQUIRED_ROW_KEYS",
    "RUST_REQUIRED_STATUSES",
    "SCHEMA_VERSION",
    "STANDARD_STEM_TO_KIND",
    "TRANSFORM_REQUIRED_STATUSES",
    "EntryKind",
    "InternalWriteEntry",
    "MigrationEntry",
    "MigrationLoadError",
    "MigrationMap",
    "MigrationStatus",
    "RustTarget",
    "SourceCitation",
    "ValidationReport",
    "build_parser",
    "check_migration_map",
    "default_map_dir",
    "default_repo_root",
    "dump_fragment_toml",
    "load_migration_map",
    "load_migration_map_with_errors",
    "main",
]
