# SPDX-License-Identifier: GPL-3.0-or-later
"""Schema constants, dataclasses, and TOML codec for ``test_taxonomy.toml``."""

from __future__ import annotations

import dataclasses
import pathlib
import tomllib
from collections.abc import Sequence
from typing import Any, Literal, cast

from spyres.testing.inventory import (
    _oracle_provenance,
    _toml_fragments,
    port_manifest,
)

DEFAULT_TAXONOMY_REL: str = "benchmarks/dashboard/test_taxonomy.toml"


TestKind = Literal["oracle", "invariant", "regression"]


TestLanguage = Literal["rust", "python"]


VALID_KINDS: tuple[TestKind, ...] = ("oracle", "invariant", "regression")


VALID_LANGUAGES: tuple[TestLanguage, ...] = ("rust", "python")


VALID_MODULES: tuple[str, ...] = (*port_manifest.MODULE_ORDER, "tooling")


RESTRICTED_ORACLE_TOKENS: tuple[str, ...] = (
    "golden",
    "parity",
    "fortran",
    "reference",
)


PARSER_UNIT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "crates/spyres-testing/tests/golden_tests/main.rs",
        "tests/unit/test_golden.py",
    }
)


@dataclasses.dataclass(frozen=True)
class TestFileRecord:
    """Single classified test file entry in `test_taxonomy.toml`."""

    path: str
    language: TestLanguage
    module: str
    kind: TestKind
    provenance: str = ""
    routines: tuple[str, ...] = ()
    mislabel_reason: str = ""
    oracles: tuple[_oracle_provenance.OracleEntry, ...] = ()

    @property
    def oracle_routines(self) -> tuple[str, ...]:
        """Routine ids claimed by this record's ``[[tests.oracles]]``."""
        seen: dict[str, None] = {}
        for entry in self.oracles:
            for rid in entry.routines:
                seen.setdefault(rid, None)
        return tuple(seen)


@dataclasses.dataclass(frozen=True)
class TestTaxonomy:
    """Parsed `test_taxonomy.toml` catalog."""

    schema_version: int
    entries: tuple[TestFileRecord, ...]

    def by_path(self) -> dict[str, TestFileRecord]:
        """Return a mapping from repository-relative path to record."""
        return {entry.path: entry for entry in self.entries}


def _parse_test_items(items: object, source_name: str) -> list[TestFileRecord]:
    """Parse ``[[tests]]`` entries into ``TestFileRecord`` records."""
    if not isinstance(items, (list, tuple)):
        raise ValueError(f"{source_name}: expected [[tests]] array")
    records: list[TestFileRecord] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"{source_name}: [[tests]] item must be a table")
        rel_path = str(item["path"]).replace("\\", "/")
        language = cast(TestLanguage, str(item["language"]))
        module = str(item["module"])
        kind = cast(TestKind, str(item["kind"]))
        provenance = str(item.get("provenance", ""))
        routines = tuple(str(r) for r in item.get("routines", ()))
        mislabel_reason = str(item.get("mislabel_reason", ""))
        records.append(
            TestFileRecord(
                path=rel_path,
                language=language,
                module=module,
                kind=kind,
                provenance=provenance,
                routines=routines,
                mislabel_reason=mislabel_reason,
                oracles=_oracle_provenance.parse_oracles(item),
            )
        )
    return records


def load_test_taxonomy_entries(
    path: pathlib.Path,
) -> tuple[TestFileRecord, ...]:
    """Parse one fragment file under ``benchmarks/dashboard/test_taxonomy/``."""
    raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    if "metadata" in raw:
        raise ValueError(f"{path}: fragment must not define [metadata]")
    return tuple(_parse_test_items(raw.get("tests", ()), str(path)))


def load_test_taxonomy_file(path: pathlib.Path) -> TestTaxonomy:
    """Parse a single monolithic ``test_taxonomy.toml`` file."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    meta = raw.get("metadata", {})
    schema_version = int(meta.get("schema_version", 1))
    records = _parse_test_items(raw.get("tests", ()), str(path))
    return TestTaxonomy(schema_version=schema_version, entries=tuple(records))


def _load_test_taxonomy_fragment_dir(
    frag_dir: pathlib.Path,
) -> TestTaxonomy:
    meta_path = frag_dir / "_metadata.toml"
    if not meta_path.is_file():
        raise ValueError(f"{meta_path}: missing metadata file")
    raw_meta = tomllib.loads(meta_path.read_text(encoding="utf-8"))
    meta = raw_meta.get("metadata")
    if not isinstance(meta, dict) or "schema_version" not in meta:
        raise ValueError(f"{meta_path}: missing [metadata].schema_version")
    schema_version = int(meta["schema_version"])

    records: list[TestFileRecord] = []
    seen: set[str] = set()
    for frag_path in _toml_fragments.iter_fragment_toml_files(
        frag_dir, metadata_filename="_metadata.toml"
    ):
        for rec in load_test_taxonomy_entries(frag_path):
            if rec.path in seen:
                raise ValueError(
                    f"{frag_path}: duplicate test path {rec.path!r}"
                )
            seen.add(rec.path)
            records.append(rec)
    records.sort(key=lambda r: r.path)
    return TestTaxonomy(schema_version=schema_version, entries=tuple(records))


def has_test_taxonomy(path: pathlib.Path) -> bool:
    """Return whether ``path`` resolves to a test taxonomy source."""
    return _toml_fragments.has_registry_source(
        path, "test_taxonomy.toml", require_metadata=True
    )


def load_test_taxonomy_from_repo(repo_root: pathlib.Path) -> TestTaxonomy:
    """Load repository test taxonomy (fragments first, file fallback)."""
    return load_test_taxonomy(repo_root / DEFAULT_TAXONOMY_REL)


def load_test_taxonomy(path: pathlib.Path) -> TestTaxonomy:
    """Parse ``test_taxonomy`` from a fragment dir or TOML file."""
    return _toml_fragments.load_registry_source(
        path,
        "test_taxonomy.toml",
        require_metadata=True,
        parse_dir=_load_test_taxonomy_fragment_dir,
        parse_file=load_test_taxonomy_file,
    )


def _toml_quote(value: str) -> str:
    """Serialize a plain string as a basic TOML quoted literal."""
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def render_test_lines(entry: TestFileRecord) -> list[str]:
    """Render one ``[[tests]]`` record into canonical TOML lines."""
    lines: list[str] = [
        "[[tests]]",
        f"path = {_toml_quote(entry.path)}",
        f"language = {_toml_quote(entry.language)}",
        f"module = {_toml_quote(entry.module)}",
        f"kind = {_toml_quote(entry.kind)}",
    ]
    if entry.provenance:
        lines.append(f"provenance = {_toml_quote(entry.provenance)}")
    if entry.routines:
        if len(entry.routines) == 1:
            lines.append(f"routines = [{_toml_quote(entry.routines[0])}]")
        else:
            lines.append("routines = [")
            for routine in sorted(entry.routines):
                lines.append(f"  {_toml_quote(routine)},")
            lines.append("]")
    if entry.mislabel_reason:
        lines.append(f"mislabel_reason = {_toml_quote(entry.mislabel_reason)}")
    for oracle in entry.oracles:
        lines.append("")
        lines.extend(_dump_oracle(oracle))
    lines.append("")
    return lines


def dump_test_taxonomy_metadata(schema_version: int) -> str:
    """Serialize ``[metadata]`` for ``test_taxonomy/_metadata.toml``."""
    return "\n".join(
        [
            "# SPDX-License-Identifier: GPL-3.0-or-later",
            "# Metadata for benchmarks/dashboard/test_taxonomy/ fragments.",
            "",
            "[metadata]",
            f"schema_version = {schema_version}",
            "",
        ]
    )


def dump_test_taxonomy_entries(
    entries: Sequence[TestFileRecord], stem: str
) -> str:
    """Serialize one per-module fragment file of ``[[tests]]`` records."""
    lines: list[str] = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        f"# Test taxonomy fragment for '{stem}' (merged by merge_registries).",
        "",
    ]
    if not entries:
        lines.append(f"# No test files classified under '{stem}' yet.")
        lines.append("")
        return "\n".join(lines)
    for entry in sorted(entries, key=lambda r: r.path):
        lines.extend(render_test_lines(entry))
    return "\n".join(lines)


def dump_test_taxonomy(taxonomy: TestTaxonomy) -> str:
    """Render a `TestTaxonomy` in deterministic sorted TOML form."""
    lines: list[str] = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        "# W4 test-suite classification & per-routine MESA 26.4.1 oracle map.",
        "# Schema enforced by `spyres.testing.inventory.test_taxonomy` "
        "(#563); oracle",
        "# claims are [[tests.oracles]] entries checked per routine by",
        "# `spyres.testing.inventory._oracle_provenance` (#563).",
        "",
        "[metadata]",
        f"schema_version = {taxonomy.schema_version}",
        "",
    ]
    for entry in sorted(taxonomy.entries, key=lambda r: r.path):
        lines.extend(render_test_lines(entry))
    return "\n".join(lines)


def _toml_list(key: str, values: tuple[str, ...]) -> list[str]:
    """Render ``key = [...]`` one value per line (inline when single)."""
    if len(values) == 1:
        return [f"{key} = [{_toml_quote(values[0])}]"]
    out = [f"{key} = ["]
    out.extend(f"  {_toml_quote(v)}," for v in values)
    out.append("]")
    return out


def _dump_oracle(oracle: _oracle_provenance.OracleEntry) -> list[str]:
    """Render one ``[[tests.oracles]]`` table."""
    lines = [
        "[[tests.oracles]]",
        f"reference = {_toml_quote(oracle.reference)}",
    ]
    if oracle.recipe:
        lines.append(f"recipe = {_toml_quote(oracle.recipe)}")
    lines.append(f"precision = {_toml_quote(oracle.precision)}")
    if oracle.tolerance:
        lines.append(f"tolerance = {_toml_quote(oracle.tolerance)}")
    if oracle.reason:
        lines.append(f"reason = {_toml_quote(oracle.reason)}")
    if oracle.consts:
        lines.extend(_toml_list("consts", oracle.consts))
    lines.extend(_toml_list("routines", tuple(sorted(oracle.routines))))
    return lines
