# SPDX-License-Identifier: GPL-3.0-or-later
"""Port manifest schema, loader, serializer, and CI validator (`#174`).

Every upstream source file in MESA release ``26.4.1`` (plus bundled ``GYRE``,
``ADIPLS``, ``STELLA``, and ``pgstar``/``pgbinary`` plotting) has one entry
recording its exact upstream line count, ``SHA-256`` digest, implementing
``SPYRES`` files, status tier, public-routine mapping, and verification
evidence links.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import pathlib
import tomllib
from collections.abc import Sequence
from typing import Any

from spyres.data import fetch

_UPSTREAM_REF = fetch.load_upstream_reference()
EXPECTED_UPSTREAM_VERSION: str = _UPSTREAM_REF.version_number
EXPECTED_UPSTREAM_COMMIT: str = _UPSTREAM_REF.git_commit
EXPECTED_ARCHIVE_MD5: str = _UPSTREAM_REF.archive_md5

MODULE_ORDER: tuple[str, ...] = (
    "star",
    "star_data",
    "binary",
    "astero",
    "eos",
    "kap",
    "net",
    "rates",
    "neu",
    "atm",
    "turb",
    "chem",
    "ionization",
    "colors",
    "num",
    "mtx",
    "interp_1d",
    "interp_2d",
    "auto_diff",
    "math",
    "const",
    "utils",
    "gyre",
    "adipls",
    "stella",
    "plotting",
)

CORE_ENGINE_MODULES: frozenset[str] = frozenset(
    {"star", "star_data", "binary", "astero"}
)
BUNDLED_MODULES: frozenset[str] = frozenset({"gyre", "adipls", "stella"})
DEFERRED_SCOPE_MODULES: frozenset[str] = frozenset({"stella"})
DEFERRED_SCOPE_ISSUES: dict[str, str] = {"stella": "#172"}


class PortStatus(enum.StrEnum):
    """Ordered port and verification status tiers for an upstream file."""

    ABSENT = "absent"
    STUB = "stub"
    PARTIAL = "partial"
    PORTED_UNCHECKED = "ported_unchecked"
    KERNEL_REFERENCE_VECTORS = "kernel_reference_vectors"
    CASE_LEVEL_EVIDENCE = "case_level_evidence"

    @property
    def rank(self) -> int:
        """Integer promotion rank (0 = ``absent`` .. 5 = ``case``)."""
        order = (
            PortStatus.ABSENT,
            PortStatus.STUB,
            PortStatus.PARTIAL,
            PortStatus.PORTED_UNCHECKED,
            PortStatus.KERNEL_REFERENCE_VECTORS,
            PortStatus.CASE_LEVEL_EVIDENCE,
        )
        return order.index(self)

    @property
    def is_ported(self) -> bool:
        """Whether status is at least ``ported_unchecked``."""
        return self.rank >= PortStatus.PORTED_UNCHECKED.rank

    @property
    def is_mesa_checked(self) -> bool:
        """Whether status is backed by committed MESA 26.4.1 evidence."""
        return self.rank >= PortStatus.KERNEL_REFERENCE_VECTORS.rank

    @property
    def label(self) -> str:
        """Human-readable dashboard label for this status."""
        labels = {
            PortStatus.ABSENT: "absent",
            PortStatus.STUB: "stub",
            PortStatus.PARTIAL: "partial",
            PortStatus.PORTED_UNCHECKED: "ported (unchecked)",
            PortStatus.KERNEL_REFERENCE_VECTORS: (
                "kernel matches MESA reference vectors"
            ),
            PortStatus.CASE_LEVEL_EVIDENCE: "case-level evidence",
        }
        return labels[self]


@dataclasses.dataclass(frozen=True)
class PortManifestEntry:
    """Single upstream MESA 26.4.1 source-file port record.

    Attributes:
        upstream_path: Relative POSIX path inside MESA 26.4.1.
        module: Canonical dashboard module name in ``MODULE_ORDER``.
        upstream_lines: Exact line count in MESA 26.4.1.
        upstream_sha256: Lowercase hexadecimal SHA-256 of the upstream file.
        status: Port and verification status tier.
        spyres_files: Implementing repository-relative source paths.
        routine_map: Mapping from upstream public Fortran routine name to
            ``<spyres_file>::<symbol>[+<symbol>...]``.
        routine_map_partial: ``routine_map`` keys whose Rust counterpart is
            known to implement only part of the upstream routine.
        evidence_artifacts: Committed generated reference/comparison artifacts.
        evidence_tests: Test files exercising ``evidence_artifacts``.
        harness_cases: Passing ``<suite>/<case>`` IDs for case-level evidence.
        notes: Provenance note (e.g. ``coverage-map.md`` or audit finding ID).
    """

    upstream_path: str
    module: str
    upstream_lines: int
    upstream_sha256: str
    status: PortStatus
    spyres_files: tuple[str, ...] = ()
    routine_map: tuple[tuple[str, str], ...] = ()
    routine_map_partial: tuple[str, ...] = ()
    evidence_artifacts: tuple[str, ...] = ()
    evidence_tests: tuple[str, ...] = ()
    harness_cases: tuple[str, ...] = ()
    notes: str = ""

    def routine_dict(self) -> dict[str, str]:
        """Return ``routine_map`` as a dictionary."""
        return dict(self.routine_map)


@dataclasses.dataclass(frozen=True)
class PortManifest:
    """Complete upstream MESA 26.4.1 port manifest.

    Attributes:
        schema_version: Manifest schema version integer.
        upstream_version: Pinned MESA release string (``r26.4.1``).
        upstream_commit: Pinned MESA git commit hash.
        archive_md5: MD5 checksum of ``mesa-26.04.1.zip``.
        entries: Tuple of per-file ``PortManifestEntry`` records.
    """

    schema_version: int
    upstream_version: str
    upstream_commit: str
    archive_md5: str
    entries: tuple[PortManifestEntry, ...]

    def by_upstream_path(self) -> dict[str, PortManifestEntry]:
        """Index entries by ``upstream_path``."""
        return {entry.upstream_path: entry for entry in self.entries}


def _parse_file_items(
    files_raw: object, source_name: str
) -> tuple[PortManifestEntry, ...]:
    """Parse a ``[[files]]`` list into typed ``PortManifestEntry`` records."""
    if not isinstance(files_raw, list):
        raise ValueError(f"{source_name}: expected [[files]] array")
    entries: list[PortManifestEntry] = []
    for item in files_raw:
        if not isinstance(item, dict):
            raise ValueError(f"{source_name}: [[files]] item must be a table")
        rmap_raw = item.get("routine_map", {})
        if not isinstance(rmap_raw, dict):
            raise ValueError(
                f"{item.get('upstream_path')}: routine_map must be a table"
            )
        rmap = tuple(sorted((str(k), str(v)) for k, v in rmap_raw.items()))
        entries.append(
            PortManifestEntry(
                upstream_path=str(item["upstream_path"]),
                module=str(item["module"]),
                upstream_lines=int(item["upstream_lines"]),
                upstream_sha256=str(item["upstream_sha256"]),
                status=PortStatus(str(item["status"])),
                spyres_files=tuple(
                    str(x) for x in item.get("spyres_files", [])
                ),
                routine_map=rmap,
                routine_map_partial=tuple(
                    str(x) for x in item.get("routine_map_partial", [])
                ),
                evidence_artifacts=tuple(
                    str(x) for x in item.get("evidence_artifacts", [])
                ),
                evidence_tests=tuple(
                    str(x) for x in item.get("evidence_tests", [])
                ),
                harness_cases=tuple(
                    str(x) for x in item.get("harness_cases", [])
                ),
                notes=str(item.get("notes", "")),
            )
        )
    return tuple(entries)


def parse_port_manifest_entries_text(
    text: str, source_name: str = "<memory>"
) -> tuple[PortManifestEntry, ...]:
    """Parse fragment TOML ``[[files]]`` entries (without ``[metadata]``).

    Args:
        text: UTF-8 TOML fragment text.
        source_name: Label included in validation error messages.

    Returns:
        Tuple of parsed ``PortManifestEntry`` records.

    Raises:
        ValueError: If forbidden ``[metadata]`` appears or schema is invalid.
    """
    raw: dict[str, Any] = tomllib.loads(text)
    if "metadata" in raw:
        raise ValueError(f"{source_name}: fragment must not define [metadata]")
    return _parse_file_items(raw.get("files", []), source_name)


def parse_port_manifest_text(
    text: str, source_name: str = "<memory>"
) -> PortManifest:
    """Parse ``port_manifest.toml`` TOML text into a ``PortManifest``.

    Args:
        text: UTF-8 TOML text of a port manifest.
        source_name: Label included in validation error messages.

    Returns:
        Parsed ``PortManifest`` instance.

    Raises:
        ValueError: If required schema fields or status values are invalid.
    """
    raw = tomllib.loads(text)
    meta = raw.get("metadata", {})
    files_raw = raw.get("files", [])
    if not isinstance(files_raw, list) or not files_raw:
        raise ValueError(f"{source_name}: expected non-empty [[files]] array")
    entries = _parse_file_items(files_raw, source_name)

    return PortManifest(
        schema_version=int(meta.get("schema_version", 1)),
        upstream_version=str(meta.get("upstream_version", "")),
        upstream_commit=str(meta.get("upstream_commit", "")),
        archive_md5=str(meta.get("archive_md5", "")),
        entries=entries,
    )


def _load_port_manifest_single_file(path: pathlib.Path) -> PortManifest:
    return parse_port_manifest_text(path.read_text(encoding="utf-8"), str(path))


def _load_port_manifest_fragment_dir(frag_dir: pathlib.Path) -> PortManifest:
    from spyres.testing.inventory import _toml_fragments

    meta_path = frag_dir / "_metadata.toml"
    if not meta_path.is_file():
        raise ValueError(f"{meta_path}: missing metadata file")
    raw_meta = tomllib.loads(meta_path.read_text(encoding="utf-8"))
    meta = raw_meta.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError(f"{meta_path}: missing [metadata] table")
    for field in (
        "schema_version",
        "upstream_version",
        "upstream_commit",
        "archive_md5",
    ):
        if field not in meta:
            raise ValueError(f"{meta_path}: missing [metadata].{field}")

    entries: list[PortManifestEntry] = []
    seen: set[str] = set()
    for frag_path in _toml_fragments.iter_fragment_toml_files(
        frag_dir, metadata_filename="_metadata.toml"
    ):
        parsed = parse_port_manifest_entries_text(
            frag_path.read_text(encoding="utf-8"), str(frag_path)
        )
        for entry in parsed:
            if entry.upstream_path in seen:
                raise ValueError(
                    f"{frag_path}: duplicate upstream_path "
                    f"{entry.upstream_path!r}"
                )
            seen.add(entry.upstream_path)
            entries.append(entry)

    if not entries:
        raise ValueError(f"{frag_dir}: expected non-empty [[files]] entries")
    entries.sort(key=lambda e: e.upstream_path)
    return PortManifest(
        schema_version=int(meta["schema_version"]),
        upstream_version=str(meta["upstream_version"]),
        upstream_commit=str(meta["upstream_commit"]),
        archive_md5=str(meta["archive_md5"]),
        entries=tuple(entries),
    )


def has_port_manifest(path: pathlib.Path) -> bool:
    """Return whether ``path`` resolves to a port manifest source."""
    from spyres.testing.inventory import _toml_fragments

    return _toml_fragments.has_registry_source(
        path, "port_manifest.toml", require_metadata=True
    )


def load_port_manifest_from_repo(repo_root: pathlib.Path) -> PortManifest:
    """Load the repository port manifest (fragments first, file fallback)."""
    return load_port_manifest(
        repo_root / "benchmarks" / "dashboard" / "port_manifest.toml"
    )


def load_port_manifest(path: pathlib.Path) -> PortManifest:
    """Load and parse a port manifest from a fragment dir or TOML file.

    Args:
        path: Fragment directory, ``port_manifest.toml`` path resolved via
            its sibling ``port_manifest/`` fragment directory when present, or
            a standalone manifest TOML file.

    Returns:
        Parsed ``PortManifest`` instance.
    """
    from spyres.testing.inventory import _toml_fragments

    return _toml_fragments.load_registry_source(
        path,
        "port_manifest.toml",
        require_metadata=True,
        parse_dir=_load_port_manifest_fragment_dir,
        parse_file=_load_port_manifest_single_file,
    )


def _toml_str(val: str) -> str:
    return json.dumps(val, ensure_ascii=False)


def _toml_str_array(items: tuple[str, ...]) -> str:
    joined = ", ".join(_toml_str(x) for x in items)
    return f"[{joined}]"


def render_manifest_entry_lines(entry: PortManifestEntry) -> list[str]:
    """Render one ``[[files]]`` block into canonical TOML lines."""
    lines: list[str] = [
        "[[files]]",
        f"upstream_path = {_toml_str(entry.upstream_path)}",
        f"module = {_toml_str(entry.module)}",
        f"upstream_lines = {entry.upstream_lines}",
        f"upstream_sha256 = {_toml_str(entry.upstream_sha256)}",
        f"status = {_toml_str(entry.status.value)}",
    ]
    if entry.spyres_files:
        lines.append(f"spyres_files = {_toml_str_array(entry.spyres_files)}")
    if entry.routine_map_partial:
        lines.append(
            "routine_map_partial = "
            f"{_toml_str_array(entry.routine_map_partial)}"
        )
    if entry.evidence_artifacts:
        lines.append(
            f"evidence_artifacts = {_toml_str_array(entry.evidence_artifacts)}"
        )
    if entry.evidence_tests:
        lines.append(
            f"evidence_tests = {_toml_str_array(entry.evidence_tests)}"
        )
    if entry.harness_cases:
        lines.append(f"harness_cases = {_toml_str_array(entry.harness_cases)}")
    if entry.notes:
        lines.append(f"notes = {_toml_str(entry.notes)}")
    if entry.routine_map:
        lines.append("[files.routine_map]")
        for k, v in entry.routine_map:
            lines.append(f"{_toml_str(k)} = {_toml_str(v)}")
    lines.append("")
    return lines


def dump_port_manifest_metadata(
    schema_version: int,
    upstream_version: str,
    upstream_commit: str,
    archive_md5: str,
) -> str:
    """Serialize ``[metadata]`` for ``port_manifest/_metadata.toml``."""
    lines: list[str] = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        "# Metadata for benchmarks/dashboard/port_manifest/ fragments (#174).",
        "",
        "[metadata]",
        f"schema_version = {schema_version}",
        f"upstream_version = {_toml_str(upstream_version)}",
        f"upstream_commit = {_toml_str(upstream_commit)}",
        f"archive_md5 = {_toml_str(archive_md5)}",
        "",
    ]
    return "\n".join(lines)


def dump_port_manifest_entries(
    entries: Sequence[PortManifestEntry], stem: str
) -> str:
    """Serialize one per-module fragment file of ``[[files]]`` blocks."""
    lines: list[str] = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        f"# Port manifest fragment for '{stem}' (merged by merge_registries).",
        "",
    ]
    for entry in entries:
        lines.extend(render_manifest_entry_lines(entry))
    return "\n".join(lines)


def dump_port_manifest(manifest: PortManifest) -> str:
    """Serialize ``manifest`` into deterministic canonical TOML text.

    Args:
        manifest: ``PortManifest`` instance to format.

    Returns:
        Canonical UTF-8 TOML string.
    """
    lines: list[str] = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        "# GENERATED VIA scripts/dashboard/build_port_manifest.py (#174).",
        "# Line counts and SHA-256 digests are computed from MESA 26.4.1.",
        "",
        "[metadata]",
        f"schema_version = {manifest.schema_version}",
        f"upstream_version = {_toml_str(manifest.upstream_version)}",
        f"upstream_commit = {_toml_str(manifest.upstream_commit)}",
        f"archive_md5 = {_toml_str(manifest.archive_md5)}",
        "",
    ]
    for entry in manifest.entries:
        lines.extend(render_manifest_entry_lines(entry))
    return "\n".join(lines)


def verify_port_manifest(
    manifest: PortManifest,
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path | None = None,
    baseline_harness_json: pathlib.Path | None = None,
    base_manifest: PortManifest | None = None,
    changed_paths: frozenset[str] | None = None,
) -> list[str]:
    """Validate ``manifest`` schema, line counts, routines, evidence, and diffs.

    Args:
        manifest: Loaded ``PortManifest`` under check.
        repo_root: Repository checkout root directory.
        mesa_dir: Optional MESA 26.4.1 source/test-inputs directory for live
            line-count, SHA-256, and Fortran public-routine verification.
        baseline_harness_json: Optional path to ``baseline_run_26_4_1.json``
            used to verify ``case_level_evidence`` passing cases.
        base_manifest: Optional base-branch ``PortManifest`` for PR promotion
            and upstream-digest immutability checks.
        changed_paths: Repository-relative paths changed in ``base...HEAD``.

    Returns:
        List of human-readable validation error strings (empty when valid).
    """
    from spyres.testing.inventory import _port_manifest_verify

    return _port_manifest_verify.verify_port_manifest_impl(
        manifest=manifest,
        repo_root=repo_root,
        mesa_dir=mesa_dir,
        baseline_harness_json=baseline_harness_json,
        base_manifest=base_manifest,
        changed_paths=changed_paths,
    )
