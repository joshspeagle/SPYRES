# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic split and merge CLI for SPYRES TOML registries."""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import tomllib
from collections.abc import Hashable, Sequence
from typing import Any, cast

from spyres.testing.harness import case_manifest, gap_markers
from spyres.testing.inventory import (
    _toml_fragments,
    port_manifest,
    routine_gate,
    routine_na,
    taxonomy_types,
)

REGISTRY_ORDER: tuple[str, ...] = (
    "port_manifest",
    "test_taxonomy",
    "routine_map_allowlist",
    "known_gaps",
    "port_status_na",
)

KnownGapEntry = case_manifest.KnownGapSpec | gap_markers.DeclaredTestGap

_KNOWN_GAPS_HEADER: tuple[str, ...] = (
    "# Declared known gaps for upstream MESA 26.4.1 test-suite cases "
    "(#141, #143, #144).",
    "# Every entry links an open sub-issue of #140 and names the mechanism.",
    "# CI fails on undeclared failures and flags declared gaps that begin "
    "passing.",
    "# Measured numbers (run mode, steps, termination, first diverging step, "
    "largest",
    "# deviation) are not copied here: they are in the generated",
    "# notes/audit/case_table.md and baseline_run_26_4_1.json. The unsupported",
    "# controls of each case are in "
    "notes/audit/unsupported_controls_26_4_1.md.",
    "",
    "# Declared test-level known gaps in this same single ledger (#144).",
    "# Every Rust #[ignore] attribute and Python "
    "@pytest.mark.{xfail,skip,skipif}",
    "# decorator must appear bijectively here and cite an open GitHub issue.",
    "",
)

_KNOWN_GAPS_STEMS: frozenset[str] = _toml_fragments.VALID_FRAGMENT_STEMS - (
    frozenset({"star_data", "stella", "plotting"})
)


@dataclasses.dataclass(frozen=True)
class ManifestMetadata:
    """Header fields stored in ``port_manifest/_metadata.toml``."""

    schema_version: int
    upstream_version: str
    upstream_commit: str
    archive_md5: str


def _load_toml_checked(
    path: pathlib.Path, *, allowed_keys: frozenset[str]
) -> dict[str, Any]:
    raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    extra = set(raw) - allowed_keys
    if extra:
        raise ValueError(
            f"{path}: unexpected top-level TOML table/key(s): {sorted(extra)}"
        )
    return raw


def _load_port_manifest_metadata(path: pathlib.Path) -> ManifestMetadata:
    raw = _load_toml_checked(path, allowed_keys=frozenset({"metadata"}))
    meta = raw.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: missing [metadata] table")
    return ManifestMetadata(
        schema_version=int(meta["schema_version"]),
        upstream_version=str(meta["upstream_version"]),
        upstream_commit=str(meta["upstream_commit"]),
        archive_md5=str(meta["archive_md5"]),
    )


def _render_port_manifest_metadata(meta: ManifestMetadata) -> str:
    return port_manifest.dump_port_manifest_metadata(
        meta.schema_version,
        meta.upstream_version,
        meta.upstream_commit,
        meta.archive_md5,
    )


def _load_port_manifest_fragment(
    path: pathlib.Path, _ctx: Any
) -> list[port_manifest.PortManifestEntry]:
    _load_toml_checked(path, allowed_keys=frozenset({"files"}))
    return list(
        port_manifest.parse_port_manifest_entries_text(
            path.read_text(encoding="utf-8"), str(path)
        )
    )


def _partition_port_manifest(
    entry: port_manifest.PortManifestEntry, _ctx: Any
) -> str:
    return _toml_fragments.upstream_fragment_stem(
        entry.upstream_path, entry.module
    )


def _render_port_manifest_merged(
    entries: Sequence[port_manifest.PortManifestEntry],
    meta: ManifestMetadata | None,
) -> str:
    if meta is None:
        raise RuntimeError("port_manifest requires metadata")
    ordered = tuple(sorted(entries, key=lambda e: e.upstream_path))
    return port_manifest.dump_port_manifest(
        port_manifest.PortManifest(
            schema_version=meta.schema_version,
            upstream_version=meta.upstream_version,
            upstream_commit=meta.upstream_commit,
            archive_md5=meta.archive_md5,
            entries=ordered,
        )
    )


def _load_taxonomy_metadata(path: pathlib.Path) -> int:
    raw = _load_toml_checked(path, allowed_keys=frozenset({"metadata"}))
    meta = raw.get("metadata")
    if not isinstance(meta, dict) or "schema_version" not in meta:
        raise ValueError(f"{path}: missing [metadata].schema_version")
    return int(meta["schema_version"])


def _load_taxonomy_fragment(
    path: pathlib.Path, _ctx: Any
) -> list[taxonomy_types.TestFileRecord]:
    _load_toml_checked(path, allowed_keys=frozenset({"tests"}))
    return list(taxonomy_types.load_test_taxonomy_entries(path))


def _partition_taxonomy(entry: taxonomy_types.TestFileRecord, _ctx: Any) -> str:
    if entry.module == "star":
        return _toml_fragments.star_path_subarea(entry.path)
    if entry.module not in _toml_fragments.VALID_FRAGMENT_STEMS:
        raise ValueError(
            f"{entry.path}: invalid taxonomy module {entry.module!r}"
        )
    return entry.module


def _canonicalize_taxonomy_record(
    record: taxonomy_types.TestFileRecord,
) -> taxonomy_types.TestFileRecord:
    """Sort routine lists that ``dump_test_taxonomy_entries`` emits sorted."""
    oracles = tuple(
        dataclasses.replace(oracle, routines=tuple(sorted(oracle.routines)))
        for oracle in record.oracles
    )
    return dataclasses.replace(
        record,
        routines=tuple(sorted(record.routines)),
        oracles=oracles,
    )


def _render_taxonomy_merged(
    entries: Sequence[taxonomy_types.TestFileRecord],
    schema_version: int | None,
) -> str:
    if schema_version is None:
        raise RuntimeError("test_taxonomy requires schema_version metadata")
    return taxonomy_types.dump_test_taxonomy(
        taxonomy_types.TestTaxonomy(
            schema_version=schema_version,
            entries=tuple(sorted(entries, key=lambda r: r.path)),
        )
    )


def _load_allowlist_fragment(
    path: pathlib.Path, _ctx: Any
) -> list[routine_gate.Violation]:
    _load_toml_checked(path, allowed_keys=frozenset({"allow"}))
    return routine_gate.load_allowlist_fragment(path)


def _partition_allowlist(entry: routine_gate.Violation, _ctx: Any) -> str:
    return _toml_fragments.upstream_fragment_stem(entry.upstream_path)


def _render_allowlist_merged(
    entries: Sequence[routine_gate.Violation], _meta: None
) -> str:
    return routine_gate.render_allowlist(list(entries))


def _toml_str(val: str) -> str:
    return json.dumps(val, ensure_ascii=False)


def render_known_gap_lines(entry: case_manifest.KnownGapSpec) -> list[str]:
    """Render one ``[[gaps]]`` table into canonical TOML lines."""
    lines = [
        "[[gaps]]",
        f"suite = {_toml_str(entry.suite)}",
        f"case = {_toml_str(entry.case)}",
        f"issue = {_toml_str(entry.issue)}",
    ]
    if entry.gap_kind:
        lines.append(f"gap_kind = {_toml_str(entry.gap_kind)}")
    if entry.cluster:
        lines.append(f"cluster = {_toml_str(entry.cluster)}")
    if entry.cluster_issue:
        lines.append(f"cluster_issue = {_toml_str(entry.cluster_issue)}")
    lines.append(f"reason = {_toml_str(entry.reason)}")
    lines.append("")
    return lines


def render_declared_test_gap_lines(
    entry: gap_markers.DeclaredTestGap,
) -> list[str]:
    """Render one ``[[test_gaps]]`` table into canonical TOML lines."""
    lines = [
        "[[test_gaps]]",
        f"kind = {_toml_str(entry.kind)}",
    ]
    if entry.crate is not None:
        lines.append(f"crate = {_toml_str(entry.crate)}")
    exp = "true" if entry.expect_fail_when_run else "false"
    lines.extend(
        [
            f"file = {_toml_str(entry.file)}",
            f"test_name = {_toml_str(entry.test_name)}",
            f"issue = {_toml_str(entry.issue)}",
            f"role = {_toml_str(entry.role)}",
            f"expect_fail_when_run = {exp}",
            f"reason = {_toml_str(entry.reason)}",
            "",
        ]
    )
    return lines


def dump_known_gaps(
    entries: Sequence[KnownGapEntry],
    *,
    header_lines: Sequence[str] | None = None,
) -> str:
    """Serialize ``[[gaps]]`` and ``[[test_gaps]]`` records canonically."""
    head = list(_KNOWN_GAPS_HEADER if header_lines is None else header_lines)
    case_gaps = sorted(
        (e for e in entries if isinstance(e, case_manifest.KnownGapSpec)),
        key=lambda e: (e.suite, e.case),
    )
    test_gaps = sorted(
        (e for e in entries if isinstance(e, gap_markers.DeclaredTestGap)),
        key=lambda e: (e.kind, e.crate or "", e.file, e.test_name),
    )
    lines = list(head)
    for cg in case_gaps:
        lines.extend(render_known_gap_lines(cg))
    for tg in test_gaps:
        lines.extend(render_declared_test_gap_lines(tg))
    return "\n".join(lines)


def _load_known_gaps_file(path: pathlib.Path) -> list[KnownGapEntry]:
    raw = _load_toml_checked(
        path, allowed_keys=frozenset({"gaps", "test_gaps"})
    )
    out: list[KnownGapEntry] = []
    if "gaps" in raw:
        by_key = case_manifest.load_known_gaps(path)
        out.extend(by_key.values())
    if "test_gaps" in raw:
        t_entries = raw["test_gaps"]
        if not isinstance(t_entries, list):
            raise ValueError(f"{path}: 'test_gaps' must be an array of tables")
        for idx, item in enumerate(t_entries):
            out.append(gap_markers._parse_declared_gap_item(item, idx, path))
    return out


def _load_known_gaps_fragment(
    path: pathlib.Path, _ctx: Any
) -> list[KnownGapEntry]:
    return _load_known_gaps_file(path)


def _load_taxonomy_stem_context(repo_root: pathlib.Path) -> dict[str, str]:
    frag_dir = repo_root / "benchmarks" / "dashboard" / "test_taxonomy"
    if frag_dir.is_dir():
        _, records = _toml_fragments.collect_and_validate_fragments(
            TEST_TAXONOMY_SPEC, repo_root
        )
    else:
        tax = taxonomy_types.load_test_taxonomy(
            repo_root / "benchmarks" / "dashboard" / "test_taxonomy.toml"
        )
        records = list(tax.entries)
    return {rec.path: _partition_taxonomy(rec, None) for rec in records}


def _known_gap_key(entry: KnownGapEntry) -> Hashable:
    if isinstance(entry, case_manifest.KnownGapSpec):
        return ("gap", entry.suite, entry.case)
    return ("test_gap", entry.kind, entry.file, entry.test_name)


def _partition_known_gap(entry: KnownGapEntry, ctx: Any) -> str:
    if isinstance(entry, case_manifest.KnownGapSpec):
        return entry.suite
    if entry.kind == "rust_ignore":
        if not entry.crate:
            raise ValueError(f"{entry.file}: rust_ignore requires crate")
        mod = _toml_fragments.crate_module(entry.crate)
        if mod == "star":
            return _toml_fragments.star_path_subarea(entry.file)
        return mod
    stem_map = cast(dict[str, str], ctx)
    if entry.file not in stem_map:
        raise ValueError(
            f"{entry.file}: Python test_gap file is missing from test_taxonomy"
        )
    return stem_map[entry.file]


def _render_known_gaps_fragment(
    entries: Sequence[KnownGapEntry], stem: str
) -> str:
    head = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        f"# Known-gaps fragment for '{stem}' (merged by merge_registries).",
        "",
    ]
    return dump_known_gaps(entries, header_lines=head)


def _render_known_gaps_merged(
    entries: Sequence[KnownGapEntry], _meta: None
) -> str:
    return dump_known_gaps(entries)


def _load_na_fragment(
    path: pathlib.Path, _ctx: Any
) -> list[routine_na.NotApplicable]:
    _load_toml_checked(path, allowed_keys=frozenset({"na"}))
    return routine_na.load_na(path)


def _partition_na(entry: routine_na.NotApplicable, _ctx: Any) -> str:
    return _toml_fragments.upstream_fragment_stem(entry.upstream_path)


def _na_key(entry: routine_na.NotApplicable) -> Hashable:
    return (
        entry.upstream_path,
        entry.routine,
        entry.parent,
        entry.first,
        entry.last,
    )


def _render_na_fragment(
    entries: Sequence[routine_na.NotApplicable], stem: str
) -> str:
    head = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        f"# Port-status N/A fragment for '{stem}' "
        "(merged by merge_registries).",
        "",
    ]
    return routine_na.dump_na(entries, header_lines=head)


def _render_na_merged(
    entries: Sequence[routine_na.NotApplicable], _meta: None
) -> str:
    return routine_na.dump_na(entries)


PORT_MANIFEST_SPEC = _toml_fragments.RegistrySpec[
    port_manifest.PortManifestEntry, ManifestMetadata
](
    name="port_manifest",
    fragment_dir=pathlib.Path("benchmarks/dashboard/port_manifest"),
    target_path=pathlib.Path("benchmarks/dashboard/port_manifest.toml"),
    expected_stems=_toml_fragments.UPSTREAM_FRAGMENT_STEMS,
    allow_missing_stems=False,
    metadata_filename="_metadata.toml",
    load_metadata=_load_port_manifest_metadata,
    render_metadata=_render_port_manifest_metadata,
    load_fragment=_load_port_manifest_fragment,
    partition_stem=_partition_port_manifest,
    entry_key=lambda e: e.upstream_path,
    render_fragment=port_manifest.dump_port_manifest_entries,
    render_merged=_render_port_manifest_merged,
    committed_composite=False,
)

TEST_TAXONOMY_SPEC = _toml_fragments.RegistrySpec[
    taxonomy_types.TestFileRecord, int
](
    name="test_taxonomy",
    fragment_dir=pathlib.Path("benchmarks/dashboard/test_taxonomy"),
    target_path=pathlib.Path("benchmarks/dashboard/test_taxonomy.toml"),
    expected_stems=_toml_fragments.VALID_FRAGMENT_STEMS,
    allow_missing_stems=False,
    metadata_filename="_metadata.toml",
    pre_validate=_toml_fragments.validate_star_test_dirs,
    load_metadata=_load_taxonomy_metadata,
    render_metadata=taxonomy_types.dump_test_taxonomy_metadata,
    load_fragment=_load_taxonomy_fragment,
    partition_stem=_partition_taxonomy,
    entry_key=lambda r: r.path,
    render_fragment=taxonomy_types.dump_test_taxonomy_entries,
    render_merged=_render_taxonomy_merged,
    canonicalize_entry=_canonicalize_taxonomy_record,
    committed_composite=False,
)

ROUTINE_MAP_ALLOWLIST_SPEC = _toml_fragments.RegistrySpec[
    routine_gate.Violation, None
](
    name="routine_map_allowlist",
    fragment_dir=pathlib.Path("benchmarks/dashboard/routine_map_allowlist"),
    target_path=pathlib.Path("benchmarks/dashboard/routine_map_allowlist.toml"),
    expected_stems=_toml_fragments.UPSTREAM_FRAGMENT_STEMS,
    allow_missing_stems=True,
    metadata_filename=None,
    load_fragment=_load_allowlist_fragment,
    partition_stem=_partition_allowlist,
    entry_key=lambda v: v.ident(),
    render_fragment=routine_gate.render_allowlist_fragment,
    render_merged=_render_allowlist_merged,
    committed_composite=False,
)

KNOWN_GAPS_SPEC = _toml_fragments.RegistrySpec[KnownGapEntry, None](
    name="known_gaps",
    fragment_dir=pathlib.Path("benchmarks/history_harness/known_gaps"),
    target_path=pathlib.Path("benchmarks/history_harness/known_gaps.toml"),
    expected_stems=_KNOWN_GAPS_STEMS,
    allow_missing_stems=True,
    metadata_filename=None,
    pre_validate=_toml_fragments.validate_star_test_dirs,
    load_context=_load_taxonomy_stem_context,
    load_fragment=_load_known_gaps_fragment,
    partition_stem=_partition_known_gap,
    entry_key=_known_gap_key,
    render_fragment=_render_known_gaps_fragment,
    render_merged=_render_known_gaps_merged,
)

PORT_STATUS_NA_SPEC = _toml_fragments.RegistrySpec[
    routine_na.NotApplicable, None
](
    name="port_status_na",
    fragment_dir=pathlib.Path("benchmarks/dashboard/port_status_na"),
    target_path=pathlib.Path("benchmarks/dashboard/port_status_na.toml"),
    expected_stems=_toml_fragments.UPSTREAM_FRAGMENT_STEMS,
    allow_missing_stems=True,
    metadata_filename=None,
    load_fragment=_load_na_fragment,
    partition_stem=_partition_na,
    entry_key=_na_key,
    render_fragment=_render_na_fragment,
    render_merged=_render_na_merged,
    committed_composite=False,
)

REGISTRY_SPECS: dict[str, _toml_fragments.RegistrySpec[Any, Any]] = {
    "port_manifest": PORT_MANIFEST_SPEC,
    "test_taxonomy": TEST_TAXONOMY_SPEC,
    "routine_map_allowlist": ROUTINE_MAP_ALLOWLIST_SPEC,
    "known_gaps": KNOWN_GAPS_SPEC,
    "port_status_na": PORT_STATUS_NA_SPEC,
}


def write_and_merge_allowlist(
    repo_root: pathlib.Path,
    violations: Sequence[routine_gate.Violation],
) -> None:
    """Write allow-list fragments, delete empty stems, and validate."""
    _toml_fragments.split_registry(
        ROUTINE_MAP_ALLOWLIST_SPEC,
        repo_root,
        violations,
        None,
        check=False,
        quiet=True,
    )
    _toml_fragments.merge_registry(
        ROUTINE_MAP_ALLOWLIST_SPEC,
        repo_root,
        check=not ROUTINE_MAP_ALLOWLIST_SPEC.committed_composite,
        quiet=True,
    )


def write_and_merge_port_manifest(
    repo_root: pathlib.Path,
    manifest: port_manifest.PortManifest,
    *,
    quiet: bool = True,
) -> None:
    """Write ``port_manifest/`` fragments and validate merged output."""
    meta = ManifestMetadata(
        schema_version=manifest.schema_version,
        upstream_version=manifest.upstream_version,
        upstream_commit=manifest.upstream_commit,
        archive_md5=manifest.archive_md5,
    )
    _toml_fragments.split_registry(
        PORT_MANIFEST_SPEC,
        repo_root,
        manifest.entries,
        meta,
        check=False,
        quiet=quiet,
    )
    _toml_fragments.merge_registry(
        PORT_MANIFEST_SPEC,
        repo_root,
        check=not PORT_MANIFEST_SPEC.committed_composite,
        quiet=quiet,
    )


def merge_registry(
    name: str,
    repo_root: pathlib.Path,
    *,
    check: bool = False,
    quiet: bool = False,
) -> int:
    """Merge fragments for ``name`` and write or byte-check its monolith."""
    spec = REGISTRY_SPECS[name]
    return _toml_fragments.merge_registry(
        spec, repo_root, check=check, quiet=quiet
    )


def _split_inputs_from_monolith(
    name: str, repo_root: pathlib.Path
) -> tuple[Any, list[Any]]:
    rel = REGISTRY_SPECS[name].target_path
    path = repo_root / rel
    if not path.is_file():
        raise ValueError(
            f"{rel.as_posix()}: monolith missing; run --write first"
        )
    if name == "port_manifest":
        m = port_manifest.parse_port_manifest_text(
            path.read_text(encoding="utf-8"), str(path)
        )
        meta = ManifestMetadata(
            schema_version=m.schema_version,
            upstream_version=m.upstream_version,
            upstream_commit=m.upstream_commit,
            archive_md5=m.archive_md5,
        )
        return meta, list(m.entries)
    if name == "test_taxonomy":
        t = taxonomy_types.load_test_taxonomy_file(path)
        return t.schema_version, list(t.entries)
    if name == "routine_map_allowlist":
        _, allowed = routine_gate.load_allowlist_file(path)
        return None, allowed
    if name == "known_gaps":
        return None, _load_known_gaps_file(path)
    if name == "port_status_na":
        return None, routine_na.load_na_file(path)
    raise KeyError(name)


def split_registry(
    name: str,
    repo_root: pathlib.Path,
    *,
    check: bool = False,
    quiet: bool = False,
    force_from_monolith: bool = False,
) -> int:
    """Split monolith ``name`` into fragment files.

    Refuses to overwrite fragments that changed since the last ``--write``
    (content hash check, or semantic comparison when no stamp exists) unless
    ``force_from_monolith`` is ``True``.
    """
    spec = REGISTRY_SPECS[name]
    meta, entries = _split_inputs_from_monolith(name, repo_root)
    if not check and not force_from_monolith:
        _toml_fragments.check_split_source_fresh(spec, repo_root, meta, entries)
    rc = _toml_fragments.split_registry(
        spec, repo_root, entries, meta, check=check, quiet=quiet
    )
    if not check and rc == 0:
        _toml_fragments.write_fragment_stamp(spec, repo_root)
    return rc


def merge_all_registries(
    repo_root: pathlib.Path,
    *,
    check: bool = False,
    only: Sequence[str] | None = None,
    quiet: bool = False,
) -> int:
    """Merge or byte-check selected (or all) split TOML registries."""
    names = tuple(only) if only else REGISTRY_ORDER
    rc = 0
    for name in names:
        rc |= merge_registry(name, repo_root, check=check, quiet=quiet)
    return rc


def split_all_registries(
    repo_root: pathlib.Path,
    *,
    check: bool = False,
    only: Sequence[str] | None = None,
    quiet: bool = False,
    force_from_monolith: bool = False,
) -> int:
    """Split selected (or all) TOML monoliths into fragments."""
    names = tuple(only) if only else REGISTRY_ORDER
    rc = 0
    for name in names:
        rc |= split_registry(
            name,
            repo_root,
            check=check,
            quiet=quiet,
            force_from_monolith=force_from_monolith,
        )
    return rc


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for splitting, merging, or checking TOMLs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[4],
    )
    ap.add_argument(
        "--only",
        action="append",
        choices=REGISTRY_ORDER,
        default=None,
        help="Restrict operation to one or more named registries.",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--write",
        action="store_true",
        help="Merge fragments and write local monolithic TOML files.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Validate fragments and check committed composite invariants.",
    )
    mode.add_argument(
        "--split",
        action="store_true",
        help="Split committed monolithic TOMLs into per-module fragments.",
    )
    ap.add_argument(
        "--force-from-monolith",
        action="store_true",
        help=(
            "Allow --split to overwrite fragments that drifted from the "
            "last --write or lack a write stamp."
        ),
    )
    ap.add_argument("--quiet", action="store_true")
    ns = ap.parse_args(argv)
    root: pathlib.Path = ns.repo_root.resolve()
    try:
        if ns.force_from_monolith and not ns.split:
            raise ValueError("--force-from-monolith requires --split")
        if ns.split:
            return split_all_registries(
                root,
                check=False,
                only=ns.only,
                quiet=ns.quiet,
                force_from_monolith=bool(ns.force_from_monolith),
            )
        return merge_all_registries(
            root, check=bool(ns.check), only=ns.only, quiet=ns.quiet
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
