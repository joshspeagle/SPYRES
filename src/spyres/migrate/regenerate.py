# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic generators and ``--check`` drift gate for migration maps.

Regenerates repo-derived columns (currently ``rust_target`` symbol locations)
and, when ``--mesa-dir`` is supplied, checks/refreshes MESA ``26.4.1``
``mesa_source`` references and ``internal_writes.toml`` site coverage (reusing
``scripts/audit/extract_internal_writes.py``). Hand-edited fields (``status``,
``transform``, ``issues``, ``notes``, ``read_when``, ``evidence``, and, until
``M7b`` ``#2004`` / ``#1832`` / ``#2003``, ``python_name``) as well as fragment
headers, comments, key order, and blank lines are preserved byte-for-byte.
"""

from __future__ import annotations

import collections
import dataclasses
import importlib.util
import json
import pathlib
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.migrate import check, routines, schema

DEFAULT_INTERNAL_WRITES_SCRIPT_REL: pathlib.Path = (
    pathlib.Path("scripts") / "audit" / "extract_internal_writes.py"
)
DEFAULT_NAMELIST_KEYS_REL: pathlib.Path = (
    pathlib.Path("crates")
    / "spyres-schema"
    / "data"
    / "mesa_26_4_1_namelist_keys.txt"
)

HAND_EDITED_FIELDS: frozenset[str] = frozenset(
    {
        "status",
        "transform",
        "issues",
        "notes",
        "read_when",
        "evidence",
        "python_name",
    }
)

_DECL_ITEM_RE: re.Pattern[str] = re.compile(
    r"\b(?:fn|struct|enum|trait|const|type|mod)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_STATIC_ITEM_RE: re.Pattern[str] = re.compile(
    r"\bstatic\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\b"
)
_MACRO_RULES_RE: re.Pattern[str] = re.compile(
    r"\bmacro_rules!\s*([A-Za-z_][A-Za-z0-9_]*)\b"
)
_MACRO_GEN_RE: re.Pattern[str] = re.compile(
    r"\b(?:unary_method|unary3_method|pown3_method|crlibm_unary)!\s*"
    r"\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,"
)
_BLOCK_HEADER_RE: re.Pattern[str] = re.compile(
    r"^\s*\[\[(rows|internal_writes)\]\]\s*$"
)
_KEY_ASSIGN_RE: re.Pattern[str] = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)"
)
_TOML_BASIC_STR_LINE_RE: re.Pattern[str] = re.compile(
    r'^(?P<prefix>\s*(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*)"(?:\\.|[^"\\])*"'
    r"(?P<suffix>\s*(?:#.*)?)$"
)


@dataclasses.dataclass(frozen=True, slots=True)
class FragmentSpec:
    """Generator specification for one migration-map TOML fragment.

    Attributes:
        filename: Fragment filename directly under ``benchmarks/migration_map``.
        table_name: TOML array-of-tables key (``rows`` or ``internal_writes``).
        category: Logical generator category name.
        identity_field: Key name used to identify entries in diff reports.
    """

    filename: str
    table_name: str
    category: str
    identity_field: str


FRAGMENT_SPECS: tuple[FragmentSpec, ...] = (
    FragmentSpec("columns.toml", "rows", "column", "mesa_name"),
    FragmentSpec("controls.toml", "rows", "control", "mesa_name"),
    FragmentSpec("controls_astero.toml", "rows", "control", "mesa_name"),
    FragmentSpec("controls_binary.toml", "rows", "control", "mesa_name"),
    FragmentSpec("controls_micro.toml", "rows", "control", "mesa_name"),
    FragmentSpec("controls_pgbinary.toml", "rows", "control", "mesa_name"),
    FragmentSpec("controls_pgstar.toml", "rows", "control", "mesa_name"),
    FragmentSpec("controls_star_job.toml", "rows", "control", "mesa_name"),
    FragmentSpec("fields.toml", "rows", "field", "mesa_name"),
    FragmentSpec("fields_star.toml", "rows", "field", "mesa_name"),
    FragmentSpec("hooks.toml", "rows", "hook", "mesa_name"),
    FragmentSpec(
        "internal_writes.toml", "internal_writes", "internal_write", "site_id"
    ),
    FragmentSpec("routines.toml", "rows", "routine", "mesa_name"),
)

_SPEC_BY_NAME: dict[str, FragmentSpec] = {
    spec.filename: spec for spec in FRAGMENT_SPECS
}


@dataclasses.dataclass(frozen=True, slots=True)
class FieldChange:
    """Single generated field change within a migration-map entry.

    Attributes:
        fragment: Fragment filename.
        entry_id: Human-readable row identifier (e.g. ``controls::initial_mass``
            or ``site_id``).
        field: Generated field name (``rust_target`` or ``mesa_source``).
        old_value: Previous TOML value.
        new_value: Regenerated TOML value.
    """

    fragment: str
    entry_id: str
    field: str
    old_value: str
    new_value: str

    def to_dict(self) -> dict[str, str]:
        """Serialize this field change to a JSON-compatible dictionary."""
        return {
            "fragment": self.fragment,
            "entry_id": self.entry_id,
            "field": self.field,
            "old_value": self.old_value,
            "new_value": self.new_value,
        }


@dataclasses.dataclass(frozen=True, slots=True)
class FragmentDiff:
    """Regeneration result for one TOML fragment file.

    Attributes:
        filename: Fragment filename.
        row_count: Number of entries inspected.
        changes: Tuple of generated field changes detected in this fragment.
        updated_text: Regenerated file content (identical to input when no
            changes occur).
    """

    filename: str
    row_count: int
    changes: tuple[FieldChange, ...]
    updated_text: str

    @property
    def unchanged(self) -> bool:
        """Return ``True`` when regeneration produces zero field edits."""
        return not self.changes


@dataclasses.dataclass(frozen=True, slots=True)
class RustSymbolIndex:
    """Comment/string-stripped Rust file cache and candidate symbol index.

    Attributes:
        file_stripped: Mapping from repo-relative ``crates/*/src/...rs`` path to
            comment/string-stripped Rust source text.
        file_line_counts: Mapping from repo-relative Rust path to line count.
        symbol_candidates: Mapping from declared Rust identifier name to sorted
            repo-relative Rust paths mentioning that declaration.
    """

    file_stripped: Mapping[str, str]
    file_line_counts: Mapping[str, int]
    symbol_candidates: Mapping[str, tuple[str, ...]]


@dataclasses.dataclass(frozen=True, slots=True)
class RegenerateReport:
    """Summary returned by :func:`regenerate_migration_map`.

    Attributes:
        ok: ``True`` when zero errors occurred and (when ``check_only`` is
            ``True``) zero fragments would change.
        check_only: Whether files were left unmodified on disk.
        map_dir: Resolved migration-map fragment directory.
        repo_root: Resolved repository root directory.
        mesa_dir: Optional MESA ``26.4.1`` source directory (empty in repo-only
            mode).
        fragments_checked: Sorted filenames inspected.
        fragments_changed: Sorted filenames with regenerated field updates.
        changes: All field-level changes detected across fragments.
        routine_table_checked: Count of synthesized ``routine_table`` entries
            checked against the Rust symbol index.
        internal_writes_checked: Count of MESA internal write sites extracted
            via ``extract_internal_writes.py`` when ``mesa_dir`` is supplied.
        errors: Deterministic tuple of diagnostic errors.
    """

    ok: bool
    check_only: bool
    map_dir: str
    repo_root: str
    mesa_dir: str
    fragments_checked: tuple[str, ...]
    fragments_changed: tuple[str, ...]
    changes: tuple[FieldChange, ...]
    routine_table_checked: int = 0
    internal_writes_checked: int = 0
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Serialize this regeneration report to a JSON-compatible dict."""
        return {
            "ok": self.ok,
            "check_only": self.check_only,
            "map_dir": self.map_dir,
            "repo_root": self.repo_root,
            "mesa_dir": self.mesa_dir,
            "fragments_checked": list(self.fragments_checked),
            "fragments_changed": list(self.fragments_changed),
            "change_count": len(self.changes),
            "changes": [c.to_dict() for c in self.changes],
            "routine_table_checked": self.routine_table_checked,
            "internal_writes_checked": self.internal_writes_checked,
            "errors": list(self.errors),
        }


def build_rust_symbol_index(repo_root: pathlib.Path) -> RustSymbolIndex:
    """Scan ``crates/*/src/**/*.rs`` once and build a Rust symbol index.

    Args:
        repo_root: SPYRES repository root directory.

    Returns:
        Populated :class:`RustSymbolIndex` using
        :func:`check.strip_rust_comments_and_strings`.
    """
    crates_dir = repo_root / "crates"
    file_stripped: dict[str, str] = {}
    file_line_counts: dict[str, int] = {}
    candidates_sets: dict[str, set[str]] = collections.defaultdict(set)

    if not crates_dir.is_dir():
        return RustSymbolIndex(
            file_stripped=file_stripped,
            file_line_counts=file_line_counts,
            symbol_candidates={},
        )

    for rs_path in sorted(crates_dir.glob("*/src/**/*.rs")):
        if not rs_path.is_file():
            continue
        try:
            raw_text = rs_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = rs_path.relative_to(repo_root).as_posix()
        stripped = check.strip_rust_comments_and_strings(raw_text)
        file_stripped[rel] = stripped
        file_line_counts[rel] = len(raw_text.splitlines())
        for regex in (
            _DECL_ITEM_RE,
            _STATIC_ITEM_RE,
            _MACRO_RULES_RE,
            _MACRO_GEN_RE,
        ):
            for match in regex.finditer(stripped):
                candidates_sets[match.group(1)].add(rel)

    symbol_candidates = {
        sym: tuple(sorted(paths)) for sym, paths in candidates_sets.items()
    }
    return RustSymbolIndex(
        file_stripped=file_stripped,
        file_line_counts=file_line_counts,
        symbol_candidates=symbol_candidates,
    )


def _format_rust_target(rel_path: str, parsed: schema.RustTarget) -> str:
    if parsed.symbol:
        return f"{rel_path}::{parsed.symbol}"
    return rel_path


def _crate_of_rel_path(rel_path: str) -> str:
    parts = rel_path.split("/")
    if len(parts) >= 2 and parts[0] == "crates":
        return parts[1]
    return ""


def resolve_rust_target(
    raw_target: str,
    *,
    index: RustSymbolIndex,
) -> tuple[str, str | None]:
    """Keep a valid ``rust_target`` or relocate it uniquely via ``index``.

    Args:
        raw_target: Current ``rust_target`` string (may be empty).
        index: Prebuilt :class:`RustSymbolIndex`.

    Returns:
        Tuple ``(resolved_target, error_message)``. On success
        ``error_message`` is ``None``; on missing or ambiguous relocation
        ``resolved_target`` equals ``raw_target`` and ``error_message`` explains
        why automatic relocation refused to guess.
    """
    if not raw_target:
        return ("", None)
    try:
        parsed = schema.parse_rust_target(raw_target)
    except ValueError as exc:
        return (raw_target, str(exc))

    existing_stripped = index.file_stripped.get(parsed.path)
    if existing_stripped is not None:
        line_ok = (
            parsed.line_end is None
            or parsed.line_end <= index.file_line_counts[parsed.path]
        )
        syms_ok = all(
            check._rust_symbol_exists(existing_stripped, sym)
            for sym in parsed.symbols
        )
        if line_ok and syms_ok:
            return (raw_target, None)

    if not parsed.symbols:
        return (
            raw_target,
            f"missing rust_target file {parsed.path!r} (no symbol to relocate)",
        )

    # Seed candidate files using the leading segment of each symbol path; fall
    # back to scanning all stripped files if an impl/re-export moved it.
    candidate_paths: set[str] | None = None
    for sym_path in parsed.symbols:
        owner = sym_path.split("::", 1)[0]
        owner_paths = set(index.symbol_candidates.get(owner, ()))
        if candidate_paths is None:
            candidate_paths = owner_paths
        else:
            candidate_paths &= owner_paths

    matches: list[str] = []
    if candidate_paths:
        for rel_path in sorted(candidate_paths):
            stripped = index.file_stripped[rel_path]
            if all(
                check._rust_symbol_exists(stripped, sym)
                for sym in parsed.symbols
            ):
                matches.append(rel_path)

    if not matches:
        for rel_path, stripped in sorted(index.file_stripped.items()):
            if rel_path == parsed.path:
                continue
            if all(
                check._rust_symbol_exists(stripped, sym)
                for sym in parsed.symbols
            ):
                matches.append(rel_path)

    if len(matches) == 1:
        return (_format_rust_target(matches[0], parsed), None)

    if len(matches) > 1:
        orig_crate = _crate_of_rel_path(parsed.path)
        same_crate = [
            path for path in matches if _crate_of_rel_path(path) == orig_crate
        ]
        if len(same_crate) == 1:
            return (_format_rust_target(same_crate[0], parsed), None)
        return (
            raw_target,
            f"ambiguous relocation for {parsed.symbol!r}: candidates={matches}",
        )

    return (
        raw_target,
        f"unresolved Rust symbol {parsed.symbol!r} (was in {parsed.path!r})",
    )


def _bare_mesa_identifier(mesa_name: str, category: str) -> str:
    if category == "routine" and "::" in mesa_name:
        tail = mesa_name.rsplit("::", 1)[-1]
        return tail.split("@", 1)[0]
    if category in {"column", "field", "hook"} and ":" in mesa_name:
        return mesa_name.split(":", 1)[-1]
    return mesa_name


def _find_defaults_definition_line(
    lines: Sequence[str], ident: str
) -> int | None:
    pattern = re.compile(
        rf"^\s*{re.escape(ident)}(?:\s*\([^)]*\))?\s*=",
        re.IGNORECASE,
    )
    hits = [idx for idx, ln in enumerate(lines, start=1) if pattern.match(ln)]
    if len(hits) == 1:
        return hits[0]
    return None


def refresh_mesa_source(
    raw_source: str,
    *,
    mesa_name: str,
    category: str,
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
    resolved_mesa: pathlib.Path,
    lines_cache: dict[str, list[str] | None],
    bundled_counts_cache: list[dict[str, int] | None],
) -> tuple[str, str | None]:
    """Validate or relocate a ``mesa_source`` line against ``mesa_dir``.

    Preserves existing citations when the file exists and line bounds hold
    (and, for ``.defaults`` controls, when the key assignment still matches at
    ``line_start..line_end``). Relocates uniquely shifted ``.defaults`` lines
    and reports errors on missing files or out-of-bounds spans without a unique
    relocation.

    Args:
        raw_source: Current ``mesa_source`` citation string.
        mesa_name: Entry ``mesa_name`` identifier.
        category: Generator category (``control``, ``column``, ``field``,
            ``hook``, ``routine``, or ``internal_write``).
        repo_root: Repository root directory (for bundled line-count tables).
        mesa_dir: MESA ``26.4.1`` root directory.
        resolved_mesa: Resolved ``mesa_dir`` path for traversal checks.
        lines_cache: Cache mapping relative MESA paths to split lines.
        bundled_counts_cache: Lazy single-element cache of bundled line counts.

    Returns:
        Tuple ``(refreshed_source, error_message)``.
    """
    try:
        parsed = schema.parse_mesa_source(raw_source)
    except ValueError as exc:
        return (raw_source, str(exc))

    rel_path = parsed.path
    if rel_path not in lines_cache:
        candidate = mesa_dir / rel_path
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if not resolved.is_relative_to(resolved_mesa):
            lines_cache[rel_path] = None
        elif candidate.is_file():
            text = candidate.read_text(encoding="utf-8", errors="replace")
            lines_cache[rel_path] = text.splitlines()
        else:
            lines_cache[rel_path] = None

    lines = lines_cache[rel_path]
    if lines is None:
        if check._is_bundle_omitted_mesa_path(rel_path, mesa_dir):
            bundled = bundled_counts_cache[0]
            if bundled is None:
                bundled = check._load_bundled_mesa_line_counts(repo_root)
                bundled_counts_cache[0] = bundled
            max_line = bundled.get(rel_path)
            if max_line is not None and parsed.line_end <= max_line:
                return (raw_source, None)
        return (
            raw_source,
            f"unresolved mesa_source file {rel_path!r} under {mesa_dir}",
        )

    ident = _bare_mesa_identifier(mesa_name, category)
    is_defaults = rel_path.endswith(".defaults") and category == "control"

    if parsed.line_end <= len(lines):
        if not is_defaults:
            return (raw_source, None)
        span_text = "\n".join(lines[parsed.line_start - 1 : parsed.line_end])
        def_pat = re.compile(
            rf"^\s*{re.escape(ident)}(?:\s*\([^)]*\))?\s*=",
            re.IGNORECASE | re.MULTILINE,
        )
        if def_pat.search(span_text) is not None:
            return (raw_source, None)
        relocated = _find_defaults_definition_line(lines, ident)
        if relocated is not None:
            span = parsed.line_end - parsed.line_start
            new_spec = (
                f"{relocated}"
                if span == 0
                else f"{relocated}-{relocated + span}"
            )
            if relocated + span <= len(lines):
                return (f"{rel_path}:{new_spec}", None)
        # Preserve valid line references where a control is documented inline
        # rather than assigned via `key = ...` on that exact line.
        if re.search(rf"\b{re.escape(ident)}\b", span_text, re.IGNORECASE):
            return (raw_source, None)
        return (
            raw_source,
            f"control {ident!r} not found at {raw_source!r} and no unique "
            f"definition line exists in {rel_path}",
        )

    if is_defaults:
        relocated = _find_defaults_definition_line(lines, ident)
        if relocated is not None:
            return (f"{rel_path}:{relocated}", None)

    return (
        raw_source,
        f"mesa_source line {parsed.line_end} exceeds {rel_path} length "
        f"({len(lines)})",
    )


def _entry_display_id(spec: FragmentSpec, entry: Mapping[str, Any]) -> str:
    if spec.category == "control":
        nl = str(entry.get("namelist", ""))
        name = str(entry.get("mesa_name", ""))
        return f"{nl}::{name}" if nl else name
    return str(entry.get(spec.identity_field, ""))


def _patch_fragment_lines(
    original_text: str,
    table_name: str,
    updates_by_index: Mapping[int, Mapping[str, str]],
) -> str:
    """Replace only changed basic-string lines inside targeted TOML blocks."""
    if not updates_by_index:
        return original_text

    lines = original_text.splitlines(keepends=True)
    current_idx = -1
    current_table = ""
    out: list[str] = []

    for line in lines:
        stripped_nl = line.rstrip("\r\n")
        newline = line[len(stripped_nl) :]
        header_match = _BLOCK_HEADER_RE.match(stripped_nl)
        if header_match is not None:
            current_table = header_match.group(1)
            if current_table == table_name:
                current_idx += 1
            out.append(line)
            continue

        if current_table == table_name and current_idx in updates_by_index:
            block_updates = updates_by_index[current_idx]
            key_match = _KEY_ASSIGN_RE.match(stripped_nl)
            if key_match is not None and key_match.group(1) in block_updates:
                key = key_match.group(1)
                new_val = json.dumps(block_updates[key], ensure_ascii=False)
                str_match = _TOML_BASIC_STR_LINE_RE.match(stripped_nl)
                if str_match is not None:
                    out.append(
                        f"{str_match.group('prefix')}{new_val}"
                        f"{str_match.group('suffix')}{newline}"
                    )
                else:
                    out.append(f"{key} = {new_val}{newline}")
                continue
        out.append(line)

    updated = "".join(out)
    # Fail closed if the surgical patch ever produced invalid TOML.
    tomllib.loads(updated)
    return updated


def regenerate_fragment(
    frag_path: pathlib.Path,
    spec: FragmentSpec,
    *,
    repo_root: pathlib.Path,
    rust_index: RustSymbolIndex,
    mesa_dir: pathlib.Path | None,
    resolved_mesa: pathlib.Path | None,
    mesa_lines_cache: dict[str, list[str] | None],
    bundled_counts_cache: list[dict[str, int] | None],
    check_only: bool,
    errors: list[str],
) -> FragmentDiff:
    """Regenerate generated columns of one fragment, preserving hand edits.

    Args:
        frag_path: Path to the TOML fragment file.
        spec: Fragment generator descriptor.
        repo_root: SPYRES repository root directory.
        rust_index: Prebuilt :class:`RustSymbolIndex`.
        mesa_dir: Optional MESA ``26.4.1`` source root directory.
        resolved_mesa: Optional resolved ``mesa_dir``.
        mesa_lines_cache: Shared cache of MESA file lines.
        bundled_counts_cache: Shared cache of bundled line counts.
        check_only: When ``True``, do not modify ``frag_path`` on disk.
        errors: Mutable diagnostic list collecting any resolution errors.

    Returns:
        :class:`FragmentDiff` detailing all detected field updates.
    """
    original_text = frag_path.read_text(encoding="utf-8")
    parsed = tomllib.loads(original_text)
    raw_entries = parsed.get(spec.table_name, [])
    if not isinstance(raw_entries, list):
        errors.append(
            f"{spec.filename}: expected {spec.table_name!r} to be a list"
        )
        return FragmentDiff(
            filename=spec.filename,
            row_count=0,
            changes=(),
            updated_text=original_text,
        )

    changes: list[FieldChange] = []
    updates_by_index: dict[int, dict[str, str]] = {}

    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            errors.append(
                f"{spec.filename}#{spec.table_name}[{idx}]: must be a table"
            )
            continue
        entry_id = _entry_display_id(spec, entry)
        origin = f"{spec.filename}#{spec.table_name}[{idx}] ({entry_id})"
        row_updates: dict[str, str] = {}

        raw_rt = entry.get("rust_target")
        if isinstance(raw_rt, str) and raw_rt:
            new_rt, rt_err = resolve_rust_target(raw_rt, index=rust_index)
            if rt_err is not None:
                errors.append(f"{origin}: {rt_err}")
            elif new_rt != raw_rt:
                row_updates["rust_target"] = new_rt
                changes.append(
                    FieldChange(
                        fragment=spec.filename,
                        entry_id=entry_id,
                        field="rust_target",
                        old_value=raw_rt,
                        new_value=new_rt,
                    )
                )

        if mesa_dir is not None and resolved_mesa is not None:
            raw_ms = entry.get("mesa_source")
            if isinstance(raw_ms, str) and raw_ms:
                mesa_name = str(entry.get("mesa_name", ""))
                new_ms, ms_err = refresh_mesa_source(
                    raw_ms,
                    mesa_name=mesa_name,
                    category=spec.category,
                    repo_root=repo_root,
                    mesa_dir=mesa_dir,
                    resolved_mesa=resolved_mesa,
                    lines_cache=mesa_lines_cache,
                    bundled_counts_cache=bundled_counts_cache,
                )
                if ms_err is not None:
                    errors.append(f"{origin}: {ms_err}")
                elif new_ms != raw_ms:
                    row_updates["mesa_source"] = new_ms
                    changes.append(
                        FieldChange(
                            fragment=spec.filename,
                            entry_id=entry_id,
                            field="mesa_source",
                            old_value=raw_ms,
                            new_value=new_ms,
                        )
                    )

        if row_updates:
            updates_by_index[idx] = row_updates

    updated_text = _patch_fragment_lines(
        original_text,
        spec.table_name,
        updates_by_index,
    )
    if not check_only and updated_text != original_text:
        frag_path.write_text(updated_text, encoding="utf-8")

    return FragmentDiff(
        filename=spec.filename,
        row_count=len(raw_entries),
        changes=tuple(changes),
        updated_text=updated_text,
    )


def _load_internal_writes_extractor(repo_root: pathlib.Path) -> Any | None:
    script_path = repo_root / DEFAULT_INTERNAL_WRITES_SCRIPT_REL
    if not script_path.is_file():
        return None
    mod_name = "_spyres_extract_internal_writes_regen"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def _check_internal_writes_against_mesa(
    map_dir: pathlib.Path,
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
    errors: list[str],
) -> int:
    catalogue = map_dir / "internal_writes.toml"
    keys_file = repo_root / DEFAULT_NAMELIST_KEYS_REL
    if not catalogue.is_file() or not keys_file.is_file():
        return 0
    if not all(
        (mesa_dir / sub / "private").is_dir()
        for sub in ("star", "binary", "astero")
    ):
        return 0
    extractor = _load_internal_writes_extractor(repo_root)
    if extractor is None:
        return 0
    nl_keys = extractor.load_namelist_keys(keys_file)
    sites = extractor.extract_internal_writes(mesa_dir, nl_keys)
    ext_keys = {site.key for site in sites}
    cat_keys = set(extractor.load_catalogue_keys(catalogue))
    missing = sorted(ext_keys - cat_keys)
    spurious = sorted(cat_keys - ext_keys)
    for item in missing:
        errors.append(
            f"internal_writes.toml: missing extracted MESA write site {item}"
        )
    for item in spurious:
        errors.append(
            f"internal_writes.toml: spurious catalogue write site {item}"
        )
    return len(sites)


def regenerate_migration_map(
    map_dir: pathlib.Path,
    repo_root: pathlib.Path,
    *,
    mesa_dir: pathlib.Path | None = None,
    check_only: bool = False,
    include_routines: bool = True,
    github_snapshot: pathlib.Path | None = None,
) -> RegenerateReport:
    """Regenerate generated columns across all migration-map fragments.

    In repo-only mode (``mesa_dir=None``), refreshes repo-derived
    ``rust_target`` symbol locations and checks synthesized ``routine_table``
    entries without requiring external MESA Fortran sources. When ``mesa_dir``
    is provided, also validates/refreshes ``mesa_source`` references and runs
    ``scripts/audit/extract_internal_writes.py`` against
    ``internal_writes.toml``. Hand-edited fields are always preserved.

    Args:
        map_dir: Migration-map fragment directory.
        repo_root: SPYRES repository root directory.
        mesa_dir: Optional MESA ``26.4.1`` source root directory.
        check_only: When ``True``, leave all files untouched and report failure
            if any fragment would change.
        include_routines: When ``True``, validate synthesized ``routine_table``
            entries against the Rust symbol index.
        github_snapshot: Optional explicit offline GitHub snapshot JSON path.

    Returns:
        :class:`RegenerateReport` detailing diffs, counts, and errors.
    """
    resolved_root = repo_root.resolve()
    resolved_map = map_dir.resolve()
    resolved_mesa = mesa_dir.resolve() if mesa_dir is not None else None
    errors: list[str] = []

    if not resolved_root.is_dir():
        return RegenerateReport(
            ok=False,
            check_only=check_only,
            map_dir=str(resolved_map),
            repo_root=str(resolved_root),
            mesa_dir=str(resolved_mesa) if resolved_mesa is not None else "",
            fragments_checked=(),
            fragments_changed=(),
            changes=(),
            errors=(f"repository root is not a directory: {resolved_root}",),
        )
    if not resolved_map.is_dir():
        return RegenerateReport(
            ok=False,
            check_only=check_only,
            map_dir=str(resolved_map),
            repo_root=str(resolved_root),
            mesa_dir=str(resolved_mesa) if resolved_mesa is not None else "",
            fragments_checked=(),
            fragments_changed=(),
            changes=(),
            errors=(f"migration map directory not found: {resolved_map}",),
        )
    if resolved_mesa is not None and not resolved_mesa.is_dir():
        return RegenerateReport(
            ok=False,
            check_only=check_only,
            map_dir=str(resolved_map),
            repo_root=str(resolved_root),
            mesa_dir=str(resolved_mesa),
            fragments_checked=(),
            fragments_changed=(),
            changes=(),
            errors=(f"MESA directory does not exist: {resolved_mesa}",),
        )

    rust_index = build_rust_symbol_index(resolved_root)
    mesa_lines_cache: dict[str, list[str] | None] = {}
    bundled_counts_cache: list[dict[str, int] | None] = [None]

    fragments_checked: list[str] = []
    fragments_changed: list[str] = []
    all_changes: list[FieldChange] = []

    for frag_path in sorted(resolved_map.glob("*.toml")):
        spec = _SPEC_BY_NAME.get(frag_path.name)
        if spec is None:
            stem_kind = schema.expected_stem_kind(frag_path.stem)
            if stem_kind == "internal_writes":
                spec = FragmentSpec(
                    frag_path.name,
                    "internal_writes",
                    "internal_write",
                    "site_id",
                )
            else:
                cat = stem_kind.value if stem_kind is not None else "custom"
                spec = FragmentSpec(frag_path.name, "rows", cat, "mesa_name")
        diff = regenerate_fragment(
            frag_path,
            spec,
            repo_root=resolved_root,
            rust_index=rust_index,
            mesa_dir=resolved_mesa,
            resolved_mesa=resolved_mesa,
            mesa_lines_cache=mesa_lines_cache,
            bundled_counts_cache=bundled_counts_cache,
            check_only=check_only,
            errors=errors,
        )
        fragments_checked.append(diff.filename)
        if not diff.unchanged:
            fragments_changed.append(diff.filename)
            all_changes.extend(diff.changes)

    routine_checked = 0
    if include_routines:
        routine_res = routines.load_routine_entries(
            resolved_root,
            github_snapshot=github_snapshot,
        )
        errors.extend(routine_res.errors)
        routine_checked = len(routine_res.entries)
        for r_entry in routine_res.entries:
            if not r_entry.rust_target:
                continue
            new_rt, rt_err = resolve_rust_target(
                r_entry.rust_target,
                index=rust_index,
            )
            if rt_err is not None:
                errors.append(f"routine_table::{r_entry.mesa_name}: {rt_err}")
            elif new_rt != r_entry.rust_target:
                errors.append(
                    f"routine_table::{r_entry.mesa_name}: rust_target moved "
                    f"from {r_entry.rust_target!r} to {new_rt!r}; update "
                    "benchmarks/dashboard/port_manifest/"
                )

    iw_checked = 0
    if resolved_mesa is not None:
        iw_checked = _check_internal_writes_against_mesa(
            resolved_map,
            resolved_root,
            resolved_mesa,
            errors,
        )

    ok = not errors and (not check_only or not fragments_changed)
    return RegenerateReport(
        ok=ok,
        check_only=check_only,
        map_dir=str(resolved_map),
        repo_root=str(resolved_root),
        mesa_dir=str(resolved_mesa) if resolved_mesa is not None else "",
        fragments_checked=tuple(sorted(fragments_checked)),
        fragments_changed=tuple(sorted(fragments_changed)),
        changes=tuple(all_changes),
        routine_table_checked=routine_checked,
        internal_writes_checked=iw_checked,
        errors=tuple(errors),
    )
