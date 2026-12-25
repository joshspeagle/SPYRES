# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic generators and ``--check`` drift gate for migration maps.

Regenerates repo-derived columns (``rust_target`` symbol locations, canonical
``python_name`` for implemented controls, XT4-readable fields, and
``HOOK_REGISTRY`` hooks, non-runtime test evidence, ``all_columns_oracle``
matches, and ``internal_writes.toml`` gcov census evidence) and, when
``--mesa-dir`` is supplied, also checks/refreshes MESA ``26.4.1``
``mesa_source`` references, declared control ``fortran_type`` annotations (from
declaring ``.inc`` / ``*_def.f90`` / ``*_ctrls_io.f90`` sources, ``#2024``),
K2/gcov/column-list ``evidence`` tokens, and ``internal_writes.toml`` site
coverage (reusing ``scripts/audit/extract_internal_writes.py``). Hand-edited
fields (``status``, ``transform``, ``issues``, ``notes``, and ``read_when``) as
well as fragment headers, comments, key order, and blank lines are preserved
byte-for-byte.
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

from spyres.extras.registry import HOOK_REGISTRY
from spyres.migrate import check, routines, schema, store

DEFAULT_INTERNAL_WRITES_SCRIPT_REL: pathlib.Path = (
    pathlib.Path("scripts") / "audit" / "extract_internal_writes.py"
)
DEFAULT_NAMELIST_KEYS_REL: pathlib.Path = (
    pathlib.Path("crates")
    / "spyres-schema"
    / "data"
    / "mesa_26_4_1_namelist_keys.txt"
)
NONRUNTIME_TEST_REL: pathlib.Path = (
    pathlib.Path("tests") / "migrate" / "test_migration_map_nonruntime.py"
)
ALL_COLUMNS_ORACLE_SUMMARY_REL: pathlib.Path = (
    pathlib.Path("benchmarks")
    / "fortran_mesa"
    / "all_columns_oracle"
    / "comparison_summary.json"
)
STAR_FIELD_ACCESSOR_REL: pathlib.Path = (
    pathlib.Path("crates")
    / "spyres-star"
    / "src"
    / "state"
    / "field_accessor.rs"
)
BINARY_FIELD_ACCESSOR_REL: pathlib.Path = (
    pathlib.Path("crates")
    / "spyres-binary"
    / "src"
    / "system"
    / "field_accessor.rs"
)
CASE_MANIFEST_REL: pathlib.Path = (
    pathlib.Path("benchmarks") / "history_harness" / "case_manifest.toml"
)
ROUTINE_INVENTORY_REL: pathlib.Path = (
    pathlib.Path("benchmarks") / "dashboard" / "routine_inventory.json"
)
MAX_CASE_EVIDENCE_TOKENS: int = 3
IMPLEMENTED_STATUSES: frozenset[str] = frozenset(
    {"ported", "partial", "inert_unless_enabled"}
)
OPTIONAL_EVIDENCE_STATUSES: frozenset[str] = frozenset(
    {"unimplemented", "deferred"}
)
NONRUNTIME_EVIDENCE: Mapping[str, str] = {
    "headless_plotting": (
        "test:tests/migrate/test_migration_map_nonruntime.py::"
        "test_headless_plotting_rows_accepted_with_no_runtime_effect"
    ),
    "unused": (
        "test:tests/migrate/test_migration_map_nonruntime.py::"
        "test_unused_rows_accepted_with_no_runtime_effect"
    ),
    "not_applicable": (
        "test:tests/migrate/test_migration_map_nonruntime.py::"
        "test_not_applicable_rows_accepted_with_no_runtime_effect"
    ),
}
_KNOWN_NAMELISTS: frozenset[str] = frozenset(
    {
        "controls",
        "star_job",
        "eos",
        "kap",
        "colors",
        "binary_controls",
        "binary_job",
        "astero_search_controls",
        "pgstar",
        "pgbinary",
        "astero_pgstar_controls",
    }
)
_FIELD_DESCRIPTOR_RE: re.Pattern[str] = re.compile(
    r"FieldDescriptor\s*\{(.*?)\}",
    re.DOTALL,
)
_FIELD_NAME_RE: re.Pattern[str] = re.compile(r'mesa_name:\s*"([^"]+)"')
_FIELD_READABLE_RE: re.Pattern[str] = re.compile(r"readable:\s*(true|false)")
_COL_INCLUDE_RE: re.Pattern[str] = re.compile(
    r"include\s+'([^']+)'|include\s+\"([^\"]+)\"",
    re.IGNORECASE,
)
_DEREF_IDENT_RE: re.Pattern[str] = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*%\s*"
    r"(?:(job)\s*%\s*)?([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)
_BARE_IDENT_RE: re.Pattern[str] = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_ALL_COLUMNS_PREFIX_MAP: Mapping[str, str] = {
    "history:cz_log_xa": "cz_log_h1",
    "history:cz_top_log_xa": "cz_top_log_h1",
    "history:max_eps_nuc_log_xa": "max_eps_nuc_log_h1",
}

HAND_EDITED_FIELDS: frozenset[str] = frozenset(
    {
        "status",
        "transform",
        "issues",
        "notes",
        "read_when",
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
_CATEGORY_NAME_BLOCK_RE: re.Pattern[str] = re.compile(
    r"pub\s+const\s+CATEGORY_NAME\s*:[^=]+=\s*\[(.*?)\];",
    re.DOTALL,
)
_ACTIVE_COLUMN_LIST_RE: re.Pattern[str] = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)(?:\s|$)"
)
_COMMENTED_COLUMN_LIST_RE: re.Pattern[str] = re.compile(
    r"^\s*!([A-Za-z_][A-Za-z0-9_]*)(?:\s*$|\s*!|\s+[a-z]{1,2}\d+\s*$)"
)
_INDENTED_SINGLE_COLUMN_LIST_RE: re.Pattern[str] = re.compile(
    r"^\s*!\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:!.*)?$"
)
_HOOK_EXACT_TRANSFORM_PREFIXES: frozenset[str] = frozenset(
    {
        "trait_method",
        "hook_handle",
        "combined_pair",
        "fn_port",
        "method",
        "aux_field",
        "hook_field",
        "state_struct",
        "binary_coordinator",
    }
)
_COLUMN_LIST_FILES: tuple[tuple[str, str], ...] = (
    ("history", "star/defaults/history_columns.list"),
    ("profile", "star/defaults/profile_columns.list"),
    ("binary_history", "binary/defaults/binary_history_columns.list"),
)
_COLUMN_DEF_FALLBACKS: Mapping[str, tuple[str, str]] = {
    "star/defaults/history_columns.list": (
        "star/private/star_history_def.f90",
        "history_column_name",
    ),
    "star/defaults/profile_columns.list": (
        "star/private/star_profile_def.f90",
        "profile_column_name",
    ),
}
_STAR_FIELD_INC_FILES: tuple[str, ...] = (
    "star_data/public/star_data_step_input.inc",
    "star_data/public/star_data_step_work.inc",
)
_STAR_FIELD_DEF_FILE: str = "star_data/public/star_data_def.f90"
_BINARY_FIELD_INC_FILE: str = "binary/public/binary_data.inc"
_BINARY_FIELD_DEF_FILE: str = "binary/public/binary_def.f90"
_FORTRAN_DECL_TYPE_RE: re.Pattern[str] = re.compile(
    r"^(real|integer|logical|character|complex|type)\b",
    re.IGNORECASE,
)
_FORTRAN_DIM_ATTR_RE: re.Pattern[str] = re.compile(
    r"^dimension\s*(\(.*\))$",
    re.IGNORECASE,
)
_FORTRAN_VAR_DECL_RE: re.Pattern[str] = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)]*\))?$"
)
_FORTRAN_CHAR_LEN_RE: re.Pattern[str] = re.compile(
    r"^character\((?!len=|kind=)(.+)\)$"
)
NAMELIST_TYPE_SOURCE_FILES: Mapping[str, tuple[str, ...]] = {
    "controls": (
        "star_data/private/star_controls.inc",
        "star_data/private/star_controls_dev.inc",
        "star/private/ctrls_io.f90",
    ),
    "star_job": (
        "star_data/private/star_job_controls.inc",
        "star_data/private/star_job_controls_dev.inc",
        "star/private/star_job_ctrls_io.f90",
    ),
    "pgstar": (
        "star_data/private/pgstar_controls.inc",
        "star/private/pgstar_ctrls_io.f90",
    ),
    "eos": ("eos/private/eos_ctrls_io.f90", "eos/public/eos_def.f90"),
    "kap": ("kap/private/kap_ctrls_io.f90", "kap/public/kap_def.f90"),
    "colors": (
        "colors/private/colors_ctrls_io.f90",
        "colors/public/colors_def.f90",
    ),
    "binary_controls": (
        "binary/public/binary_controls.inc",
        "binary/private/binary_ctrls_io.f90",
    ),
    "binary_job": (
        "binary/private/binary_job_controls.inc",
        "binary/private/binary_job_ctrls_io.f90",
    ),
    "pgbinary": (
        "binary/public/pgbinary_controls.inc",
        "binary/private/pgbinary_ctrls_io.f90",
    ),
    "astero_search_controls": ("astero/public/astero_def.f90",),
    "astero_pgstar_controls": ("astero/public/astero_def.f90",),
}
_CHEM_ELEMENTS_REL: pathlib.Path = (
    pathlib.Path("crates") / "spyres-chem" / "src" / "elements.rs"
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


def _load_chem_category_names(repo_root: pathlib.Path) -> frozenset[str]:
    elements_path = repo_root / _CHEM_ELEMENTS_REL
    if not elements_path.is_file():
        return frozenset()
    try:
        text = elements_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return frozenset()
    match = _CATEGORY_NAME_BLOCK_RE.search(text)
    if match is None:
        return frozenset()
    return frozenset(
        name.lower() for name in re.findall(r'"([^"]+)"', match[1])
    )


def _check_rust_target_identity(
    parsed: schema.RustTarget,
    resolved_path: str,
    *,
    mesa_name: str,
    category: str,
    transform: str,
    index: RustSymbolIndex,
    chem_categories: frozenset[str],
    repo_root: pathlib.Path | None,
) -> str | None:
    if not mesa_name or not category:
        return None
    bare = _bare_mesa_identifier(mesa_name, category)
    bare_low = bare.lower()
    leaves = [sym.rsplit("::", 1)[-1].lower() for sym in parsed.symbols]

    if category in {"control", "field"}:
        if transform == "identity":
            if not parsed.symbols:
                return (
                    f"rust_target {resolved_path!r} omits leaf symbol for "
                    f"{category} {mesa_name!r} (transform='identity')"
                )
            if bare_low not in leaves:
                return (
                    f"rust_target symbol leaf {parsed.symbol!r} does not match "
                    f"{category} {mesa_name!r} (expected {bare_low!r})"
                )
            return None
        if transform.startswith("rename:"):
            rhs = transform.split(":", 1)[1].strip()
            expected_leaf = re.split(r"::|\.", rhs)[-1].strip().lower()
            if not parsed.symbols or expected_leaf not in leaves:
                return (
                    f"rust_target symbol {parsed.symbol!r} does not match "
                    f"rename target {rhs!r} for {mesa_name!r}"
                )
            return None
        if category == "control" and transform.startswith("indexed_array:"):
            rhs = transform.split(":", 1)[1].strip()
            if "[]." in rhs:
                container, member = rhs.split("[].", 1)
                expected_leaves = {
                    container.strip().lower(),
                    member.strip().lower(),
                }
            else:
                expected_leaves = {rhs.lower()}
            if not parsed.symbols or not (expected_leaves & set(leaves)):
                return (
                    f"rust_target symbol {parsed.symbol!r} does not match "
                    f"indexed_array target {rhs!r} for {mesa_name!r}"
                )
            return None
        if category == "control" and transform.startswith("prefix_to_enum:"):
            rhs = transform.split(":", 1)[1].strip()
            if not parsed.symbols or rhs.lower() not in leaves:
                return (
                    f"rust_target symbol {parsed.symbol!r} does not match "
                    f"prefix_to_enum target {rhs!r} for {mesa_name!r}"
                )
            return None
        return None

    if category == "hook":
        if ":" in transform:
            prefix, rhs = transform.split(":", 1)
            rhs = rhs.strip()
            if prefix in _HOOK_EXACT_TRANSFORM_PREFIXES and rhs:
                if not any(
                    sym == rhs or sym.endswith(f"::{rhs}")
                    for sym in parsed.symbols
                ):
                    return (
                        f"rust_target symbol {parsed.symbol!r} does not match "
                        f"hook transform {transform!r} for {mesa_name!r}"
                    )
        return None

    if category == "column":
        if not parsed.symbols:
            return (
                f"rust_target {resolved_path!r} omits handler symbol for "
                f"column {mesa_name!r}"
            )
        if repo_root is None:
            return None
        target_file = repo_root / resolved_path
        try:
            raw_rs = target_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None
        raw_low = raw_rs.lower()
        if transform.startswith("family:"):
            token = (f"_{bare[2:]}_" if bare.startswith("l_") else bare).lower()
            if token in raw_low or bare_low in raw_low:
                return None
            return (
                f"rust_target {resolved_path!r} does not reference column "
                f"family token {token!r} for {mesa_name!r}"
            )
        if transform.startswith("prefix:"):
            if bare_low in raw_low:
                return None
            return (
                f"rust_target {resolved_path!r} does not reference column "
                f"prefix {bare!r} for {mesa_name!r}"
            )
        if transform == "header_item":
            if bare_low in raw_low:
                return None
            if (
                "format_star_profile_parts_with_eval_extras_impl"
                in parsed.symbols
            ):
                return None
        if bare_low in raw_low:
            return None
        if bare_low in chem_categories and (
            "categoryluminosity" in raw_low or "category_name" in raw_low
        ):
            return None
        # Check sibling module files for helper dispatch (e.g. parser/eval).
        parent = target_file.parent
        if parent.is_dir():
            for sib in sorted(parent.glob("*.rs")):
                if sib == target_file:
                    continue
                try:
                    sib_text = sib.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                if bare_low in sib_text.lower():
                    return None
        return (
            f"rust_target {resolved_path!r} (and sibling module files) do not "
            f"reference column {bare!r} for {mesa_name!r}"
        )

    return None


def resolve_rust_target(
    raw_target: str,
    *,
    index: RustSymbolIndex,
    mesa_name: str = "",
    category: str = "",
    transform: str = "",
    chem_categories: frozenset[str] = frozenset(),
    repo_root: pathlib.Path | None = None,
) -> tuple[str, str | None]:
    """Keep a valid ``rust_target`` or relocate it uniquely via ``index``.

    When ``mesa_name`` and ``category`` are provided, also validates that the
    target symbol aligns with the row identity and ``transform`` specification
    (rejecting bare struct paths for ``identity`` controls/fields, mismatched
    leaf names, mismatched hook trait methods, and unrelated column handlers).

    Args:
        raw_target: Current ``rust_target`` string (may be empty).
        index: Prebuilt :class:`RustSymbolIndex`.
        mesa_name: Optional row ``mesa_name`` for identity alignment checks.
        category: Optional generator category name.
        transform: Optional row ``transform`` specification.
        chem_categories: Optional lowercase nuclear burning category names.
        repo_root: Optional repository root for raw-text column checks.

    Returns:
        Tuple ``(resolved_target, error_message)``. On success
        ``error_message`` is ``None``; on missing, mismatched, or ambiguous
        relocation ``resolved_target`` equals ``raw_target`` and
        ``error_message`` explains why regeneration refused to accept it.
    """
    if not raw_target:
        return ("", None)
    try:
        parsed = schema.parse_rust_target(raw_target)
    except ValueError as exc:
        return (raw_target, str(exc))

    resolved_path: str | None = None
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
            resolved_path = parsed.path

    if resolved_path is None:
        if not parsed.symbols:
            return (
                raw_target,
                f"missing rust_target file {parsed.path!r} "
                "(no symbol to relocate)",
            )

        # Seed candidate files using the leading segment of each symbol path;
        # fall back to scanning all stripped files if an impl/re-export moved.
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
            resolved_path = matches[0]
        elif len(matches) > 1:
            orig_crate = _crate_of_rel_path(parsed.path)
            same_crate = [
                path
                for path in matches
                if _crate_of_rel_path(path) == orig_crate
            ]
            if len(same_crate) == 1:
                resolved_path = same_crate[0]
            else:
                return (
                    raw_target,
                    f"ambiguous relocation for {parsed.symbol!r}: "
                    f"candidates={matches}",
                )
        else:
            return (
                raw_target,
                f"unresolved Rust symbol {parsed.symbol!r} "
                f"(was in {parsed.path!r})",
            )

    id_err = _check_rust_target_identity(
        parsed,
        resolved_path,
        mesa_name=mesa_name,
        category=category,
        transform=transform,
        index=index,
        chem_categories=chem_categories,
        repo_root=repo_root,
    )
    if id_err is not None:
        return (raw_target, id_err)

    if resolved_path == parsed.path:
        return (raw_target, None)
    return (_format_rust_target(resolved_path, parsed), None)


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
        rf"^\s*(?:!!\s*)?{re.escape(ident)}(?:\s*\([^)]*\))?\s*=",
        re.IGNORECASE,
    )
    hits = [idx for idx, ln in enumerate(lines, start=1) if pattern.match(ln)]
    if len(hits) == 1:
        return hits[0]
    return None


def _is_valid_column_list_line(line: str, ident: str) -> bool:
    esc = re.escape(ident)
    patterns = (
        rf"^\s*{esc}(?:\s|$)",
        rf"^\s*!{esc}(?:\s|$)",
        rf"^\s*!\s+{esc}\s*(?:!.*)?$",
    )
    return any(re.match(pat, line, re.IGNORECASE) for pat in patterns)


def _find_column_list_line(lines: Sequence[str], ident: str) -> int | None:
    hits = [
        idx
        for idx, ln in enumerate(lines, start=1)
        if _is_valid_column_list_line(ln, ident)
    ]
    if len(hits) == 1:
        return hits[0]
    return None


def _find_column_def_fallback(
    col_list_rel: str,
    ident: str,
    *,
    mesa_dir: pathlib.Path,
    resolved_mesa: pathlib.Path,
    lines_cache: dict[str, list[str] | None],
) -> str | None:
    target = _COLUMN_DEF_FALLBACKS.get(col_list_rel)
    if target is None:
        return None
    def_rel, array_name = target
    if def_rel not in lines_cache:
        candidate = mesa_dir / def_rel
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if not resolved.is_relative_to(resolved_mesa):
            lines_cache[def_rel] = None
        elif candidate.is_file():
            text = candidate.read_text(encoding="utf-8", errors="replace")
            lines_cache[def_rel] = text.splitlines()
        else:
            lines_cache[def_rel] = None
    def_lines = lines_cache[def_rel]
    if def_lines is None:
        return None
    exact_pat = re.compile(
        rf"^\s*{re.escape(array_name)}\s*\([^)]*\)\s*=\s*['\"]"
        rf"{re.escape(ident)}['\"]"
    )
    exact_hits = [
        idx for idx, ln in enumerate(def_lines, start=1) if exact_pat.match(ln)
    ]
    if len(exact_hits) == 1:
        return f"{def_rel}:{exact_hits[0]}"
    ci_pat = re.compile(exact_pat.pattern, re.IGNORECASE)
    ci_hits = [
        idx for idx, ln in enumerate(def_lines, start=1) if ci_pat.match(ln)
    ]
    if len(ci_hits) == 1:
        return f"{def_rel}:{ci_hits[0]}"
    return None


def _strip_fortran_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "!" and not in_sq and not in_dq:
            return line[:idx]
    return line


def _find_fortran_ident_line(
    lines: Sequence[str], ident: str, category: str
) -> int | None:
    esc = re.escape(ident)
    preferred: list[int] = []
    fallback: list[int] = []
    for idx, raw in enumerate(lines, start=1):
        code = _strip_fortran_comment(raw)
        if not code.strip():
            continue
        if category == "field" and re.search(
            rf"::.*\b{esc}\b", code, re.IGNORECASE
        ):
            preferred.append(idx)
        elif category == "hook" and re.search(
            rf"\b(?:procedure|subroutine|function)\b.*\b{esc}\b",
            code,
            re.IGNORECASE,
        ):
            preferred.append(idx)
        elif category == "column" and re.search(
            rf"'{esc}'", code, re.IGNORECASE
        ):
            preferred.append(idx)
        if re.search(rf"\b{esc}\b", code, re.IGNORECASE):
            fallback.append(idx)
    if len(preferred) == 1:
        return preferred[0]
    if len(fallback) == 1:
        return fallback[0]
    return None


def _dynamic_column_span_matches(
    rel_path: str,
    ident: str,
    transform: str,
    span_text: str,
) -> bool:
    span_low = span_text.lower()
    if transform.startswith("family:"):
        token = f"_{ident[2:]}_" if ident.startswith("l_") else f"{ident}_"
        if token.lower() in span_low:
            return True
    if (
        rel_path == "colors/private/colors_history.f90"
        and len(ident) == 1
        and "filter_name" in span_low
    ):
        return True
    if (
        rel_path == "astero/private/extras_support.f90"
        and ident in {"a_div_r", "correction_r"}
        and ("surf_coef1_name" in span_low or "surf_coef2_name" in span_low)
    ):
        return True
    return False


def _format_relocated_source(
    rel_path: str,
    relocated: int,
    parsed: schema.SourceCitation,
    total_lines: int,
) -> str | None:
    span = parsed.line_end - parsed.line_start
    if relocated + span > total_lines:
        return None
    spec = f"{relocated}" if span == 0 else f"{relocated}-{relocated + span}"
    return f"{rel_path}:{spec}"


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
    transform: str = "",
) -> tuple[str, str | None]:
    """Validate or relocate a ``mesa_source`` line against ``mesa_dir``.

    Locates the row's bare identifier in ``lines[line_start-1:line_end]`` for
    every category (controls in ``.defaults``, columns in ``*_columns.list``
    and ``.f90``, fields in ``*.inc``/``.f90``, hooks at pointer/procedure
    declarations, and routines/internal writes when present). Relocates
    uniquely shifted control, column, field, and hook lines and fails loudly
    when absent or ambiguous.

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
        transform: Optional row ``transform`` specification (used for
            ``column`` directive/prefix/family checks).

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
    is_col_list = rel_path.endswith("_columns.list") and category == "column"

    if parsed.line_end <= len(lines):
        span_lines = lines[parsed.line_start - 1 : parsed.line_end]
        span_text = "\n".join(span_lines)

        if is_defaults:
            def_pat = re.compile(
                rf"^\s*(?:!!\s*)?{re.escape(ident)}(?:\s*\([^)]*\))?\s*=",
                re.IGNORECASE | re.MULTILINE,
            )
            if def_pat.search(span_text) is not None:
                return (raw_source, None)
            relocated = _find_defaults_definition_line(lines, ident)
            if relocated is not None:
                updated = _format_relocated_source(
                    rel_path, relocated, parsed, len(lines)
                )
                if updated is not None:
                    return (updated, None)
            if re.search(rf"\b{re.escape(ident)}\b", span_text, re.IGNORECASE):
                return (raw_source, None)
            return (
                raw_source,
                f"control {ident!r} not found at {raw_source!r} and no unique "
                f"definition line exists in {rel_path}",
            )

        if is_col_list:
            if transform.startswith(("directive:", "prefix:")):
                if re.search(
                    rf"\b{re.escape(ident)}\b", span_text, re.IGNORECASE
                ):
                    return (raw_source, None)
            elif any(
                _is_valid_column_list_line(ln, ident) for ln in span_lines
            ):
                return (raw_source, None)
            relocated = _find_column_list_line(lines, ident)
            if relocated is not None:
                updated = _format_relocated_source(
                    rel_path, relocated, parsed, len(lines)
                )
                if updated is not None:
                    return (updated, None)
            def_fallback = _find_column_def_fallback(
                rel_path,
                ident,
                mesa_dir=mesa_dir,
                resolved_mesa=resolved_mesa,
                lines_cache=lines_cache,
            )
            if def_fallback is not None:
                return (def_fallback, None)
            return (
                raw_source,
                f"column {ident!r} not found at {raw_source!r} and no unique "
                f"column entry exists in {rel_path}",
            )

        if re.search(rf"\b{re.escape(ident)}\b", span_text, re.IGNORECASE):
            return (raw_source, None)
        # Fixed-form .f files emitted by trefor (STELLA) omit whitespace
        # between the header keyword and procedure name (e.g. SubroutineOpacit,
        # BlockDataazdat, BLOCKDATAEVEDAT).
        if (
            category == "routine"
            and rel_path.lower().endswith(".f")
            and re.search(
                rf"(?im)^\s*(?:subroutine|block\s*data|program|"
                rf"[a-z0-9_*()]*function){re.escape(ident)}(?:\b|$)",
                span_text,
            )
        ):
            return (raw_source, None)
        if category == "column" and _dynamic_column_span_matches(
            rel_path, ident, transform, span_text
        ):
            return (raw_source, None)
        if category in {"column", "field", "hook"}:
            relocated = _find_fortran_ident_line(lines, ident, category)
            if relocated is not None:
                updated = _format_relocated_source(
                    rel_path, relocated, parsed, len(lines)
                )
                if updated is not None:
                    return (updated, None)
        return (
            raw_source,
            f"{category} {ident!r} not found at {raw_source!r} and no unique "
            f"location exists in {rel_path}",
        )

    if is_defaults:
        relocated = _find_defaults_definition_line(lines, ident)
        if relocated is not None:
            return (f"{rel_path}:{relocated}", None)
    elif is_col_list:
        relocated = _find_column_list_line(lines, ident)
        if relocated is not None:
            return (f"{rel_path}:{relocated}", None)
        def_fallback = _find_column_def_fallback(
            rel_path,
            ident,
            mesa_dir=mesa_dir,
            resolved_mesa=resolved_mesa,
            lines_cache=lines_cache,
        )
        if def_fallback is not None:
            return (def_fallback, None)
    elif category in {"column", "field", "hook"}:
        relocated = _find_fortran_ident_line(lines, ident, category)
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
    updates_by_index: Mapping[int, Mapping[str, str | list[str]]],
    inserts_by_index: Mapping[int, Mapping[str, str]] | None = None,
) -> str:
    """Replace or insert generated basic-string or list lines in blocks."""
    has_inserts = bool(inserts_by_index)
    if not updates_by_index and not has_inserts:
        return original_text

    lines = original_text.splitlines(keepends=True)
    current_idx = -1
    current_table = ""
    pending_inserts: dict[str, str] = {}
    out: list[str] = []

    def _flush_pending(newline: str) -> None:
        if not pending_inserts:
            return
        for key, val in pending_inserts.items():
            out.append(
                f"{key} = {json.dumps(val, ensure_ascii=False)}{newline}"
            )
        pending_inserts.clear()

    for line in lines:
        stripped_nl = line.rstrip("\r\n")
        newline = line[len(stripped_nl) :] or "\n"
        header_match = _BLOCK_HEADER_RE.match(stripped_nl)
        if header_match is not None:
            _flush_pending(newline)
            current_table = header_match.group(1)
            if current_table == table_name:
                current_idx += 1
                if inserts_by_index and current_idx in inserts_by_index:
                    pending_inserts = dict(inserts_by_index[current_idx])
                else:
                    pending_inserts = {}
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
                        f"{str_match.group('suffix')}{line[len(stripped_nl) :]}"
                    )
                else:
                    out.append(f"{key} = {new_val}{line[len(stripped_nl) :]}")
                if key == "mesa_source" and "fortran_type" in pending_inserts:
                    ft_val = pending_inserts.pop("fortran_type")
                    ft_json = json.dumps(ft_val, ensure_ascii=False)
                    out.append(f"fortran_type = {ft_json}{newline}")
                continue
        out.append(line)
        if current_table == table_name and pending_inserts:
            key_match = _KEY_ASSIGN_RE.match(stripped_nl)
            if key_match is not None and key_match.group(1) == "mesa_source":
                ft_val = pending_inserts.pop("fortran_type", "")
                if ft_val:
                    ft_json = json.dumps(ft_val, ensure_ascii=False)
                    out.append(f"fortran_type = {ft_json}{newline}")

    _flush_pending("\n")
    updated = "".join(out)
    # Fail closed if the surgical patch ever produced invalid TOML.
    tomllib.loads(updated)
    return updated


def _split_fortran_top_level(text: str, sep: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    in_sq = False
    in_dq = False
    for ch in text:
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch in "([":
                depth += 1
            elif ch in ")]" and depth > 0:
                depth -= 1
            elif ch == sep and depth == 0:
                out.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def _iter_fortran_statements(path: pathlib.Path) -> list[str]:
    statements: list[str] = []
    buf: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        code = _strip_fortran_comment(raw).strip()
        if not code:
            continue
        if buf and code.startswith("&"):
            code = code[1:].lstrip()
        has_cont = code.endswith("&")
        if has_cont:
            code = code[:-1].rstrip()
        buf.append(code)
        if not has_cont:
            joined = " ".join(part for part in buf if part).strip()
            for sub in _split_fortran_top_level(joined, ";"):
                if sub:
                    statements.append(sub)
            buf = []
    if buf:
        joined = " ".join(part for part in buf if part).strip()
        if joined:
            statements.append(joined)
    return statements


def _normalize_fortran_type(raw_base: str, dim: str | None) -> str:
    base = re.sub(r"\s+", "", raw_base).lower()
    char_match = _FORTRAN_CHAR_LEN_RE.fullmatch(base)
    if char_match is not None:
        base = f"character(len={char_match.group(1)})"
    if dim:
        dim_norm = re.sub(r"\s+", "", dim).lower()
        return f"{base}, dimension{dim_norm}"
    return base


def _parse_declared_types_from_file(
    path: pathlib.Path,
) -> dict[str, set[str]]:
    decls: dict[str, set[str]] = collections.defaultdict(set)
    for stmt in _iter_fortran_statements(path):
        if "::" not in stmt:
            continue
        lhs, rhs = stmt.split("::", 1)
        lhs_s = lhs.strip()
        if _FORTRAN_DECL_TYPE_RE.match(lhs_s) is None:
            continue
        if re.search(r"\bintent\s*\(", lhs_s, re.IGNORECASE):
            continue
        if re.search(r"\bparameter\b", lhs_s, re.IGNORECASE):
            continue
        attrs = _split_fortran_top_level(lhs_s, ",")
        raw_base = attrs[0]
        dim_attr: str | None = None
        for attr in attrs[1:]:
            dim_match = _FORTRAN_DIM_ATTR_RE.match(attr.strip())
            if dim_match is not None:
                dim_attr = dim_match.group(1)
        for decl in _split_fortran_top_level(rhs, ","):
            lhs_var = _split_fortran_top_level(decl, "=")[0].strip()
            var_match = _FORTRAN_VAR_DECL_RE.match(lhs_var)
            if var_match is None:
                continue
            name = var_match.group(1).lower()
            dim = var_match.group(2) or dim_attr
            decls[name].add(_normalize_fortran_type(raw_base, dim))
    return decls


def _load_namelist_fortran_types(
    mesa_dir: pathlib.Path,
    namelist: str,
    cache: dict[str, dict[str, tuple[str, ...]] | None],
    errors: list[str],
) -> dict[str, tuple[str, ...]] | None:
    if namelist in cache:
        return cache[namelist]
    rel_paths = NAMELIST_TYPE_SOURCE_FILES.get(namelist)
    if rel_paths is None:
        errors.append(
            f"fortran_type: no declaring source files registered for namelist "
            f"{namelist!r}"
        )
        cache[namelist] = None
        return None
    missing = [rel for rel in rel_paths if not (mesa_dir / rel).is_file()]
    if missing:
        for rel in missing:
            errors.append(
                f"fortran_type: missing declaring MESA file {mesa_dir / rel} "
                f"for namelist {namelist!r}"
            )
        cache[namelist] = None
        return None
    merged: dict[str, set[str]] = collections.defaultdict(set)
    for rel in rel_paths:
        for name, types in _parse_declared_types_from_file(
            mesa_dir / rel
        ).items():
            merged[name] |= types
    frozen = {name: tuple(sorted(types)) for name, types in merged.items()}
    cache[namelist] = frozen
    return frozen


@dataclasses.dataclass(frozen=True, slots=True)
class CaseReachedIndex:
    """Line-span gcov census index mapping MESA routines to strict cases."""

    cases: tuple[str, ...]
    file_spans: Mapping[str, tuple[tuple[int, int, int], ...]]

    def mask_for_line(self, rel_path: str, line: int) -> int:
        """Return the case bitmask of the tightest routine enclosing line."""
        spans = self.file_spans.get(rel_path)
        if not spans:
            return 0
        best_len: int | None = None
        best_mask = 0
        for first, last, mask in spans:
            if first <= line <= last:
                span_len = last - first
                if best_len is None or span_len < best_len:
                    best_len = span_len
                    best_mask = mask
        return best_mask

    def cases_for_mask(
        self, mask: int, *, limit: int = MAX_CASE_EVIDENCE_TOKENS
    ) -> tuple[str, ...]:
        """Return up to ``limit`` sorted ``case:<id>`` tokens for ``mask``."""
        if not mask or not self.cases:
            return ()
        hits = sorted(
            f"case:{self.cases[idx]}"
            for idx in range(len(self.cases))
            if (mask >> idx) & 1
        )
        return tuple(hits[:limit])


@dataclasses.dataclass(frozen=True, slots=True)
class EvidenceContext:
    """Precomputed mechanical evidence and ``python_name`` lookup tables."""

    valid_cases: frozenset[str] | None
    has_nonruntime_test: bool
    has_unevidenced_ratchet: bool
    unevidenced_issue: str
    star_field_readable: Mapping[str, bool]
    binary_field_readable: Mapping[str, bool]
    all_columns_matches: frozenset[str]
    case_reached: CaseReachedIndex | None
    k2_control_cases: Mapping[tuple[str, str], tuple[str, ...]]
    column_list_cases: Mapping[str, tuple[str, ...]]
    gcov_control_cases: Mapping[tuple[str, str], tuple[str, ...]]
    gcov_star_field_cases: Mapping[str, tuple[str, ...]]
    gcov_binary_field_cases: Mapping[str, tuple[str, ...]]
    gcov_hook_cases: Mapping[str, tuple[str, ...]]


def _parse_field_catalog_readability(rs_path: pathlib.Path) -> dict[str, bool]:
    if not rs_path.is_file():
        return {}
    try:
        text = rs_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    out: dict[str, bool] = {}
    for match in _FIELD_DESCRIPTOR_RE.finditer(text):
        body = match.group(1)
        name_m = _FIELD_NAME_RE.search(body)
        read_m = _FIELD_READABLE_RE.search(body)
        if name_m is not None and read_m is not None:
            out[name_m.group(1).lower()] = read_m.group(1) == "true"
    return out


def _load_all_columns_oracle_matches(repo_root: pathlib.Path) -> frozenset[str]:
    summary_path = repo_root / ALL_COLUMNS_ORACLE_SUMMARY_REL
    if not summary_path.is_file():
        return frozenset()
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return frozenset()
    matched = data.get("matched_columns", ())
    if not isinstance(matched, list):
        return frozenset()
    return frozenset(str(name) for name in matched if isinstance(name, str))


def _inventory_canonical_id(
    row: Sequence[Any], all_rows: Sequence[Sequence[Any]]
) -> str:
    name = str(row[0])
    parent = str(row[2])
    base = f"{parent}::{name}" if parent else name
    if name:
        name_low = name.lower()
        parent_low = parent.lower()
        if parent:
            hits = sum(
                1
                for other in all_rows
                if str(other[0]).lower() == name_low
                and str(other[2]).lower() == parent_low
            )
        else:
            hits = sum(
                1 for other in all_rows if str(other[0]).lower() == name_low
            )
        if hits == 1:
            return base
    return f"{base}@{int(row[3])}"


def _load_case_reached_index(
    repo_root: pathlib.Path,
) -> CaseReachedIndex | None:
    inv_path = repo_root / ROUTINE_INVENTORY_REL
    if not inv_path.is_file():
        return None
    try:
        from spyres.testing.inventory import _case_reached, routine_inventory

        cr_data = _case_reached.load(repo_root)
        if cr_data.get("state") != "current":
            return None
        cr_cases = tuple(str(c) for c in cr_data["cases"])
        cr_masks: dict[str, int] = dict(cr_data["masks"])
        inv = routine_inventory.load_inventory(inv_path)
    except (
        ImportError,
        OSError,
        ValueError,
        KeyError,
        tomllib.TOMLDecodeError,
    ):
        return None
    file_spans: dict[str, tuple[tuple[int, int, int], ...]] = {}
    for up, rec in inv.get("files", {}).items():
        rows = rec.get("routines", ())
        spans: list[tuple[int, int, int]] = []
        for row in rows:
            rname = str(row[0])
            cid = _inventory_canonical_id(row, rows)
            mask = (
                cr_masks.get(f"{up}:{cid}")
                or cr_masks.get(f"{up}:{rname}")
                or 0
            )
            spans.append((int(row[3]), int(row[4]), mask))
        file_spans[str(up)] = tuple(spans)
    return CaseReachedIndex(cases=cr_cases, file_spans=file_spans)


def _walk_config_controls(
    section: str,
    table: Mapping[str, Any],
    cid: str,
    out: dict[tuple[str, str], set[str]],
) -> None:
    sec_low = section.lower()
    if sec_low in {"run", "inputs", "extras", "outputs", "columns"}:
        return
    if sec_low in _KNOWN_NAMELISTS:
        for key, val in table.items():
            if isinstance(val, Mapping):
                continue
            bare = key.split("(", 1)[0].strip().lower()
            if bare:
                out.setdefault((sec_low, bare), set()).add(cid)
        return
    for sub_key, sub_val in table.items():
        if isinstance(sub_val, Mapping):
            _walk_config_controls(str(sub_key), sub_val, cid, out)


def _load_k2_control_cases(
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
) -> dict[tuple[str, str], tuple[str, ...]]:
    manifest_path = repo_root / CASE_MANIFEST_REL
    if not manifest_path.is_file():
        return {}
    try:
        from spyres.migrate import convert, store

        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        mm = store.load_migration_map(
            repo_root / "benchmarks" / "migration_map",
            include_routines=False,
        )
    except (ImportError, OSError, ValueError, tomllib.TOMLDecodeError):
        return {}
    hits: dict[tuple[str, str], set[str]] = {}
    for case in manifest.get("cases", ()):
        if not isinstance(case, Mapping):
            continue
        suite = str(case.get("suite", "")).strip()
        cname = str(case.get("case", "")).strip()
        if not suite or not cname:
            continue
        cdir = mesa_dir / suite / "test_suite" / cname
        if not cdir.is_dir():
            continue
        cid = f"{suite}/{cname}"
        try:
            res = convert.convert_case(
                cdir,
                mesa_dir=mesa_dir,
                repo_root=repo_root,
                suite=suite,
                validate=False,
                migration_map=mm,
            )
        except Exception:
            continue
        for sec, val in res.parsed_config.items():
            if isinstance(val, Mapping):
                _walk_config_controls(str(sec), val, cid, hits)
            elif isinstance(val, list):
                for entry in val:
                    if isinstance(entry, Mapping):
                        _walk_config_controls(str(sec), entry, cid, hits)
    return {
        key: tuple(f"case:{c}" for c in sorted(vals)[:MAX_CASE_EVIDENCE_TOKENS])
        for key, vals in hits.items()
    }


def _expand_column_list(
    path: pathlib.Path,
    seen: set[pathlib.Path],
    depth: int = 0,
) -> list[str]:
    if depth > 6 or not path.is_file():
        return []
    resolved = path.resolve()
    if resolved in seen:
        return []
    seen.add(resolved)
    out: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        code = raw.split("!", 1)[0].strip()
        if not code:
            continue
        inc_m = _COL_INCLUDE_RE.match(code)
        if inc_m is not None:
            inc = inc_m.group(1) or inc_m.group(2)
            out.append("include")
            if inc:
                out.extend(
                    _expand_column_list(path.parent / inc, seen, depth + 1)
                )
            continue
        out.append(code.split()[0].lower())
    return out


def _load_column_list_cases(
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
) -> dict[str, tuple[str, ...]]:
    manifest_path = repo_root / CASE_MANIFEST_REL
    if not manifest_path.is_file():
        return {}
    try:
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    def_hist = _expand_column_list(
        mesa_dir / "star" / "defaults" / "history_columns.list", set()
    )
    def_prof = _expand_column_list(
        mesa_dir / "star" / "defaults" / "profile_columns.list", set()
    )
    def_bin = _expand_column_list(
        mesa_dir / "binary" / "defaults" / "binary_history_columns.list", set()
    )
    hits: dict[str, set[str]] = {}
    for case in manifest.get("cases", ()):
        if not isinstance(case, Mapping):
            continue
        suite = str(case.get("suite", "")).strip()
        cname = str(case.get("case", "")).strip()
        if not suite or not cname:
            continue
        cdir = mesa_dir / suite / "test_suite" / cname
        cid = f"{suite}/{cname}"
        if suite in {"star", "astero"}:
            hp = cdir / "history_columns.list"
            cols = _expand_column_list(hp, set()) if hp.is_file() else def_hist
            for col in cols:
                hits.setdefault(f"history:{col}", set()).add(cid)
            pp = cdir / "profile_columns.list"
            cols = _expand_column_list(pp, set()) if pp.is_file() else def_prof
            for col in cols:
                hits.setdefault(f"profile:{col}", set()).add(cid)
        elif suite == "binary":
            bp = cdir / "binary_history_columns.list"
            cols = _expand_column_list(bp, set()) if bp.is_file() else def_bin
            for col in cols:
                hits.setdefault(f"binary_history:{col}", set()).add(cid)
    return {
        key: tuple(f"case:{c}" for c in sorted(vals)[:MAX_CASE_EVIDENCE_TOKENS])
        for key, vals in hits.items()
    }


def _scan_gcov_ident_cases(
    map_dir: pathlib.Path,
    mesa_dir: pathlib.Path,
    cr_index: CaseReachedIndex | None,
) -> tuple[
    dict[tuple[str, str], tuple[str, ...]],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
]:
    if cr_index is None:
        return ({}, {}, {}, {})
    ctrls_by_nl: dict[str, set[str]] = collections.defaultdict(set)
    for fn in sorted(map_dir.glob("controls*.toml")):
        try:
            data = tomllib.loads(fn.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        for row in data.get("rows", ()):
            if (
                isinstance(row, Mapping)
                and str(row.get("status", "")) in IMPLEMENTED_STATUSES
            ):
                nl = str(row.get("namelist", "")).strip().lower()
                nm = str(row.get("mesa_name", "")).strip().lower()
                if nl and nm:
                    ctrls_by_nl[nl].add(nm)
    star_ctrls = ctrls_by_nl.get("controls", set()) | ctrls_by_nl.get(
        "star_job", set()
    )
    bin_ctrls = ctrls_by_nl.get("binary_controls", set()) | ctrls_by_nl.get(
        "binary_job", set()
    )
    mod_ctrls: dict[str, dict[str, set[str]]] = {
        "eos": {"eos": ctrls_by_nl.get("eos", set())},
        "kap": {"kap": ctrls_by_nl.get("kap", set())},
        "colors": {"colors": ctrls_by_nl.get("colors", set())},
        "astero": {
            "astero_search_controls": ctrls_by_nl.get(
                "astero_search_controls", set()
            )
        },
    }
    fstar_low: set[str] = set()
    fstar_path = map_dir / "fields_star.toml"
    if fstar_path.is_file():
        for row in tomllib.loads(fstar_path.read_text(encoding="utf-8")).get(
            "rows", ()
        ):
            if str(row.get("status", "")) in IMPLEMENTED_STATUSES:
                fstar_low.add(
                    str(row.get("mesa_name", "")).split(":", 1)[-1].lower()
                )
    fbin_low: set[str] = set()
    fbin_path = map_dir / "fields.toml"
    if fbin_path.is_file():
        for row in tomllib.loads(fbin_path.read_text(encoding="utf-8")).get(
            "rows", ()
        ):
            nm = str(row.get("mesa_name", ""))
            if (
                str(row.get("status", "")) in IMPLEMENTED_STATUSES
                and nm != "star_age"
            ):
                fbin_low.add(nm.split(":", 1)[-1].lower())
    hook_low: set[str] = set()
    hooks_path = map_dir / "hooks.toml"
    if hooks_path.is_file():
        for row in tomllib.loads(hooks_path.read_text(encoding="utf-8")).get(
            "rows", ()
        ):
            if str(row.get("status", "")) in IMPLEMENTED_STATUSES:
                hook_low.add(
                    str(row.get("mesa_name", "")).split(":", 1)[-1].lower()
                )

    ctrl_masks: dict[tuple[str, str], int] = collections.defaultdict(int)
    fstar_masks: dict[str, int] = collections.defaultdict(int)
    fbin_masks: dict[str, int] = collections.defaultdict(int)
    hook_masks: dict[str, int] = collections.defaultdict(int)

    for up, spans in cr_index.file_spans.items():
        reached = [(a, b, m) for a, b, m in spans if m]
        if not reached:
            continue
        fpath = mesa_dir / up
        if not fpath.is_file():
            continue
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        mod = up.split("/", 1)[0]
        local_nl_sets = mod_ctrls.get(mod, {})
        for a, b, mask in reached:
            for ln in lines[max(0, a - 1) : b]:
                code = _strip_fortran_comment(ln)
                if not code:
                    continue
                for m_obj in _DEREF_IDENT_RE.finditer(code):
                    recv = m_obj.group(1).lower()
                    is_job = m_obj.group(2) is not None
                    ident = m_obj.group(3).lower()
                    if recv == "s":
                        if is_job:
                            if ident in ctrls_by_nl.get("star_job", ()):
                                ctrl_masks[("star_job", ident)] |= mask
                        else:
                            if ident in star_ctrls:
                                for nl in ("controls", "star_job"):
                                    if ident in ctrls_by_nl.get(nl, ()):
                                        ctrl_masks[(nl, ident)] |= mask
                            if ident in fstar_low and mod in {
                                "star",
                                "astero",
                                "binary",
                            }:
                                fstar_masks[ident] |= mask
                            if ident in hook_low:
                                hook_masks[ident] |= mask
                    elif recv == "b" and mod == "binary":
                        if is_job:
                            if ident in ctrls_by_nl.get("binary_job", ()):
                                ctrl_masks[("binary_job", ident)] |= mask
                        else:
                            if ident in bin_ctrls:
                                for nl in ("binary_controls", "binary_job"):
                                    if ident in ctrls_by_nl.get(nl, ()):
                                        ctrl_masks[(nl, ident)] |= mask
                            if ident in fbin_low:
                                fbin_masks[ident] |= mask
                            if ident in hook_low:
                                hook_masks[ident] |= mask
                    elif local_nl_sets:
                        for nl, names in local_nl_sets.items():
                            if ident in names:
                                ctrl_masks[(nl, ident)] |= mask
                if local_nl_sets or mod == "astero":
                    for ident in _BARE_IDENT_RE.findall(code):
                        il = ident.lower()
                        for nl, names in local_nl_sets.items():
                            if il in names:
                                ctrl_masks[(nl, il)] |= mask
                        if il in hook_low:
                            hook_masks[il] |= mask

    return (
        {k: cr_index.cases_for_mask(m) for k, m in ctrl_masks.items() if m},
        {k: cr_index.cases_for_mask(m) for k, m in fstar_masks.items() if m},
        {k: cr_index.cases_for_mask(m) for k, m in fbin_masks.items() if m},
        {k: cr_index.cases_for_mask(m) for k, m in hook_masks.items() if m},
    )


def _build_evidence_context(
    map_dir: pathlib.Path,
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path | None,
) -> EvidenceContext:
    valid_cases, _ = check.load_case_manifest_ids(repo_root)
    has_nonruntime = (repo_root / NONRUNTIME_TEST_REL).is_file()
    ratchet_path = map_dir.parent / check.DEFAULT_UNEVIDENCED_RATCHET_NAME
    has_ratchet = ratchet_path.is_file()
    ratchet_issue = check.DEFAULT_UNEVIDENCED_ISSUE
    if has_ratchet:
        loaded_r, _ = check.load_unevidenced_ratchet(ratchet_path)
        if loaded_r is not None:
            ratchet_issue = loaded_r.tracking_issue
    star_readable = _parse_field_catalog_readability(
        repo_root / STAR_FIELD_ACCESSOR_REL
    )
    bin_readable = _parse_field_catalog_readability(
        repo_root / BINARY_FIELD_ACCESSOR_REL
    )
    all_col_matches = _load_all_columns_oracle_matches(repo_root)
    cr_index = _load_case_reached_index(repo_root)
    if mesa_dir is not None:
        k2_ctrls = _load_k2_control_cases(repo_root, mesa_dir)
        col_cases = _load_column_list_cases(repo_root, mesa_dir)
        g_ctrls, g_fstar, g_fbin, g_hooks = _scan_gcov_ident_cases(
            map_dir, mesa_dir, cr_index
        )
    else:
        k2_ctrls = {}
        col_cases = {}
        g_ctrls = {}
        g_fstar = {}
        g_fbin = {}
        g_hooks = {}
    return EvidenceContext(
        valid_cases=valid_cases,
        has_nonruntime_test=has_nonruntime,
        has_unevidenced_ratchet=has_ratchet,
        unevidenced_issue=ratchet_issue,
        star_field_readable=star_readable,
        binary_field_readable=bin_readable,
        all_columns_matches=all_col_matches,
        case_reached=cr_index,
        k2_control_cases=k2_ctrls,
        column_list_cases=col_cases,
        gcov_control_cases=g_ctrls,
        gcov_star_field_cases=g_fstar,
        gcov_binary_field_cases=g_fbin,
        gcov_hook_cases=g_hooks,
    )


def _conforming_tokens(
    raw_evidence: str,
    valid_cases: frozenset[str] | None,
) -> tuple[list[str], list[str]]:
    case_toks: list[str] = []
    other_toks: list[str] = []
    for tok in raw_evidence.split():
        if (
            schema.find_source_path_evidence(tok, valid_cases=valid_cases)
            is None
        ):
            if tok.startswith("case:") or (
                "/" in tok
                and not tok.startswith(("oracle:", "test:"))
                and not tok.endswith(".py")
            ):
                norm = tok if tok.startswith("case:") else f"case:{tok}"
                case_toks.append(norm)
            else:
                other_toks.append(tok)
    return (case_toks, other_toks)


def _derive_python_name(
    spec: FragmentSpec,
    entry: Mapping[str, Any],
    ev_ctx: EvidenceContext,
) -> str | None:
    status = str(entry.get("status", ""))
    mesa_name = str(entry.get("mesa_name", ""))
    if spec.category == "control":
        nl = str(entry.get("namelist", "")).strip().lower()
        if not nl:
            return None
        if status in IMPLEMENTED_STATUSES:
            return f"{nl}.{mesa_name.lower()}"
        return ""
    if spec.category == "field":
        if spec.filename == "fields_star.toml" or mesa_name.startswith("star:"):
            cat = ev_ctx.star_field_readable
        else:
            cat = ev_ctx.binary_field_readable
        if not cat:
            return None
        if status not in IMPLEMENTED_STATUSES:
            return ""
        readable = cat.get(mesa_name.lower())
        if readable is True:
            return mesa_name.split(":", 1)[-1]
        if readable is False:
            return ""
        return None
    if spec.category == "hook":
        if status not in IMPLEMENTED_STATUSES:
            return ""
        hit = HOOK_REGISTRY.get(mesa_name)
        if hit is None:
            return None
        return hit[1]
    return None


def _derive_evidence(
    spec: FragmentSpec,
    entry: Mapping[str, Any],
    ev_ctx: EvidenceContext,
    *,
    has_mesa_dir: bool,
) -> str | None:
    status = str(entry.get("status", ""))
    raw_ev = str(entry.get("evidence", ""))
    mesa_name = str(entry.get("mesa_name", ""))
    if status in NONRUNTIME_EVIDENCE:
        if status == "headless_plotting" and str(
            entry.get("plot_support", "")
        ) in {"honoured", "approximated"}:
            return None
        if ev_ctx.has_nonruntime_test:
            return NONRUNTIME_EVIDENCE[status]
        return None
    existing_cases, existing_other = _conforming_tokens(
        raw_ev, ev_ctx.valid_cases
    )
    if status in OPTIONAL_EVIDENCE_STATUSES:
        merged = (
            sorted(set(existing_other))
            + sorted(set(existing_cases))[:MAX_CASE_EVIDENCE_TOKENS]
        )
        return " ".join(merged)
    if status not in IMPLEMENTED_STATUSES:
        return None

    derived_other: list[str] = []
    derived_cases: list[str] = []
    if spec.category == "internal_write":
        raw_ms = str(entry.get("mesa_source", ""))
        if ev_ctx.case_reached is not None and raw_ms:
            try:
                parsed_ms = schema.parse_mesa_source(raw_ms)
                mask = ev_ctx.case_reached.mask_for_line(
                    parsed_ms.path, parsed_ms.line_start
                )
                derived_cases = list(ev_ctx.case_reached.cases_for_mask(mask))
            except ValueError:
                pass
    elif spec.category == "column":
        if mesa_name in ev_ctx.all_columns_matches:
            derived_other.append("oracle:all_columns_oracle")
        if has_mesa_dir:
            col_key = mesa_name.lower()
            derived_cases = list(ev_ctx.column_list_cases.get(col_key, ()))
    elif spec.category == "control" and has_mesa_dir:
        nl = str(entry.get("namelist", "")).strip().lower()
        key = (nl, mesa_name.lower())
        if key in ev_ctx.k2_control_cases:
            derived_cases = list(ev_ctx.k2_control_cases[key])
        elif existing_cases:
            derived_cases = existing_cases
        elif key in ev_ctx.gcov_control_cases:
            derived_cases = list(ev_ctx.gcov_control_cases[key])
    elif spec.category == "field" and has_mesa_dir:
        bare = mesa_name.split(":", 1)[-1].lower()
        if spec.filename == "fields_star.toml" or mesa_name.startswith("star:"):
            derived_cases = list(ev_ctx.gcov_star_field_cases.get(bare, ()))
        else:
            derived_cases = list(ev_ctx.gcov_binary_field_cases.get(bare, ()))
    elif spec.category == "hook" and has_mesa_dir:
        bare = mesa_name.split(":", 1)[-1].lower()
        derived_cases = list(ev_ctx.gcov_hook_cases.get(bare, ()))

    other_final = sorted(set(existing_other) | set(derived_other))
    if spec.category == "control" and has_mesa_dir:
        nl = str(entry.get("namelist", "")).strip().lower()
        key = (nl, mesa_name.lower())
        if key in ev_ctx.k2_control_cases:
            case_final = list(ev_ctx.k2_control_cases[key])[
                :MAX_CASE_EVIDENCE_TOKENS
            ]
        else:
            case_final = sorted(set(existing_cases) | set(derived_cases))[
                :MAX_CASE_EVIDENCE_TOKENS
            ]
    else:
        case_final = sorted(set(existing_cases) | set(derived_cases))[
            :MAX_CASE_EVIDENCE_TOKENS
        ]
    combined = [*other_final, *case_final]
    if not combined:
        if ev_ctx.has_unevidenced_ratchet:
            return ""
        return None
    return " ".join(combined)


def _entry_identity_key(
    spec: FragmentSpec, entry: Mapping[str, Any]
) -> tuple[str, ...] | str:
    if spec.category == "internal_write":
        return str(entry.get("site_id", "")).lower()
    name = str(entry.get("mesa_name", "")).lower()
    if spec.category == "control":
        nl = str(entry.get("namelist", "")).lower()
        return (spec.category, nl, name)
    return (spec.category, name)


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
    chem_categories: frozenset[str] = frozenset(),
    namelist_types_cache: (
        dict[str, dict[str, tuple[str, ...]] | None] | None
    ) = None,
    evidence_context: EvidenceContext | None = None,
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
    updates_by_index: dict[int, dict[str, str | list[str]]] = {}
    inserts_by_index: dict[int, dict[str, str]] = {}
    types_cache = (
        namelist_types_cache if namelist_types_cache is not None else {}
    )

    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            errors.append(
                f"{spec.filename}#{spec.table_name}[{idx}]: must be a table"
            )
            continue
        entry_id = _entry_display_id(spec, entry)
        origin = f"{spec.filename}#{spec.table_name}[{idx}] ({entry_id})"
        row_updates: dict[str, str | list[str]] = {}

        mesa_name = str(entry.get("mesa_name", ""))
        transform = str(entry.get("transform", ""))
        raw_rt = entry.get("rust_target")
        if isinstance(raw_rt, str) and raw_rt:
            new_rt, rt_err = resolve_rust_target(
                raw_rt,
                index=rust_index,
                mesa_name=mesa_name,
                category=spec.category,
                transform=transform,
                chem_categories=chem_categories,
                repo_root=repo_root,
            )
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
                new_ms, ms_err = refresh_mesa_source(
                    raw_ms,
                    mesa_name=mesa_name,
                    category=spec.category,
                    repo_root=repo_root,
                    mesa_dir=mesa_dir,
                    resolved_mesa=resolved_mesa,
                    lines_cache=mesa_lines_cache,
                    bundled_counts_cache=bundled_counts_cache,
                    transform=transform,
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

            if spec.category == "control":
                nl = str(entry.get("namelist", "")).strip().lower()
                nl_types = _load_namelist_fortran_types(
                    resolved_mesa, nl, types_cache, errors
                )
                if nl_types is not None:
                    candidates = nl_types.get(mesa_name.lower(), ())
                    if len(candidates) != 1:
                        reason = (
                            "missing Fortran declaration"
                            if not candidates
                            else f"ambiguous Fortran types {list(candidates)}"
                        )
                        errors.append(
                            f"{origin}: {reason} for control {nl}::{mesa_name}"
                        )
                    else:
                        derived_ft = candidates[0]
                        raw_ft = (
                            str(entry.get("fortran_type", ""))
                            if "fortran_type" in entry
                            else ""
                        )
                        if raw_ft != derived_ft:
                            if "fortran_type" in entry:
                                row_updates["fortran_type"] = derived_ft
                            else:
                                inserts_by_index[idx] = {
                                    "fortran_type": derived_ft
                                }
                            changes.append(
                                FieldChange(
                                    fragment=spec.filename,
                                    entry_id=entry_id,
                                    field="fortran_type",
                                    old_value=raw_ft,
                                    new_value=derived_ft,
                                )
                            )

        if evidence_context is not None:
            ident_key = _entry_identity_key(spec, entry)
            if ident_key not in check.M0_SEED_IDENTITY_KEYS:
                if "python_name" in entry:
                    new_py = _derive_python_name(spec, entry, evidence_context)
                    raw_py = str(entry.get("python_name", ""))
                    if new_py is not None and new_py != raw_py:
                        row_updates["python_name"] = new_py
                        changes.append(
                            FieldChange(
                                fragment=spec.filename,
                                entry_id=entry_id,
                                field="python_name",
                                old_value=raw_py,
                                new_value=new_py,
                            )
                        )
                if "evidence" in entry:
                    new_ev = _derive_evidence(
                        spec,
                        entry,
                        evidence_context,
                        has_mesa_dir=(resolved_mesa is not None),
                    )
                    raw_ev = str(entry.get("evidence", ""))
                    final_ev = new_ev if new_ev is not None else raw_ev
                    if new_ev is not None and new_ev != raw_ev:
                        row_updates["evidence"] = new_ev
                        changes.append(
                            FieldChange(
                                fragment=spec.filename,
                                entry_id=entry_id,
                                field="evidence",
                                old_value=raw_ev,
                                new_value=new_ev,
                            )
                        )
                    if (
                        evidence_context.has_unevidenced_ratchet
                        and "issues" in entry
                        and isinstance(entry["issues"], list)
                    ):
                        raw_issues = [str(x) for x in entry["issues"]]
                        track = evidence_context.unevidenced_issue
                        status_val = str(entry.get("status", ""))
                        need_track = not final_ev.strip() and status_val in {
                            s.value for s in schema.EVIDENCE_REQUIRED_STATUSES
                        }
                        if need_track:
                            new_issues = (
                                raw_issues
                                if track in raw_issues
                                else [*raw_issues, track]
                            )
                        else:
                            new_issues = [x for x in raw_issues if x != track]
                        if new_issues != raw_issues:
                            row_updates["issues"] = new_issues
                            changes.append(
                                FieldChange(
                                    fragment=spec.filename,
                                    entry_id=entry_id,
                                    field="issues",
                                    old_value=json.dumps(
                                        raw_issues, ensure_ascii=False
                                    ),
                                    new_value=json.dumps(
                                        new_issues, ensure_ascii=False
                                    ),
                                )
                            )

        if row_updates:
            updates_by_index[idx] = row_updates

    updated_text = _patch_fragment_lines(
        original_text,
        spec.table_name,
        updates_by_index,
        inserts_by_index,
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
    missing_prereq = False
    if not catalogue.is_file():
        errors.append(
            f"internal_writes.toml: missing catalogue file {catalogue}"
        )
        missing_prereq = True
    if not keys_file.is_file():
        errors.append(
            f"internal_writes.toml: missing namelist keys file {keys_file}"
        )
        missing_prereq = True
    for sub in ("star", "binary", "astero"):
        sub_dir = mesa_dir / sub / "private"
        if not sub_dir.is_dir():
            errors.append(
                f"internal_writes.toml: missing MESA directory {sub_dir}"
            )
            missing_prereq = True
    extractor = _load_internal_writes_extractor(repo_root)
    if extractor is None:
        script_path = repo_root / DEFAULT_INTERNAL_WRITES_SCRIPT_REL
        errors.append(
            f"internal_writes.toml: missing or unloadable extractor "
            f"{script_path}"
        )
        missing_prereq = True
    if missing_prereq or extractor is None:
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


def _parse_columns_list_entries(path: pathlib.Path) -> set[str]:
    names: set[str] = set()
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = (
            _ACTIVE_COLUMN_LIST_RE.match(raw)
            or _COMMENTED_COLUMN_LIST_RE.match(raw)
            or _INDENTED_SINGLE_COLUMN_LIST_RE.match(raw)
        )
        if match is not None:
            names.add(match.group(1).lower())
    return names


def _check_columns_row_set(
    map_dir: pathlib.Path,
    mesa_dir: pathlib.Path,
    errors: list[str],
) -> None:
    col_path = map_dir / "columns.toml"
    if not col_path.is_file():
        return
    try:
        parsed = tomllib.loads(col_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        errors.append(f"columns.toml: failed to parse for row-set check: {exc}")
        return
    actual_by_ns: dict[str, set[str]] = {
        ns: set() for ns, _rel in _COLUMN_LIST_FILES
    }
    for entry in parsed.get("rows", []):
        if not isinstance(entry, dict):
            continue
        name = entry.get("mesa_name", "")
        if isinstance(name, str) and ":" in name:
            ns, bare = name.split(":", 1)
            if ns in actual_by_ns:
                actual_by_ns[ns].add(bare.lower())
    for ns, rel in _COLUMN_LIST_FILES:
        list_path = mesa_dir / rel
        if not list_path.is_file():
            errors.append(f"columns.toml: missing MESA column list {list_path}")
            continue
        expected = _parse_columns_list_entries(list_path)
        missing = sorted(expected - actual_by_ns[ns])
        for col in missing:
            errors.append(
                f"columns.toml: missing MESA column {ns}:{col} from {rel}"
            )


def _split_top_level_commas(text: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    in_sq = False
    in_dq = False
    for ch in text:
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch in "([":
                depth += 1
            elif ch in ")]" and depth > 0:
                depth -= 1
            elif ch == "," and depth == 0:
                out.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def _extract_fortran_type_block(
    path: pathlib.Path,
    type_name: str,
) -> list[str]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start_pat = re.compile(rf"^\s*type\s+{re.escape(type_name)}\b", re.I)
    end_pat = re.compile(
        rf"^\s*end\s+type(?:\s+{re.escape(type_name)})?\b", re.I
    )
    inside = False
    block: list[str] = []
    for line in lines:
        if not inside and start_pat.match(line):
            inside = True
            continue
        if inside:
            if end_pat.match(line):
                break
            block.append(line)
    return block


def _parse_fortran_data_fields(lines: Sequence[str]) -> set[str]:
    statements: list[str] = []
    buf: list[str] = []
    for raw in lines:
        code = _strip_fortran_comment(raw).strip()
        if not code:
            continue
        if buf and code.startswith("&"):
            code = code[1:].lstrip()
        has_cont = code.endswith("&")
        if has_cont:
            code = code[:-1].rstrip()
        buf.append(code)
        if not has_cont:
            joined = " ".join(part for part in buf if part).strip()
            for sub in joined.split(";"):
                sub_s = sub.strip()
                if sub_s:
                    statements.append(sub_s)
            buf = []
    if buf:
        joined = " ".join(part for part in buf if part).strip()
        if joined:
            statements.append(joined)
    names: set[str] = set()
    for stmt in statements:
        if "::" not in stmt:
            continue
        lhs, rhs = stmt.split("::", 1)
        if lhs.strip().lower().startswith("procedure"):
            continue
        for decl in _split_top_level_commas(rhs):
            match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", decl)
            if match is not None:
                names.add(match.group(1).lower())
    return names


def _check_fields_row_set(
    map_dir: pathlib.Path,
    mesa_dir: pathlib.Path,
    errors: list[str],
) -> None:
    field_files = sorted(map_dir.glob("fields*.toml"))
    if not field_files:
        return
    required = (
        *_STAR_FIELD_INC_FILES,
        _STAR_FIELD_DEF_FILE,
        _BINARY_FIELD_INC_FILE,
        _BINARY_FIELD_DEF_FILE,
    )
    missing_files = [
        mesa_dir / rel for rel in required if not (mesa_dir / rel).is_file()
    ]
    if missing_files:
        for mf in missing_files:
            errors.append(f"fields: missing MESA header file {mf}")
        return
    expected_star: set[str] = set()
    for rel in _STAR_FIELD_INC_FILES:
        expected_star |= _parse_fortran_data_fields(
            (mesa_dir / rel)
            .read_text(encoding="utf-8", errors="replace")
            .splitlines()
        )
    expected_star |= _parse_fortran_data_fields(
        _extract_fortran_type_block(
            mesa_dir / _STAR_FIELD_DEF_FILE, "star_info"
        )
    )
    expected_bin = _parse_fortran_data_fields(
        (mesa_dir / _BINARY_FIELD_INC_FILE)
        .read_text(encoding="utf-8", errors="replace")
        .splitlines()
    ) | _parse_fortran_data_fields(
        _extract_fortran_type_block(
            mesa_dir / _BINARY_FIELD_DEF_FILE, "binary_info"
        )
    )
    actual_star: set[str] = set()
    actual_bin: set[str] = set()
    for fpath in field_files:
        try:
            parsed = tomllib.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            errors.append(
                f"{fpath.name}: failed to parse for row-set check: {exc}"
            )
            continue
        for entry in parsed.get("rows", []):
            if not isinstance(entry, dict):
                continue
            name = entry.get("mesa_name", "")
            if not isinstance(name, str) or ":" not in name:
                continue
            scope, bare = name.split(":", 1)
            if scope == "star":
                actual_star.add(bare.lower())
            elif scope == "binary":
                actual_bin.add(bare.lower())
    for item in sorted(expected_star - actual_star):
        errors.append(f"fields: missing upstream star field star:{item}")
    for item in sorted(actual_star - expected_star):
        errors.append(f"fields: spurious star field star:{item}")
    for item in sorted(expected_bin - actual_bin):
        errors.append(f"fields: missing upstream binary field binary:{item}")
    for item in sorted(actual_bin - expected_bin):
        errors.append(f"fields: spurious binary field binary:{item}")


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
    chem_categories = _load_chem_category_names(resolved_root)
    evidence_context = _build_evidence_context(
        resolved_map, resolved_root, resolved_mesa
    )
    mesa_lines_cache: dict[str, list[str] | None] = {}
    bundled_counts_cache: list[dict[str, int] | None] = [None]
    namelist_types_cache: dict[str, dict[str, tuple[str, ...]] | None] = {}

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
            elif stem_kind == "departures":
                continue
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
            chem_categories=chem_categories,
            namelist_types_cache=namelist_types_cache,
            evidence_context=evidence_context,
        )
        fragments_checked.append(diff.filename)
        if not diff.unchanged:
            fragments_changed.append(diff.filename)
            all_changes.extend(diff.changes)

    routine_checked = 0
    if include_routines:
        loaded_overrides, _ = store.load_migration_map_with_errors(
            resolved_map,
            repo_root=resolved_root,
            include_routines=False,
        )
        override_keys = (
            frozenset(loaded_overrides.entry_origins)
            if loaded_overrides is not None
            else frozenset()
        )
        routine_res = routines.load_routine_entries(
            resolved_root,
            github_snapshot=github_snapshot,
            override_keys=override_keys,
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
        _check_columns_row_set(resolved_map, resolved_mesa, errors)
        _check_fields_row_set(resolved_map, resolved_mesa, errors)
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
