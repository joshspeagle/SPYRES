# SPDX-License-Identifier: GPL-3.0-or-later
"""Analyzer for upstream MESA ``run_star_extras`` and ``run_binary_extras``.

Extracts custom routines differing from MESA's template and testhub skeleton,
assigned ``other_*`` hook pointers and lifecycle overrides cross-referenced
against ``benchmarks/migration_map/hooks.toml``, and ``s%``/``b%`` fields read
versus written cross-referenced against ``benchmarks/migration_map/fields.toml``
and ``fields_star.toml``.
"""

from __future__ import annotations

import collections
import dataclasses
import enum
import functools
import pathlib
import re
from collections.abc import Sequence

from spyres.data import fetch
from spyres.migrate import _fortran_scan as scan
from spyres.migrate import schema, store

SKELETON_FRACTION: float = 0.6

EXTRAS_FILES: dict[str, tuple[str, ...]] = {
    "star": ("run_star_extras.f90",),
    "astero": ("run_star_extras.f90",),
    "binary": ("run_binary_extras.f90", "run_star_extras.f90"),
}

BINARY_STAR_ALIAS_FIELDS: frozenset[str] = frozenset(
    {"s1", "s2", "s_donor", "s_accretor"}
)

SUBSTRUCT_NAMELISTS: dict[tuple[str, str], str] = {
    ("star", "job"): "star_job",
    ("star", "eos_rq"): "eos",
    ("star", "kap_rq"): "kap",
    ("star", "pg"): "pgstar",
    ("binary", "job"): "binary_job",
    ("binary", "pg"): "pgbinary",
}

_AUTO_DIFF_PART = r"(?:d[1-9]val[1-9][0-9]*|d[1-9]array)"
_AUTO_DIFF_COMPONENT_RE = re.compile(
    rf"^(?:val|{_AUTO_DIFF_PART}(?:_{_AUTO_DIFF_PART})*)$"
)


class FieldAccessKind(enum.StrEnum):
    """Access direction of a MESA ``s%`` or ``b%`` member in extras source."""

    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"


@dataclasses.dataclass(frozen=True, slots=True)
class HookAssignment:
    """Extracted ``ptr => target`` hook binding cross-referenced to hooks map.

    Attributes:
        scope: MESA hook namespace (``"star"``, ``"binary"``, or ``"astero"``).
        hook_name: Canonical MESA hook name (or lowercase name if unmapped).
        mesa_key: Namespaced key ``"<scope>:<hook_name>"``.
        target_routine: Lowercased target procedure name, or ``"null()"``.
        lhs_expression: Normalized LHS pointer expression.
        routine_context: Enclosing routine containing the pointer assignment.
        source_file: Originating Fortran source or ``.inc`` filename.
        line: 1-based line number in ``source_file``.
        is_other_hook: ``True`` when ``hook_name`` begins with ``other_``.
        is_null_target: ``True`` when bound to ``null()``.
        is_custom_target: ``True`` when ``target_routine`` is a custom routine.
        mapped: ``True`` when present in ``hooks.toml``.
        status: Migration status value or ``"unmapped"``.
        rust_target: SPYRES ``rust_target`` string from ``hooks.toml``.
        python_name: SPYRES ``python_name`` string from ``hooks.toml``.
        issues: Linked GitHub issue tags from ``hooks.toml``.
    """

    scope: str
    hook_name: str
    mesa_key: str
    target_routine: str
    lhs_expression: str
    routine_context: str
    source_file: str
    line: int
    is_other_hook: bool
    is_null_target: bool
    is_custom_target: bool
    mapped: bool
    status: str
    rust_target: str
    python_name: str
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize this hook assignment into a JSON-compatible dictionary."""
        return {
            "scope": self.scope,
            "hook_name": self.hook_name,
            "mesa_key": self.mesa_key,
            "target_routine": self.target_routine,
            "lhs_expression": self.lhs_expression,
            "routine_context": self.routine_context,
            "source_file": self.source_file,
            "line": self.line,
            "is_other_hook": self.is_other_hook,
            "is_null_target": self.is_null_target,
            "is_custom_target": self.is_custom_target,
            "mapped": self.mapped,
            "status": self.status,
            "rust_target": self.rust_target,
            "python_name": self.python_name,
            "issues": list(self.issues),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class LifecycleOverride:
    """Non-``other_*`` lifecycle or callback hook customized in extras source.

    Attributes:
        scope: MESA hook namespace (``"star"``, ``"binary"``, or ``"astero"``).
        hook_name: Canonical MESA hook name.
        mesa_key: Namespaced key ``"<scope>:<hook_name>"``.
        target_routine: Implementing routine name in the extras file.
        source_file: Extras filename where the override is defined or wired.
        via_pointer_assignment: ``True`` if bound explicitly with ``=>``.
        via_custom_routine: ``True`` if implementing routine is custom.
        mapped: ``True`` when present in ``hooks.toml``.
        status: Migration status value or ``"unmapped"``.
        rust_target: SPYRES ``rust_target`` string from ``hooks.toml``.
        python_name: SPYRES ``python_name`` string from ``hooks.toml``.
        issues: Linked GitHub issue tags from ``hooks.toml``.
    """

    scope: str
    hook_name: str
    mesa_key: str
    target_routine: str
    source_file: str
    via_pointer_assignment: bool
    via_custom_routine: bool
    mapped: bool
    status: str
    rust_target: str
    python_name: str
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize this lifecycle override into a JSON-compatible dict."""
        return {
            "scope": self.scope,
            "hook_name": self.hook_name,
            "mesa_key": self.mesa_key,
            "target_routine": self.target_routine,
            "source_file": self.source_file,
            "via_pointer_assignment": self.via_pointer_assignment,
            "via_custom_routine": self.via_custom_routine,
            "mapped": self.mapped,
            "status": self.status,
            "rust_target": self.rust_target,
            "python_name": self.python_name,
            "issues": list(self.issues),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class FieldAccess:
    """Aggregated read/write usage of one ``s%`` or ``b%`` member path.

    Attributes:
        scope: Owning MESA struct namespace (``"star"`` or ``"binary"``).
        field_name: Member path relative to ``s%`` or ``b%`` (for example
            ``"star_age"``, ``"job%new_mass"``, or ``"separation"``).
        mesa_key: Resolved migration-map key when mapped, else
            ``"<scope>:<field_name>"``.
        access: Read/write classification (:class:`FieldAccessKind`).
        read_count: Number of read sites observed.
        write_count: Number of write sites observed.
        routines: Sorted routine names referencing this member.
        custom_routines: Sorted custom routine names referencing this member.
        map_kind: Matched migration entry kind (``"field"``, ``"control"``,
            ``"hook"``, or ``"unmapped"``).
        mapped: ``True`` when directly resolved in the migration map.
        status: Migration status value or ``"unmapped"``.
        rust_target: SPYRES ``rust_target`` string when mapped.
        python_name: SPYRES ``python_name`` string when mapped.
        issues: Linked GitHub issue tags when mapped.
        parent_field_key: For nested paths (e.g. ``s% job% ...``), the parent
            struct key (such as ``"star:job"``), if present in the map.
        parent_status: Migration status of ``parent_field_key``, if present.
    """

    scope: str
    field_name: str
    mesa_key: str
    access: FieldAccessKind
    read_count: int
    write_count: int
    routines: tuple[str, ...]
    custom_routines: tuple[str, ...]
    map_kind: str
    mapped: bool
    status: str
    rust_target: str
    python_name: str
    issues: tuple[str, ...]
    parent_field_key: str = ""
    parent_status: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialize this field access summary into a JSON-compatible dict."""
        return {
            "scope": self.scope,
            "field_name": self.field_name,
            "mesa_key": self.mesa_key,
            "access": self.access.value,
            "read_count": self.read_count,
            "write_count": self.write_count,
            "routines": list(self.routines),
            "custom_routines": list(self.custom_routines),
            "map_kind": self.map_kind,
            "mapped": self.mapped,
            "status": self.status,
            "rust_target": self.rust_target,
            "python_name": self.python_name,
            "issues": list(self.issues),
            "parent_field_key": self.parent_field_key,
            "parent_status": self.parent_status,
        }


@dataclasses.dataclass(frozen=True, slots=True)
class ExtrasFileReport:
    """Analysis report for a single ``run_star_extras.f90`` or binary file."""

    file_name: str
    suite: str
    template_checked: bool
    defined_routines: tuple[str, ...]
    custom_routines: tuple[str, ...]
    hook_assignments: tuple[HookAssignment, ...]
    other_hooks: tuple[HookAssignment, ...]
    lifecycle_overrides: tuple[LifecycleOverride, ...]
    field_accesses: tuple[FieldAccess, ...]

    @property
    def read_fields(self) -> tuple[FieldAccess, ...]:
        """Return all fields that have at least one read access."""
        return tuple(f for f in self.field_accesses if f.read_count > 0)

    @property
    def written_fields(self) -> tuple[FieldAccess, ...]:
        """Return all fields that have at least one write access."""
        return tuple(f for f in self.field_accesses if f.write_count > 0)

    @property
    def read_only_fields(self) -> tuple[FieldAccess, ...]:
        """Return fields that are read without any writes."""
        return tuple(
            f for f in self.field_accesses if f.access == FieldAccessKind.READ
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize this file report into a JSON-compatible dictionary."""
        return {
            "file_name": self.file_name,
            "suite": self.suite,
            "template_checked": self.template_checked,
            "defined_routines": list(self.defined_routines),
            "custom_routines": list(self.custom_routines),
            "hook_assignments": [h.to_dict() for h in self.hook_assignments],
            "other_hooks": [h.to_dict() for h in self.other_hooks],
            "lifecycle_overrides": [
                o.to_dict() for o in self.lifecycle_overrides
            ],
            "field_accesses": [f.to_dict() for f in self.field_accesses],
        }


@dataclasses.dataclass(frozen=True, slots=True)
class ExtrasCaseReport:
    """Aggregated extras analysis report across a MESA case or work dir."""

    suite: str
    case_dir: str
    mesa_root: str
    template_checked: bool
    files: tuple[ExtrasFileReport, ...]
    custom_routines_by_file: dict[str, tuple[str, ...]]
    other_hooks: tuple[HookAssignment, ...]
    lifecycle_overrides: tuple[LifecycleOverride, ...]
    field_accesses: tuple[FieldAccess, ...]

    @property
    def read_fields(self) -> tuple[FieldAccess, ...]:
        """Return all aggregated fields with at least one read."""
        return tuple(f for f in self.field_accesses if f.read_count > 0)

    @property
    def written_fields(self) -> tuple[FieldAccess, ...]:
        """Return all aggregated fields with at least one write."""
        return tuple(f for f in self.field_accesses if f.write_count > 0)

    @property
    def read_only_fields(self) -> tuple[FieldAccess, ...]:
        """Return aggregated fields that are read without any writes."""
        return tuple(
            f for f in self.field_accesses if f.access == FieldAccessKind.READ
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize this case report into a JSON-compatible dictionary."""
        return {
            "suite": self.suite,
            "case_dir": self.case_dir,
            "mesa_root": self.mesa_root,
            "template_checked": self.template_checked,
            "files": [f.to_dict() for f in self.files],
            "custom_routines_by_file": {
                k: list(v) for k, v in self.custom_routines_by_file.items()
            },
            "other_hooks": [h.to_dict() for h in self.other_hooks],
            "lifecycle_overrides": [
                o.to_dict() for o in self.lifecycle_overrides
            ],
            "field_accesses": [f.to_dict() for f in self.field_accesses],
        }


def inline_fortran_includes(
    path: pathlib.Path,
    include_dirs: Sequence[pathlib.Path],
    *,
    max_depth: int = 4,
) -> list[scan.LocatedLine]:
    """Read ``path`` and inline ``include`` files found in ``include_dirs``.

    Args:
        path: Root Fortran file path.
        include_dirs: Ordered directories searched for included files.
        max_depth: Maximum recursive include expansion depth.

    Returns:
        Flattened list of ``(file, 1-based line_no, raw_line)`` tuples.
    """
    return scan.inline_includes(path, include_dirs, max_depth=max_depth)


def split_routines(
    text: str | Sequence[scan.LocatedLine],
    source: str = "<source>",
) -> dict[str, tuple[str, ...]]:
    """Split Fortran source into normalized top-level routine bodies.

    Args:
        text: Raw Fortran source text or pre-located source lines.
        source: Filename reported in error diagnostics when ``text`` is text.

    Returns:
        Mapping from lowercased routine name to normalized body line tuples.

    Raises:
        ValueError: If an ``end subroutine``/``end function`` closes no open
            routine or a routine is left unclosed at EOF.
    """
    return scan.split_routines(text, source)


@functools.cache
def _load_cached_migration_map(
    map_dir_str: str,
    mtime_sig: tuple[tuple[str, int], ...],
) -> store.MigrationMap:
    del mtime_sig
    return store.load_migration_map(pathlib.Path(map_dir_str))


def _resolve_migration_map(
    *,
    migration_map: store.MigrationMap | None = None,
    map_dir: pathlib.Path | str | None = None,
    repo_root: pathlib.Path | str | None = None,
) -> store.MigrationMap | None:
    if migration_map is not None:
        return migration_map
    root = (
        pathlib.Path(repo_root).resolve()
        if repo_root is not None
        else store.default_repo_root()
    )
    target = (
        pathlib.Path(map_dir).resolve()
        if map_dir is not None
        else store.default_map_dir(root)
    )
    if map_dir is None and not target.is_dir():
        return None
    if not target.is_dir():
        raise store.MigrationLoadError(
            f"migration map directory does not exist: {target}"
        )
    sig = tuple(
        (p.name, p.stat().st_mtime_ns)
        for p in sorted(target.iterdir())
        if p.suffix == ".toml" and p.is_file()
    )
    return _load_cached_migration_map(str(target), sig)


def _has_suite_template_and_cases(root: pathlib.Path, suite: str) -> bool:
    return (root / suite / "work" / "src").is_dir() and (
        root / suite / "test_suite"
    ).is_dir()


def _resolve_mesa_root(
    case_path: pathlib.Path | None,
    suite: str,
    mesa_dir: pathlib.Path | str | None,
) -> pathlib.Path | None:
    if mesa_dir is not None:
        cand = pathlib.Path(mesa_dir).expanduser().resolve()
        if not _has_suite_template_and_cases(cand, suite):
            raise FileNotFoundError(
                f"MESA directory {cand} lacks {suite}/work/src or "
                f"{suite}/test_suite"
            )
        return cand
    if case_path is not None and len(case_path.parents) > 2:
        parent_root = case_path.parents[2]
        if (
            (parent_root / suite / "work" / "src").is_dir()
            and case_path.parent == (parent_root / suite / "test_suite")
            and (parent_root / suite / "test_suite").is_dir()
        ):
            return parent_root.resolve()
    cand = fetch.resolve_mesa_test_inputs_dir()
    if _has_suite_template_and_cases(cand, suite):
        return cand.resolve()
    return None


@functools.cache
def _template_routines(
    root: str, suite: str, fname: str
) -> dict[str, tuple[str, ...]]:
    base = pathlib.Path(root)
    path = base / suite / "work" / "src" / fname
    dirs = (path.parent, base / suite / "job", base / "star" / "job")
    return scan.split_routines(scan.inline_includes(path, dirs))


@functools.cache
def _suite_skeleton(
    root: str, suite: str, fname: str
) -> tuple[dict[str, frozenset[str]], dict[str, frozenset[str]]]:
    """Compute canonical boilerplate and required line keys per suite."""
    template = _template_routines(root, suite, fname)
    suite_dir = pathlib.Path(root) / suite / "test_suite"
    n_files = 0
    defined: collections.Counter[str] = collections.Counter()
    line_counts: dict[str, collections.Counter[str]] = {}
    for case_dir in sorted(p for p in suite_dir.iterdir() if p.is_dir()):
        path = case_dir / "src" / fname
        if not path.is_file():
            continue
        routines = scan.split_routines(
            scan.inline_includes(path, (case_dir / "src",))
        )
        if not routines:
            continue
        n_files += 1
        for rname, body in routines.items():
            defined[rname] += 1
            line_counts.setdefault(rname, collections.Counter()).update(
                {scan.line_key(ln) for ln in body}
            )
    skeleton = set(template) | {
        r for r, k in defined.items() if k >= SKELETON_FRACTION * n_files
    }
    boiler: dict[str, frozenset[str]] = {}
    required: dict[str, frozenset[str]] = {}
    for rname in skeleton:
        counts = line_counts.get(rname, collections.Counter())
        need = max(3.0, SKELETON_FRACTION * defined[rname])
        common = {ln for ln, k in counts.items() if k >= need}
        lines = {scan.line_key(ln) for ln in template.get(rname, ())}
        boiler[rname] = frozenset(lines | common)
        if rname in template:
            required[rname] = frozenset(
                scan.line_key(ln)
                for ln in template[rname]
                if not scan.DECL_RE.match(ln) and scan.line_key(ln) in common
            )
    return boiler, required


def _is_custom_routine(
    rname: str,
    body: tuple[str, ...],
    boiler: dict[str, frozenset[str]],
    required: dict[str, frozenset[str]],
) -> bool:
    keys = {scan.line_key(ln) for ln in body}
    allowed = boiler.get(rname, frozenset())
    added = any(
        scan.line_key(ln) not in allowed and not scan.DECL_RE.match(ln)
        for ln in body
    )
    return added or not required.get(rname, frozenset()) <= keys


def custom_routines(
    suite: str,
    case_dir: pathlib.Path | str,
    *,
    mesa_dir: pathlib.Path | str | None = None,
) -> dict[str, tuple[str, ...]]:
    """Return sorted custom routine names per extras file for a MESA case.

    Args:
        suite: Suite identifier (``"star"``, ``"binary"``, or ``"astero"``).
        case_dir: Case directory containing ``src/run_*_extras.f90``.
        mesa_dir: Optional MESA root providing ``<suite>/work/src`` templates
            and ``<suite>/test_suite`` skeleton statistics.

    Returns:
        Sorted custom routine names keyed by extras filename.

    Raises:
        FileNotFoundError: If no MESA root with ``<suite>/work/src`` and
            ``<suite>/test_suite`` can be located.
    """
    case_path = pathlib.Path(case_dir)
    root = _resolve_mesa_root(case_path, suite, mesa_dir)
    if root is None:
        raise FileNotFoundError(
            f"MESA templates/test_suite not found for suite {suite!r}; "
            "set MESA_DIR, pass mesa_dir=..., or run "
            "'spyres data fetch --include-test-inputs'"
        )
    root_str = str(root)
    out: dict[str, tuple[str, ...]] = {}
    for fname in EXTRAS_FILES.get(suite, ()):
        fpath = case_path / "src" / fname
        if not fpath.is_file():
            continue
        routines = scan.split_routines(
            scan.inline_includes(fpath, (case_path / "src",))
        )
        if not routines:
            continue
        boiler, required = _suite_skeleton(root_str, suite, fname)
        names = sorted(
            rname
            for rname, body in routines.items()
            if _is_custom_routine(rname, body, boiler, required)
        )
        out[fname] = tuple(names)
    return out


def _lookup_hook_entry(
    mmap: store.MigrationMap | None, scope: str, bare_hook: str
) -> schema.MigrationEntry | None:
    if mmap is None:
        return None
    return mmap.get(schema.EntryKind.HOOK, f"{scope}:{bare_hook.lower()}")


def _resolve_hook_scope_for_binding(
    binding: scan.RawPointerBinding,
    *,
    suite: str,
    star_vars: set[str],
    binary_vars: set[str],
    mmap: store.MigrationMap | None,
) -> tuple[str, str]:
    root = binding.root
    segs = binding.segments
    if root in ("star_astero_procs", "astero_other_procs"):
        return ("astero", segs[-1])
    if root in binary_vars:
        if len(segs) >= 2 and segs[0].lower() in BINARY_STAR_ALIAS_FIELDS:
            return ("star", segs[-1])
        return ("binary", segs[-1])
    if root in star_vars:
        hook_bare = segs[-1]
        if (
            suite == "astero"
            and len(segs) == 1
            and _lookup_hook_entry(mmap, "astero", hook_bare) is not None
        ):
            return ("astero", hook_bare)
        return ("star", hook_bare)
    return (suite, segs[-1])


def _resolve_field_map_entry(
    mmap: store.MigrationMap | None,
    scope: str,
    field_path_lower: str,
) -> tuple[str, str, str, str, str, tuple[str, ...], str, str, bool]:
    """Return ``(field_name, mesa_key, map_kind, status, rust_target,
    issues, parent_key, parent_status, mapped)`` for a field path.
    """
    if mmap is None:
        return (
            field_path_lower,
            f"{scope}:{field_path_lower}",
            "unmapped",
            "unmapped",
            "",
            (),
            "",
            "",
            False,
        )

    if "%" not in field_path_lower:
        field_entry = mmap.get(
            schema.EntryKind.FIELD, f"{scope}:{field_path_lower}"
        )
        if field_entry is not None:
            bare = field_entry.mesa_name.split(":", 1)[1]
            return (
                bare,
                field_entry.mesa_name,
                "field",
                field_entry.status.value,
                field_entry.rust_target,
                field_entry.issues,
                "",
                "",
                True,
            )
        namelist = "controls" if scope == "star" else "binary_controls"
        ctrl_entry = mmap.get_control(namelist, field_path_lower)
        if ctrl_entry is not None:
            return (
                ctrl_entry.mesa_name,
                f"{ctrl_entry.namelist}:{ctrl_entry.mesa_name}",
                "control",
                ctrl_entry.status.value,
                ctrl_entry.rust_target,
                ctrl_entry.issues,
                "",
                "",
                True,
            )
        hook_entry = mmap.get(
            schema.EntryKind.HOOK, f"{scope}:{field_path_lower}"
        )
        if hook_entry is not None:
            bare = hook_entry.mesa_name.split(":", 1)[1]
            return (
                bare,
                hook_entry.mesa_name,
                "hook",
                hook_entry.status.value,
                hook_entry.rust_target,
                hook_entry.issues,
                "",
                "",
                True,
            )
        return (
            field_path_lower,
            f"{scope}:{field_path_lower}",
            "unmapped",
            "unmapped",
            "",
            (),
            "",
            "",
            False,
        )

    substruct, leaf = field_path_lower.split("%", 1)
    parent_entry = mmap.get(schema.EntryKind.FIELD, f"{scope}:{substruct}")
    parent_key = parent_entry.mesa_name if parent_entry is not None else ""
    parent_status = (
        parent_entry.status.value if parent_entry is not None else ""
    )
    sub_bare = (
        parent_entry.mesa_name.split(":", 1)[1]
        if parent_entry is not None
        else substruct
    )
    namelist_opt = SUBSTRUCT_NAMELISTS.get((scope, substruct))
    if namelist_opt is not None and "%" not in leaf:
        ctrl_entry = mmap.get_control(namelist_opt, leaf)
        if ctrl_entry is not None:
            return (
                f"{sub_bare}%{ctrl_entry.mesa_name}",
                f"{ctrl_entry.namelist}:{ctrl_entry.mesa_name}",
                "control",
                ctrl_entry.status.value,
                ctrl_entry.rust_target,
                ctrl_entry.issues,
                parent_key,
                parent_status,
                True,
            )
    return (
        f"{sub_bare}%{leaf}",
        f"{scope}:{sub_bare}%{leaf}",
        "unmapped",
        "unmapped",
        "",
        (),
        parent_key,
        parent_status,
        False,
    )


def _lookup_python_name(
    mmap: store.MigrationMap | None,
    map_kind: str,
    mesa_key: str,
) -> str:
    if mmap is None or map_kind == "unmapped":
        return ""
    if map_kind == "control":
        nl, name = mesa_key.split(":", 1)
        entry = mmap.get_control(nl, name)
        return entry.python_name if entry is not None else ""
    entry = mmap.get(map_kind, mesa_key)
    return entry.python_name if entry is not None else ""


@dataclasses.dataclass(slots=True)
class _FieldBucket:
    reads: int = 0
    writes: int = 0
    routines: set[str] = dataclasses.field(default_factory=set)
    custom_routines: set[str] = dataclasses.field(default_factory=set)
    template: FieldAccess | None = None


def _strip_auto_diff_suffix(
    scope: str,
    field_low: str,
    mmap: store.MigrationMap | None,
) -> str:
    """Strip trailing MESA ``auto_diff`` component suffixes to parent field."""
    if "%" not in field_low:
        return field_low
    parent, leaf = field_low.rsplit("%", 1)
    top_segment = parent.split("%", 1)[0]
    if (scope, top_segment) in SUBSTRUCT_NAMELISTS:
        return field_low
    if _AUTO_DIFF_COMPONENT_RE.match(leaf) is None:
        return field_low
    if mmap is None:
        return parent
    if mmap.get(schema.EntryKind.FIELD, f"{scope}:{parent}") is not None:
        return parent
    return field_low


def _build_field_access_rows(
    raw_accesses: Sequence[scan.RawMemberAccess],
    *,
    star_vars_all: set[str],
    binary_vars_all: set[str],
    custom_set: set[str],
    mmap: store.MigrationMap | None,
) -> tuple[FieldAccess, ...]:
    """Aggregate raw member accesses into sorted :class:`FieldAccess` rows."""
    expanded: list[tuple[str, str, bool, str]] = []
    for acc in raw_accesses:
        if (
            acc.root in binary_vars_all
            and len(acc.segments) >= 2
            and acc.segments[0].lower() in BINARY_STAR_ALIAS_FIELDS
        ):
            expanded.append(
                ("binary", acc.segments[0].lower(), False, acc.routine)
            )
            expanded.append(
                (
                    "star",
                    "%".join(seg.lower() for seg in acc.segments[1:]),
                    acc.is_write,
                    acc.routine,
                )
            )
        else:
            scope = "binary" if acc.root in binary_vars_all else "star"
            expanded.append(
                (
                    scope,
                    "%".join(seg.lower() for seg in acc.segments),
                    acc.is_write,
                    acc.routine,
                )
            )

    grouped: dict[tuple[str, str], _FieldBucket] = {}
    for scope, raw_field_low, is_write, routine in expanded:
        field_low = _strip_auto_diff_suffix(scope, raw_field_low, mmap)
        key = (scope, field_low)
        bucket = grouped.get(key)
        if bucket is None:
            bucket = _FieldBucket()
            grouped[key] = bucket
        if is_write:
            bucket.writes += 1
        else:
            bucket.reads += 1
        bucket.routines.add(routine)
        if routine in custom_set:
            bucket.custom_routines.add(routine)

    rows: list[FieldAccess] = []
    for (scope, field_low), bucket in sorted(grouped.items()):
        reads = bucket.reads
        writes = bucket.writes
        if reads > 0 and writes > 0:
            kind = FieldAccessKind.READ_WRITE
        elif writes > 0:
            kind = FieldAccessKind.WRITE
        else:
            kind = FieldAccessKind.READ
        (
            canon_field,
            mesa_key,
            map_kind,
            status,
            rust_target,
            issues,
            parent_key,
            parent_status,
            mapped,
        ) = _resolve_field_map_entry(mmap, scope, field_low)
        py_name = _lookup_python_name(mmap, map_kind, mesa_key)
        rows.append(
            FieldAccess(
                scope=scope,
                field_name=canon_field,
                mesa_key=mesa_key,
                access=kind,
                read_count=reads,
                write_count=writes,
                routines=tuple(sorted(bucket.routines)),
                custom_routines=tuple(sorted(bucket.custom_routines)),
                map_kind=map_kind,
                mapped=mapped,
                status=status,
                rust_target=rust_target,
                python_name=py_name,
                issues=issues,
                parent_field_key=parent_key,
                parent_status=parent_status,
            )
        )
    return tuple(rows)


def _resolve_lifecycle_hook_for_routine(
    rname: str,
    *,
    suite: str,
    file_name: str,
    mmap: store.MigrationMap | None,
) -> tuple[str, schema.MigrationEntry] | None:
    if mmap is None or rname.lower().startswith("other_"):
        return None
    if suite == "astero":
        entry = _lookup_hook_entry(mmap, "astero", rname)
        if entry is not None:
            return ("astero", entry)
    default_scope = "binary" if file_name == "run_binary_extras.f90" else "star"
    entry = _lookup_hook_entry(mmap, default_scope, rname)
    if entry is not None:
        return (default_scope, entry)
    return None


def _analyze_located(
    located: Sequence[scan.LocatedLine],
    *,
    file_name: str,
    suite: str,
    template_checked: bool,
    boiler: dict[str, frozenset[str]],
    required: dict[str, frozenset[str]],
    mmap: store.MigrationMap | None,
) -> ExtrasFileReport:
    routines = scan.split_routines(located, file_name)
    defined_routines = tuple(routines.keys())
    if template_checked:
        custom_list = sorted(
            rname
            for rname, body in routines.items()
            if _is_custom_routine(rname, body, boiler, required)
        )
    else:
        custom_list = []
    custom_set = set(custom_list)

    statements, star_vars_by_rt, binary_vars_by_rt = scan.collect_statements(
        located
    )
    bindings, accesses = scan.extract_accesses_and_bindings(
        statements, star_vars_by_rt, binary_vars_by_rt
    )

    star_vars_all: set[str] = set().union(*star_vars_by_rt.values())
    binary_vars_all: set[str] = set().union(*binary_vars_by_rt.values())

    # Preserve binary sub-star pointer reads on b% s1% <hook> => ...
    extra_alias_reads: list[scan.RawMemberAccess] = []
    hook_assignments: list[HookAssignment] = []
    for binding in bindings:
        if (
            binding.root in binary_vars_all
            and len(binding.segments) >= 2
            and binding.segments[0].lower() in BINARY_STAR_ALIAS_FIELDS
        ):
            extra_alias_reads.append(
                scan.RawMemberAccess(
                    root=binding.root,
                    segments=(binding.segments[0],),
                    is_write=False,
                    routine=binding.routine,
                    file=binding.file,
                    line=binding.line,
                )
            )
        scope, bare_raw = _resolve_hook_scope_for_binding(
            binding,
            suite=suite,
            star_vars=star_vars_all,
            binary_vars=binary_vars_all,
            mmap=mmap,
        )
        entry = _lookup_hook_entry(mmap, scope, bare_raw)
        hook_name = (
            entry.mesa_name.split(":", 1)[1]
            if entry is not None
            else bare_raw.lower()
        )
        mesa_key = (
            entry.mesa_name if entry is not None else f"{scope}:{hook_name}"
        )
        is_null = binding.target == "null()"
        is_other = hook_name.lower().startswith("other_")
        is_custom_target = (not is_null) and (binding.target in custom_set)
        hook_assignments.append(
            HookAssignment(
                scope=scope,
                hook_name=hook_name,
                mesa_key=mesa_key,
                target_routine=binding.target,
                lhs_expression=binding.lhs_expression,
                routine_context=binding.routine,
                source_file=pathlib.Path(binding.file).name,
                line=binding.line,
                is_other_hook=is_other,
                is_null_target=is_null,
                is_custom_target=is_custom_target,
                mapped=entry is not None,
                status=entry.status.value if entry is not None else "unmapped",
                rust_target=entry.rust_target if entry is not None else "",
                python_name=entry.python_name if entry is not None else "",
                issues=entry.issues if entry is not None else (),
            )
        )

    other_hooks = tuple(h for h in hook_assignments if h.is_other_hook)

    lifecycle_by_key: dict[tuple[str, str], dict[str, object]] = {}
    for ha in hook_assignments:
        if ha.is_other_hook or ha.is_null_target:
            continue
        rebound = ha.target_routine != ha.hook_name.lower()
        if not (ha.is_custom_target or rebound):
            continue
        lkey = (ha.scope, ha.hook_name.lower())
        lifecycle_by_key[lkey] = {
            "scope": ha.scope,
            "hook_name": ha.hook_name,
            "mesa_key": ha.mesa_key,
            "target_routine": ha.target_routine,
            "via_pointer_assignment": True,
            "via_custom_routine": ha.is_custom_target,
            "mapped": ha.mapped,
            "status": ha.status,
            "rust_target": ha.rust_target,
            "python_name": ha.python_name,
            "issues": ha.issues,
        }

    for rname in custom_list:
        matched = _resolve_lifecycle_hook_for_routine(
            rname, suite=suite, file_name=file_name, mmap=mmap
        )
        if matched is None:
            continue
        scope, entry = matched
        hook_name = entry.mesa_name.split(":", 1)[1]
        lkey = (scope, hook_name.lower())
        existing = lifecycle_by_key.get(lkey)
        if existing is not None:
            existing["via_custom_routine"] = True
        else:
            lifecycle_by_key[lkey] = {
                "scope": scope,
                "hook_name": hook_name,
                "mesa_key": entry.mesa_name,
                "target_routine": rname,
                "via_pointer_assignment": False,
                "via_custom_routine": True,
                "mapped": True,
                "status": entry.status.value,
                "rust_target": entry.rust_target,
                "python_name": entry.python_name,
                "issues": entry.issues,
            }

    lifecycle_overrides = tuple(
        LifecycleOverride(
            scope=str(item["scope"]),
            hook_name=str(item["hook_name"]),
            mesa_key=str(item["mesa_key"]),
            target_routine=str(item["target_routine"]),
            source_file=file_name,
            via_pointer_assignment=bool(item["via_pointer_assignment"]),
            via_custom_routine=bool(item["via_custom_routine"]),
            mapped=bool(item["mapped"]),
            status=str(item["status"]),
            rust_target=str(item["rust_target"]),
            python_name=str(item["python_name"]),
            issues=item["issues"],  # type: ignore[arg-type]
        )
        for _k, item in sorted(lifecycle_by_key.items())
    )

    field_rows = _build_field_access_rows(
        [*accesses, *extra_alias_reads],
        star_vars_all=star_vars_all,
        binary_vars_all=binary_vars_all,
        custom_set=custom_set,
        mmap=mmap,
    )

    return ExtrasFileReport(
        file_name=file_name,
        suite=suite,
        template_checked=template_checked,
        defined_routines=defined_routines,
        custom_routines=tuple(custom_list),
        hook_assignments=tuple(hook_assignments),
        other_hooks=other_hooks,
        lifecycle_overrides=lifecycle_overrides,
        field_accesses=field_rows,
    )


def analyze_fortran_source(
    text: str,
    *,
    file_name: str = "run_star_extras.f90",
    suite: str = "star",
    template_text: str | None = None,
    boilerplate: dict[str, frozenset[str]] | None = None,
    required: dict[str, frozenset[str]] | None = None,
    migration_map: store.MigrationMap | None = None,
    map_dir: pathlib.Path | str | None = None,
    repo_root: pathlib.Path | str | None = None,
) -> ExtrasFileReport:
    """Analyze inline Fortran extras text without reading disk templates.

    Args:
        text: Fortran source string to analyze.
        file_name: Logical filename reported in diagnostics and output.
        suite: MESA suite context (``"star"``, ``"binary"``, or ``"astero"``).
        template_text: Optional template Fortran source used to compute custom
            routine diffs when ``boilerplate`` and ``required`` are omitted.
        boilerplate: Optional precomputed boilerplate line keys per routine.
        required: Optional precomputed required template line keys per routine.
        migration_map: Optional preloaded :class:`store.MigrationMap`.
        map_dir: Optional directory containing migration-map TOML fragments.
        repo_root: Optional repository root for default ``map_dir`` lookup.

    Returns:
        :class:`ExtrasFileReport` with routines, hooks, and field accesses.
    """
    mmap = _resolve_migration_map(
        migration_map=migration_map, map_dir=map_dir, repo_root=repo_root
    )
    located = scan.locate_lines(text, file_name)

    eff_boiler: dict[str, frozenset[str]] = {}
    eff_required: dict[str, frozenset[str]] = {}
    template_checked = False
    if boilerplate is not None or required is not None:
        eff_boiler = dict(boilerplate or {})
        eff_required = dict(required or {})
        template_checked = True
    elif template_text is not None:
        tmpl = scan.split_routines(template_text, f"template/{file_name}")
        for rname, body in tmpl.items():
            eff_boiler[rname] = frozenset(scan.line_key(ln) for ln in body)
            eff_required[rname] = frozenset(
                scan.line_key(ln) for ln in body if not scan.DECL_RE.match(ln)
            )
        template_checked = True

    return _analyze_located(
        located,
        file_name=file_name,
        suite=suite,
        template_checked=template_checked,
        boiler=eff_boiler,
        required=eff_required,
        mmap=mmap,
    )


def analyze_extras_file(
    path: pathlib.Path | str,
    *,
    suite: str | None = None,
    include_dirs: Sequence[pathlib.Path] | None = None,
    mesa_dir: pathlib.Path | str | None = None,
    template_text: str | None = None,
    migration_map: store.MigrationMap | None = None,
    map_dir: pathlib.Path | str | None = None,
    repo_root: pathlib.Path | str | None = None,
) -> ExtrasFileReport:
    """Analyze a single ``run_star_extras.f90`` or ``run_binary_extras.f90``.

    Args:
        path: Path to the Fortran extras file.
        suite: Suite context (auto-inferred from filename when ``None``).
        include_dirs: Include directories searched for ``include '...'`` files
            (defaults to ``(path.parent,)``).
        mesa_dir: Optional MESA root for template/skeleton custom-routine diff.
        template_text: Optional standalone template text if ``mesa_dir`` is not
            supplied.
        migration_map: Optional preloaded :class:`store.MigrationMap`.
        map_dir: Optional directory containing migration-map TOML fragments.
        repo_root: Optional repository root for default ``map_dir`` lookup.

    Returns:
        :class:`ExtrasFileReport` for ``path``.

    Raises:
        FileNotFoundError: If ``path`` does not exist or explicit ``mesa_dir``
            is invalid.
    """
    fpath = pathlib.Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"Extras file not found: {fpath}")

    eff_suite = suite or (
        "binary" if fpath.name == "run_binary_extras.f90" else "star"
    )
    inc_dirs = (
        tuple(pathlib.Path(d) for d in include_dirs)
        if include_dirs is not None
        else (fpath.parent,)
    )
    located = scan.inline_includes(fpath, inc_dirs)
    mmap = _resolve_migration_map(
        migration_map=migration_map, map_dir=map_dir, repo_root=repo_root
    )

    boiler: dict[str, frozenset[str]] = {}
    required: dict[str, frozenset[str]] = {}
    template_checked = False
    case_guess = fpath.parent.parent if fpath.parent.name == "src" else None
    if mesa_dir is not None or (
        template_text is None and case_guess is not None
    ):
        resolved_mesa = _resolve_mesa_root(case_guess, eff_suite, mesa_dir)
        if resolved_mesa is not None and fpath.name in EXTRAS_FILES.get(
            eff_suite, ()
        ):
            boiler, required = _suite_skeleton(
                str(resolved_mesa), eff_suite, fpath.name
            )
            template_checked = True
    if not template_checked and template_text is not None:
        tmpl = scan.split_routines(template_text, f"template/{fpath.name}")
        for rname, body in tmpl.items():
            boiler[rname] = frozenset(scan.line_key(ln) for ln in body)
            required[rname] = frozenset(
                scan.line_key(ln) for ln in body if not scan.DECL_RE.match(ln)
            )
        template_checked = True

    return _analyze_located(
        located,
        file_name=fpath.name,
        suite=eff_suite,
        template_checked=template_checked,
        boiler=boiler,
        required=required,
        mmap=mmap,
    )


def _merge_case_fields(
    file_reports: Sequence[ExtrasFileReport],
) -> tuple[FieldAccess, ...]:
    merged: dict[tuple[str, str], _FieldBucket] = {}
    for rep in file_reports:
        for fa in rep.field_accesses:
            key = (fa.scope, fa.field_name.lower())
            bucket = merged.get(key)
            if bucket is None:
                merged[key] = _FieldBucket(
                    reads=fa.read_count,
                    writes=fa.write_count,
                    routines=set(fa.routines),
                    custom_routines=set(fa.custom_routines),
                    template=fa,
                )
            else:
                bucket.reads += fa.read_count
                bucket.writes += fa.write_count
                bucket.routines.update(fa.routines)
                bucket.custom_routines.update(fa.custom_routines)

    out: list[FieldAccess] = []
    for _key, bucket in sorted(merged.items()):
        tmpl = bucket.template
        assert tmpl is not None
        reads = bucket.reads
        writes = bucket.writes
        if reads > 0 and writes > 0:
            kind = FieldAccessKind.READ_WRITE
        elif writes > 0:
            kind = FieldAccessKind.WRITE
        else:
            kind = FieldAccessKind.READ
        out.append(
            FieldAccess(
                scope=tmpl.scope,
                field_name=tmpl.field_name,
                mesa_key=tmpl.mesa_key,
                access=kind,
                read_count=reads,
                write_count=writes,
                routines=tuple(sorted(bucket.routines)),
                custom_routines=tuple(sorted(bucket.custom_routines)),
                map_kind=tmpl.map_kind,
                mapped=tmpl.mapped,
                status=tmpl.status,
                rust_target=tmpl.rust_target,
                python_name=tmpl.python_name,
                issues=tmpl.issues,
                parent_field_key=tmpl.parent_field_key,
                parent_status=tmpl.parent_status,
            )
        )
    return tuple(out)


def analyze_case(
    suite: str,
    case_dir: pathlib.Path | str,
    *,
    mesa_dir: pathlib.Path | str | None = None,
    map_dir: pathlib.Path | str | None = None,
    repo_root: pathlib.Path | str | None = None,
    migration_map: store.MigrationMap | None = None,
    require_template: bool = True,
) -> ExtrasCaseReport:
    """Analyze all upstream extras files of a MESA case or work directory.

    Args:
        suite: Suite identifier (``"star"``, ``"binary"``, or ``"astero"``).
        case_dir: Case or work directory containing ``src/``.
        mesa_dir: Optional MESA root providing ``<suite>/work/src`` templates
            and ``<suite>/test_suite`` skeleton statistics.
        map_dir: Optional directory containing migration-map TOML fragments.
        repo_root: Optional repository root for default ``map_dir`` lookup.
        migration_map: Optional preloaded :class:`store.MigrationMap`.
        require_template: When ``True`` (default), fail with
            ``FileNotFoundError`` if no MESA template/skeleton root can be
            located on disk. When ``False``, still extract hooks and fields
            without template routine diffing.

    Returns:
        :class:`ExtrasCaseReport` aggregating per-file analyses.

    Raises:
        ValueError: If ``suite`` is unknown or Fortran routine parsing fails.
        FileNotFoundError: If ``case_dir`` is missing or ``require_template``
            is ``True`` and no MESA root is found.
    """
    if suite not in EXTRAS_FILES:
        raise ValueError(
            f"unknown suite {suite!r}; expected one of {tuple(EXTRAS_FILES)}"
        )
    case_path = pathlib.Path(case_dir)
    if not case_path.is_dir():
        raise FileNotFoundError(f"Case directory not found: {case_path}")

    root = _resolve_mesa_root(case_path, suite, mesa_dir)
    if root is None and require_template:
        raise FileNotFoundError(
            f"MESA templates/test_suite not found for suite {suite!r}; "
            "set MESA_DIR, pass mesa_dir=..., or pass require_template=False"
        )

    mmap = _resolve_migration_map(
        migration_map=migration_map, map_dir=map_dir, repo_root=repo_root
    )

    file_reports: list[ExtrasFileReport] = []
    custom_by_file: dict[str, tuple[str, ...]] = {}
    root_str = str(root) if root is not None else ""
    template_checked = root is not None

    for fname in EXTRAS_FILES[suite]:
        fpath = case_path / "src" / fname
        if not fpath.is_file():
            continue
        located = scan.inline_includes(fpath, (case_path / "src",))
        boiler: dict[str, frozenset[str]] = {}
        required: dict[str, frozenset[str]] = {}
        if root is not None:
            boiler, required = _suite_skeleton(root_str, suite, fname)
        report = _analyze_located(
            located,
            file_name=fname,
            suite=suite,
            template_checked=template_checked,
            boiler=boiler,
            required=required,
            mmap=mmap,
        )
        file_reports.append(report)
        if report.defined_routines:
            custom_by_file[fname] = report.custom_routines

    other_hooks = tuple(
        hook for rep in file_reports for hook in rep.other_hooks
    )
    lifecycle_overrides = tuple(
        ovr for rep in file_reports for ovr in rep.lifecycle_overrides
    )
    merged_fields = _merge_case_fields(file_reports)

    return ExtrasCaseReport(
        suite=suite,
        case_dir=str(case_path),
        mesa_root=root_str,
        template_checked=template_checked,
        files=tuple(file_reports),
        custom_routines_by_file=custom_by_file,
        other_hooks=other_hooks,
        lifecycle_overrides=lifecycle_overrides,
        field_accesses=merged_fields,
    )
