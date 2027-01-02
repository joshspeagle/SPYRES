# SPDX-License-Identifier: GPL-3.0-or-later
"""Data model and fail-closed schema validation for MESA-to-SPYRES maps.

Defines the version-1 TOML fragment schema (``schema_version = 1``) for
``benchmarks/migration_map/`` covering MESA controls, history/profile columns,
user callbacks (``hooks``), state struct fields, routines, and forward-
compatible ``V2-S4`` internal runtime write entries (``[[internal_writes]]``).
"""

from __future__ import annotations

import dataclasses
import enum
import re
from collections.abc import Mapping
from typing import Any, Literal

SCHEMA_VERSION: int = 1
UNEVIDENCED_TRACKING_ISSUE: str = "#2058"


class EntryKind(enum.StrEnum):
    """Canonical category of a mapped MESA 26.4.1 item."""

    CONTROL = "control"
    COLUMN = "column"
    HOOK = "hook"
    FIELD = "field"
    ROUTINE = "routine"


class MigrationStatus(enum.StrEnum):
    """Migration disposition aligned with ``settings-contract.md``."""

    PORTED = "ported"
    PARTIAL = "partial"
    HEADLESS_PLOTTING = "headless_plotting"
    UNUSED = "unused"
    INERT_UNLESS_ENABLED = "inert_unless_enabled"
    UNIMPLEMENTED = "unimplemented"
    DEFERRED = "deferred"
    NOT_APPLICABLE = "not_applicable"


class PlotSupport(enum.StrEnum):
    """Python plotter support tier for plotting-namelist controls (#2102)."""

    HONOURED = "honoured"
    APPROXIMATED = "approximated"
    IGNORED = "ignored"


PLOT_SUPPORT_NAMELISTS: frozenset[str] = frozenset(
    {"pgstar", "pgbinary", "astero_pgstar_controls"}
)
IGNORED_PLOTTING_ISSUE: str = "#804"


RUST_REQUIRED_STATUSES: frozenset[MigrationStatus] = frozenset(
    {
        MigrationStatus.PORTED,
        MigrationStatus.PARTIAL,
        MigrationStatus.INERT_UNLESS_ENABLED,
    }
)

TRANSFORM_REQUIRED_STATUSES: frozenset[MigrationStatus] = frozenset(
    {
        MigrationStatus.PORTED,
        MigrationStatus.PARTIAL,
        MigrationStatus.INERT_UNLESS_ENABLED,
    }
)

EVIDENCE_REQUIRED_STATUSES: frozenset[MigrationStatus] = frozenset(
    {
        MigrationStatus.PORTED,
        MigrationStatus.PARTIAL,
        MigrationStatus.INERT_UNLESS_ENABLED,
        MigrationStatus.HEADLESS_PLOTTING,
        MigrationStatus.UNUSED,
        MigrationStatus.NOT_APPLICABLE,
    }
)

ISSUES_REQUIRED_STATUSES: frozenset[MigrationStatus] = frozenset(
    {
        MigrationStatus.PARTIAL,
        MigrationStatus.UNIMPLEMENTED,
        MigrationStatus.DEFERRED,
    }
)

ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {"schema_version", "rows", "internal_writes", "departures"}
)

REQUIRED_ROW_KEYS: frozenset[str] = frozenset(
    {
        "kind",
        "mesa_name",
        "mesa_source",
        "rust_target",
        "python_name",
        "status",
        "transform",
        "evidence",
        "issues",
    }
)

OPTIONAL_ROW_KEYS: frozenset[str] = frozenset(
    {
        "namelist",
        "fortran_type",
        "read_when",
        "notes",
        "plot_support",
        "plot_option",
    }
)

ALLOWED_ROW_KEYS: frozenset[str] = REQUIRED_ROW_KEYS | OPTIONAL_ROW_KEYS

REQUIRED_INTERNAL_WRITE_KEYS: frozenset[str] = frozenset(
    {
        "site_id",
        "namelist",
        "mesa_name",
        "mesa_source",
        "rust_target",
        "status",
        "trigger",
        "evidence",
        "issues",
    }
)

OPTIONAL_INTERNAL_WRITE_KEYS: frozenset[str] = frozenset({"notes"})

ALLOWED_INTERNAL_WRITE_KEYS: frozenset[str] = (
    REQUIRED_INTERNAL_WRITE_KEYS | OPTIONAL_INTERNAL_WRITE_KEYS
)

DEPARTURE_APPROVAL_STATUSES: tuple[str, ...] = (
    "proposed",
    "approved",
    "rejected",
    "retired",
)

DEPARTURE_KINDS: tuple[str, ...] = ("physics", "numerics")

REQUIRED_DEPARTURE_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "kind",
        "migration_map_row",
        "batch",
        "mechanism",
        "affected_controls",
        "affected_outputs",
        "evidence",
        "approval_status",
    }
)

OPTIONAL_DEPARTURE_KEYS: frozenset[str] = frozenset(
    {
        "deferred_issue",
        "algorithm_name",
        "approved_by",
        "flag_name",
        "flag_expires",
        "ledger_id",
        "mesa_shift",
        "physics_argument",
        "notes",
    }
)

ALLOWED_DEPARTURE_KEYS: frozenset[str] = (
    REQUIRED_DEPARTURE_KEYS | OPTIONAL_DEPARTURE_KEYS
)

_DEPARTURE_ID_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_FLAG_EXPIRES_RE: re.Pattern[str] = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}|v\d+\.\d+\.\d+(?:[A-Za-z0-9.-]+)?)$"
)

STANDARD_STEM_TO_KIND: dict[str, EntryKind] = {
    "controls": EntryKind.CONTROL,
    "columns": EntryKind.COLUMN,
    "hooks": EntryKind.HOOK,
    "fields": EntryKind.FIELD,
    "routines": EntryKind.ROUTINE,
}

_NAMELIST_RE: re.Pattern[str] = re.compile(r"^[a-z_][a-z0-9_]*$")
_FORTRAN_TYPE_RE: re.Pattern[str] = re.compile(
    r"^(?:real(?:\([a-z0-9_]+\))?|integer(?:\([a-z0-9_]+\))?"
    r"|logical(?:\([a-z0-9_]+\))?|character(?:\(len=[a-z0-9_*]+\))?)"
    r"(?:, dimension\([a-z0-9_:,]+\))?$"
)
_CITATION_RE: re.Pattern[str] = re.compile(
    r"^(?P<path>[^:\s]+):(?P<start>[1-9][0-9]*)(?:-(?P<end>[1-9][0-9]*))?$"
)
_LINE_SPEC_RE: re.Pattern[str] = re.compile(
    r"^(?P<start>[1-9][0-9]*)(?:-(?P<end>[1-9][0-9]*))?$"
)
_RUST_FILE_RE: re.Pattern[str] = re.compile(
    r"^crates/[A-Za-z0-9_-]+/src/.+\.rs$"
)
_RUST_SYMBOL_PATH_RE: re.Pattern[str] = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*$"
)
_ISSUE_RE: re.Pattern[str] = re.compile(
    r"^(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#[1-9][0-9]*$"
)
_EVIDENCE_REPO_PREFIXES: tuple[str, ...] = (
    "crates/",
    "src/",
    "tests/",
    "scripts/",
    "benchmarks/",
    "docs/",
    "notes/",
    ".github/",
    "./",
    "../",
    "/",
    "~/",
)
_CASE_ID_RE: re.Pattern[str] = re.compile(
    r"^(?:star|binary|astero)/[A-Za-z0-9][A-Za-z0-9._+-]*$"
)
_SOURCE_EXT_RE: re.Pattern[str] = re.compile(
    r"(?:^|/)[^/\s:]+\.(?:rs|py|pyi|f90|f95|f03|f08|f77|f|for|inc|fypp"
    r"|c|cc|cpp|cxx|h|hh|hpp|defaults|list|toml|json|md|rst|sh|bash"
    r"|tsv|csv|txt|yml|yaml|in|dat|mod|photo|hex)"
    r"(?:(?::[0-9]+(?:-[0-9]+)?)|(?:::[A-Za-z0-9_:]+))?$",
    re.IGNORECASE,
)
_LINE_ANCHOR_RE: re.Pattern[str] = re.compile(r"#L[0-9]+(?:-L?[0-9]+)?(?:\b|$)")
_PYTEST_NODE_ID_RE: re.Pattern[str] = re.compile(
    r"^(?:test:)?tests/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_]+\.py::"
    r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*(?:\[[^\]\s]+\])?$"
)
_ORACLE_ID_RE: re.Pattern[str] = re.compile(
    r"^oracle:[A-Za-z0-9][A-Za-z0-9._-]*$"
)
_RUST_TEST_ID_RE: re.Pattern[str] = re.compile(
    r"^test:[A-Za-z_][A-Za-z0-9_-]*(?:::[A-Za-z_][A-Za-z0-9_-]*)+$"
)


@dataclasses.dataclass(frozen=True, slots=True)
class SourceCitation:
    """Parsed upstream MESA source citation ``<subdir>/...:<line[-end]>``.

    Attributes:
        path: Safe normalized POSIX path relative to the MESA 26.4.1 root.
        line_start: 1-based starting line number.
        line_end: 1-based inclusive ending line number (``>= line_start``).
    """

    path: str
    line_start: int
    line_end: int


@dataclasses.dataclass(frozen=True, slots=True)
class RustTarget:
    """Parsed SPYRES ``rust_target`` reference.

    Supports ``crates/<crate>/src/...rs``, optional ``:<line[-end]>``, and
    optional ``::<Symbol>[::<Member>...][+<Symbol>...]`` suffixes.

    Attributes:
        raw: Original raw target string.
        path: Safe normalized repository-relative POSIX path to a ``.rs`` file.
        line_start: Optional 1-based starting line number.
        line_end: Optional 1-based inclusive ending line number.
        symbol: Optional Rust item or ``+``-joined symbol paths.
    """

    raw: str
    path: str
    line_start: int | None
    line_end: int | None
    symbol: str | None

    @property
    def symbols(self) -> tuple[str, ...]:
        """Return individual ``+``-delimited Rust symbol paths."""
        if not self.symbol:
            return ()
        return tuple(self.symbol.split("+"))


@dataclasses.dataclass(frozen=True, slots=True)
class MigrationEntry:
    """Single migration-map row linking a MESA item to SPYRES.

    Attributes:
        kind: Item category (``control``, ``column``, ``hook``, ``field``, or
            ``routine``).
        mesa_name: Canonical MESA 26.4.1 identifier.
        mesa_source: Upstream MESA ``<subdir>/...:<line[-end]>`` citation.
        rust_target: SPYRES target ``crates/<crate>/src/...rs[::Symbol]``, or
            empty string for non-Rust statuses.
        python_name: For a control, its ``spyres-config/1`` path; for a field,
            its name in the read-only ``get()`` accessor (``#1832``); for a
            hook, its method name in the public Python extras API (``#2003``);
            or empty string otherwise.
        status: Migration disposition in ``MigrationStatus``.
        transform: Mapping rule description (required when implemented).
        evidence: Passing case id, oracle id, or test id supporting ``status``
            (never a source path).
        issues: Sequence of GitHub tracker references (``#NNN`` or
            ``owner/repo#NNN``).
        namelist: Lowercase Fortran namelist group for ``control`` rows.
        fortran_type: Normalized Fortran declaration type for ``control`` rows
            (``<base>`` or ``<base>, dimension(<dims>)``, e.g. ``real(dp)``,
            ``integer``, ``logical``, ``character(len=strlen)``, or
            ``real(dp), dimension(0:3,max_nl)``), derived strictly from MESA
            ``26.4.1`` declaring ``.inc`` / ``*_def.f90`` / ``*_ctrls_io.f90``
            sources (``#2024``).
        read_when: Optional predicate expression describing when the item is
            consulted at runtime.
        notes: Optional human-readable notes.
        plot_support: Python plotter disposition (``honoured``,
            ``approximated``, or ``ignored``) required on ``headless_plotting``
            controls from ``pgstar``, ``pgbinary``, or
            ``astero_pgstar_controls`` (#2102).
        plot_option: ``spyres.plotting`` reader option fed by the control;
            required when ``plot_support`` is ``honoured`` or ``approximated``
            and empty otherwise (#2102).
    """

    kind: EntryKind
    mesa_name: str
    mesa_source: str
    rust_target: str
    python_name: str
    status: MigrationStatus
    transform: str
    evidence: str
    issues: tuple[str, ...]
    namelist: str = ""
    fortran_type: str = ""
    read_when: str = ""
    notes: str = ""
    plot_support: str = ""
    plot_option: str = ""

    @property
    def identity_key(self) -> tuple[str, ...]:
        """Case-insensitive canonical uniqueness key for this entry."""
        if self.kind == EntryKind.CONTROL:
            return (
                self.kind.value,
                self.namelist.lower(),
                self.mesa_name.lower(),
            )
        return (self.kind.value, self.mesa_name.lower())


@dataclasses.dataclass(frozen=True, slots=True)
class InternalWriteEntry:
    """Forward-compatible ``V2-S4`` MESA-internal runtime write catalogue row.

    Attributes:
        site_id: Unique catalogue identifier (e.g., ``evolve:relax_dt``).
        namelist: Lowercase namelist owning the mutated control.
        mesa_name: Target MESA control name mutated at runtime.
        mesa_source: Upstream MESA ``<subdir>/...:<line[-end]>`` write site.
        rust_target: SPYRES target ``crates/<crate>/src/...rs[::Symbol]``, or
            empty string if unimplemented/deferred/not applicable.
        status: Migration disposition in ``MigrationStatus``.
        trigger: Runtime condition or hook context triggering the write.
        evidence: Passing case id, oracle id, or test id supporting ``status``
            (never a source path).
        issues: Sequence of GitHub tracker references.
        notes: Optional human-readable notes.
    """

    site_id: str
    namelist: str
    mesa_name: str
    mesa_source: str
    rust_target: str
    status: MigrationStatus
    trigger: str
    evidence: str
    issues: tuple[str, ...]
    notes: str = ""

    @property
    def identity_key(self) -> str:
        """Canonical case-insensitive ``site_id`` key for this entry."""
        return self.site_id.lower()


@dataclasses.dataclass(frozen=True, slots=True)
class DepartureEntry:
    """Departure record for ``spyres`` engine behavior differing from MESA.

    Matches ``docs/design/spyres-engine-v030.md`` section 6 (``#2209``).
    ``kind`` is ``"numerics"`` when the same equations are solved another way
    and ``"physics"`` when an equation, a physical input or the place where an
    effect acts changes (``#2484``).
    """

    id: str
    kind: str
    migration_map_row: str
    batch: str
    mechanism: str
    affected_controls: tuple[str, ...]
    affected_outputs: tuple[str, ...]
    evidence: tuple[str, ...]
    approval_status: str
    deferred_issue: str = ""
    algorithm_name: str = ""
    approved_by: str = ""
    flag_name: str = ""
    flag_expires: str = ""
    ledger_id: str = ""
    mesa_shift: str = ""
    physics_argument: str = ""
    notes: str = ""

    @property
    def identity_key(self) -> str:
        """Canonical case-insensitive departure ``id`` key."""
        return self.id.lower()


def parse_migration_map_row_key(raw: str) -> tuple[str, ...] | None:
    """Parse a departure's ``migration_map_row`` into a map identity key.

    Accepted forms:
    - ``control:<namelist>:<mesa_name>``
    - ``column:<mesa_name>``
    - ``hook:<mesa_name>``
    - ``field:<mesa_name>``
    - ``routine:<upstream_path>::<routine_name>``
    """
    stripped = raw.strip()
    if not stripped:
        return None
    kind_raw, sep, rest = stripped.partition(":")
    if not sep:
        return None
    kind = kind_raw.strip().lower()
    if kind == EntryKind.CONTROL.value:
        nl_raw, sep2, name_raw = rest.partition(":")
        nl = nl_raw.strip().lower()
        name = name_raw.strip().lower()
        if not sep2 or not nl or not name:
            return None
        return (kind, nl, name)
    if kind in {
        EntryKind.COLUMN.value,
        EntryKind.HOOK.value,
        EntryKind.FIELD.value,
        EntryKind.ROUTINE.value,
    }:
        name = rest.strip().lower()
        if not name:
            return None
        return (kind, name)
    return None


def is_safe_relpath(rel: str) -> bool:
    """Return ``True`` when ``rel`` is a normalized relative POSIX path."""
    if not rel or rel.startswith("/") or "\\" in rel or ":" in rel:
        return False
    parts = rel.split("/")
    return all(part not in {"", ".", ".."} for part in parts)


def parse_mesa_source(raw: str) -> SourceCitation:
    """Parse and validate a ``mesa_source`` citation string.

    Args:
        raw: Citation formatted as ``<mesa_subdir>/...:<line[-end]>``.

    Returns:
        Parsed :class:`SourceCitation`.

    Raises:
        ValueError: If the citation syntax, path, or line range is invalid.
    """
    if not raw or any(ch.isspace() for ch in raw):
        raise ValueError(
            f"malformed mesa_source {raw!r}: must not be empty or contain "
            "whitespace"
        )
    match = _CITATION_RE.fullmatch(raw)
    if match is None:
        raise ValueError(
            f"malformed mesa_source {raw!r}: expected "
            "'<subdir>/file:<line>' or '<subdir>/file:<start>-<end>'"
        )
    path = match.group("path")
    if not is_safe_relpath(path) or "/" not in path:
        raise ValueError(
            f"malformed mesa_source {raw!r}: path must be a normalized "
            "relative '<subdir>/...' path"
        )
    if path.startswith(("crates/", "src/")):
        raise ValueError(
            f"malformed mesa_source {raw!r}: expected upstream MESA path, "
            f"not SPYRES path {path!r}"
        )
    start = int(match.group("start"))
    end_raw = match.group("end")
    end = int(end_raw) if end_raw is not None else start
    if end < start:
        raise ValueError(
            f"malformed mesa_source {raw!r}: end line {end} < start line "
            f"{start}"
        )
    return SourceCitation(path=path, line_start=start, line_end=end)


def _split_target_head(
    raw: str, head: str
) -> tuple[str, int | None, int | None]:
    if ":" not in head:
        return (head, None, None)
    if head.count(":") != 1:
        raise ValueError(
            f"malformed rust_target {raw!r}: unexpected ':' in path"
        )
    path, line_spec = head.split(":", 1)
    line_match = _LINE_SPEC_RE.fullmatch(line_spec)
    if line_match is None:
        raise ValueError(
            f"malformed rust_target {raw!r}: invalid line specification "
            f"{line_spec!r}"
        )
    line_start = int(line_match.group("start"))
    end_raw = line_match.group("end")
    line_end = int(end_raw) if end_raw is not None else line_start
    if line_end < line_start:
        raise ValueError(
            f"malformed rust_target {raw!r}: end line {line_end} < start "
            f"line {line_start}"
        )
    return (path, line_start, line_end)


def parse_rust_target(raw: str) -> RustTarget:
    """Parse and validate a non-empty ``rust_target`` reference.

    Args:
        raw: Reference formatted as ``crates/<crate>/src/...rs``, optionally
            with ``:<line[-end]>`` and/or
            ``::<Symbol>[::<Member>...][+<Symbol>...]``.

    Returns:
        Parsed :class:`RustTarget`.

    Raises:
        ValueError: If the target path, line span, or symbol syntax is invalid.
    """
    if not raw or any(ch.isspace() for ch in raw):
        raise ValueError(
            f"malformed rust_target {raw!r}: must not be empty or contain "
            "whitespace"
        )
    if "::" in raw:
        head, _, symbol = raw.partition("::")
        parts = symbol.split("+") if symbol else []
        if not parts or any(
            not part or _RUST_SYMBOL_PATH_RE.fullmatch(part) is None
            for part in parts
        ):
            raise ValueError(
                f"malformed rust_target {raw!r}: invalid Rust symbol suffix "
                f"{symbol!r}"
            )
    else:
        head = raw
        symbol = None

    path, line_start, line_end = _split_target_head(raw, head)
    if not is_safe_relpath(path) or _RUST_FILE_RE.fullmatch(path) is None:
        raise ValueError(
            f"malformed rust_target {raw!r}: path must match "
            "'crates/<crate>/src/<rel>.rs'"
        )
    return RustTarget(
        raw=raw,
        path=path,
        line_start=line_start,
        line_end=line_end,
        symbol=symbol,
    )


def validate_issue_ref(raw: str) -> str:
    """Validate a single issue tag (``#NNN`` or ``owner/repo#NNN``).

    Args:
        raw: Issue reference string.

    Returns:
        Validated issue string.

    Raises:
        ValueError: If ``raw`` does not match the tracker reference grammar.
    """
    if _ISSUE_RE.fullmatch(raw) is None:
        raise ValueError(
            f"malformed issue reference {raw!r}: expected '#NNN' or "
            "'owner/repo#NNN'"
        )
    return raw


def _is_valid_pytest_node_id(tok: str) -> bool:
    if _PYTEST_NODE_ID_RE.fullmatch(tok) is None:
        return False
    body = tok[5:] if tok.startswith("test:") else tok
    file_part = body.split("::", 1)[0]
    return is_safe_relpath(file_part)


def _validate_evidence_token(
    tok: str,
    *,
    valid_cases: frozenset[str] | None,
) -> str | None:
    if "\\" in tok:
        return "source/file path contains backslash"
    if "://" in tok:
        return "URL/URI path containing '://'"
    if _LINE_ANCHOR_RE.search(tok) is not None:
        return "source line anchor '#L<n>'"
    if "~/" in tok:
        return "home-relative path '~/'"

    if _is_valid_pytest_node_id(tok):
        return None
    if tok.startswith("oracle:"):
        oid = tok[7:]
        if (
            _ORACLE_ID_RE.fullmatch(tok) is None
            or ".." in oid
            or oid.endswith(".")
        ):
            return f"malformed oracle id {tok!r}"
        if _SOURCE_EXT_RE.search(oid) is not None:
            return f"source/file path {tok!r}"
        return None
    if tok.startswith("test:"):
        if _RUST_TEST_ID_RE.fullmatch(tok) is None:
            return f"malformed test id {tok!r}"
        if _SOURCE_EXT_RE.search(tok[5:]) is not None:
            return f"source/file path {tok!r}"
        return None
    if tok.startswith("case:"):
        cid = tok[5:]
        if (
            _CASE_ID_RE.fullmatch(cid) is None
            or ".." in cid
            or _SOURCE_EXT_RE.search(cid) is not None
        ):
            return f"malformed case id {tok!r}"
        if valid_cases is not None and cid not in valid_cases:
            return f"unknown case id {cid!r} not in case_manifest.toml"
        return None
    if (
        _CASE_ID_RE.fullmatch(tok) is not None
        and ".." not in tok
        and _SOURCE_EXT_RE.search(tok) is None
    ):
        if valid_cases is not None and tok in valid_cases:
            return None
        if valid_cases is not None:
            return f"unknown case id {tok!r} not in case_manifest.toml"
        return f"bare case id {tok!r} requires case_manifest.toml"

    if tok.startswith(_EVIDENCE_REPO_PREFIXES):
        return f"source path {tok!r}"
    if _SOURCE_EXT_RE.search(tok) is not None:
        return f"source/file path {tok!r}"
    if "/" in tok:
        return f"path-like value {tok!r}"
    return (
        f"unrecognized evidence token {tok!r} "
        "(expected case:<suite>/<case>, oracle:<id>, test:<rust_path>, "
        "or pytest node id)"
    )


def find_source_path_evidence(
    raw: str,
    *,
    valid_cases: frozenset[str] | None = None,
) -> str | None:
    """Return a reason string when ``evidence`` violates D-10 ID grammars.

    Splits ``raw`` on whitespace and requires every token to fully match one
    of the four accepted forms: a passing case id (``case:<suite>/<case>`` or
    bare ``<suite>/<case>`` present in ``case_manifest.toml`` when provided),
    an oracle id (``oracle:<id>``), a Rust test id (``test:<mod>::<name>``),
    or a pytest node id under ``tests/`` (``[test:]tests/...py::test_name``).
    Source paths, URLs, home-relative paths, ``#L<n>`` anchors, ``.hex``
    paths, free text, and trailing tokens are rejected.

    Args:
        raw: Raw ``evidence`` string from a migration-map entry.
        valid_cases: Optional set of ``<suite>/<case>`` identifiers loaded from
            ``benchmarks/history_harness/case_manifest.toml``.

    Returns:
        Short diagnostic reason if any whitespace-delimited token fails the
        accepted grammar, otherwise ``None``.
    """
    s = raw.strip()
    if not s:
        return None
    for tok in s.split():
        reason = _validate_evidence_token(tok, valid_cases=valid_cases)
        if reason is not None:
            return reason
    return None


def expected_stem_kind(
    stem: str,
) -> EntryKind | Literal["internal_writes", "departures"] | None:
    """Return the constrained kind for standard fragment stems, if any.

    Standard stems ``controls``, ``columns``, ``hooks``, ``fields``, and
    ``routines`` (plus ``<stem>_*`` sharded files) restrict ``[[rows]]`` to
    that single ``EntryKind``. ``internal_writes`` restricts entries to
    ``[[internal_writes]]``, and ``departures`` restricts entries to
    ``[[departures]]``. Custom stems return ``None``.
    """
    if stem == "internal_writes" or stem.startswith("internal_writes_"):
        return "internal_writes"
    if stem == "departures" or stem.startswith("departures_"):
        return "departures"
    for std_stem, kind in STANDARD_STEM_TO_KIND.items():
        if stem == std_stem or stem.startswith(f"{std_stem}_"):
            return kind
    return None


def extract_row_identity_key(
    raw: Mapping[str, Any],
) -> tuple[str, ...] | None:
    """Return the canonical identity key if enough string keys exist."""
    kind_val = raw.get("kind")
    name_val = raw.get("mesa_name")
    if not isinstance(kind_val, str) or not isinstance(name_val, str):
        return None
    if kind_val not in set(EntryKind):
        return None
    name_norm = name_val.strip().lower()
    if not name_norm:
        return None
    if kind_val == EntryKind.CONTROL.value:
        nl_val = raw.get("namelist")
        if not isinstance(nl_val, str) or not nl_val.strip():
            return None
        return (kind_val, nl_val.strip().lower(), name_norm)
    return (kind_val, name_norm)


def _check_str_field(
    raw: Mapping[str, Any],
    field: str,
    *,
    origin: str,
    errors: list[str],
    default: str = "",
) -> str | None:
    if field not in raw:
        return default
    val = raw[field]
    if not isinstance(val, str):
        errors.append(
            f"{origin}: field {field!r} must be str, got {type(val).__name__}"
        )
        return None
    return val


def _validate_identifier(
    raw: Mapping[str, Any],
    field: str,
    val: str | None,
    *,
    origin: str,
    errors: list[str],
) -> None:
    if (
        val is not None
        and field in raw
        and (not val or any(ch.isspace() for ch in val))
    ):
        errors.append(
            f"{origin}: {field!r} must be non-empty without whitespace, got "
            f"{val!r}"
        )


def _validate_status_and_rust(
    raw: Mapping[str, Any],
    status_str: str | None,
    rust_target: str | None,
    *,
    origin: str,
    errors: list[str],
) -> MigrationStatus | None:
    status: MigrationStatus | None = None
    if status_str is not None and "status" in raw:
        try:
            status = MigrationStatus(status_str)
        except ValueError:
            allowed_statuses = [s.value for s in MigrationStatus]
            errors.append(
                f"{origin}: unknown status {status_str!r}; expected one of "
                f"{allowed_statuses}"
            )

    if rust_target is not None and "rust_target" in raw:
        if not rust_target:
            if status is not None and status in RUST_REQUIRED_STATUSES:
                errors.append(
                    f"{origin}: status {status.value!r} requires non-empty "
                    "'rust_target'"
                )
        else:
            try:
                parse_rust_target(rust_target)
            except ValueError as exc:
                errors.append(f"{origin}: {exc}")
    return status


def _validate_status_text_field(
    raw: Mapping[str, Any],
    field: str,
    val: str | None,
    status: MigrationStatus | None,
    required_statuses: frozenset[MigrationStatus],
    *,
    origin: str,
    errors: list[str],
) -> None:
    if val is None or field not in raw:
        return
    if val and not val.strip():
        errors.append(f"{origin}: {field!r} must not be whitespace-only")
    elif status is not None and status in required_statuses and not val.strip():
        errors.append(
            f"{origin}: status {status.value!r} requires non-empty {field!r}"
        )


def _validate_issues_field(
    raw: Mapping[str, Any],
    status: MigrationStatus | None,
    *,
    origin: str,
    errors: list[str],
) -> tuple[str, ...] | None:
    issues_raw = raw.get("issues")
    if issues_raw is None:
        return None
    if not isinstance(issues_raw, list) or not all(
        isinstance(item, str) for item in issues_raw
    ):
        errors.append(f"{origin}: field 'issues' must be a list of strings")
        return None
    seen_issues: set[str] = set()
    validated: list[str] = []
    for item in issues_raw:
        try:
            clean = validate_issue_ref(item)
        except ValueError as exc:
            errors.append(f"{origin}: {exc}")
            continue
        if clean in seen_issues:
            errors.append(f"{origin}: duplicate issue {clean!r} in 'issues'")
            continue
        seen_issues.add(clean)
        validated.append(clean)
    substantive_issues = [
        tag for tag in validated if tag != UNEVIDENCED_TRACKING_ISSUE
    ]
    if (
        status is not None
        and status in ISSUES_REQUIRED_STATUSES
        and not substantive_issues
    ):
        errors.append(
            f"{origin}: status {status.value!r} requires at least one issue"
        )
    return tuple(validated)


def _validate_row_kind_and_namelist(
    kind_str: str | None,
    namelist: str | None,
    *,
    has_kind: bool,
    expected_kind: EntryKind | None,
    origin: str,
    errors: list[str],
) -> EntryKind | None:
    kind: EntryKind | None = None
    if kind_str is not None and has_kind:
        try:
            kind = EntryKind(kind_str)
        except ValueError:
            allowed_kinds = [k.value for k in EntryKind]
            errors.append(
                f"{origin}: unknown kind {kind_str!r}; expected one of "
                f"{allowed_kinds}"
            )
    if expected_kind is not None and kind is not None and kind != expected_kind:
        errors.append(
            f"{origin}: kind {kind.value!r} does not match fragment kind "
            f"{expected_kind.value!r}"
        )
    if namelist is not None and kind is not None:
        if kind == EntryKind.CONTROL:
            if not namelist:
                errors.append(
                    f"{origin}: kind 'control' requires non-empty 'namelist'"
                )
            elif _NAMELIST_RE.fullmatch(namelist) is None:
                errors.append(
                    f"{origin}: malformed namelist {namelist!r}: expected "
                    "lowercase identifier"
                )
        elif namelist:
            errors.append(
                f"{origin}: non-empty 'namelist' ({namelist!r}) is only "
                f"valid for kind 'control', not {kind.value!r}"
            )
    return kind


def _validate_plot_support_fields(
    plot_support: str | None,
    plot_option: str | None,
    kind: EntryKind | None,
    namelist: str | None,
    status: MigrationStatus | None,
    evidence: str | None,
    issues: tuple[str, ...] | None,
    *,
    require_plot_support: bool = True,
    origin: str,
    errors: list[str],
) -> None:
    if kind is None or status is None or namelist is None:
        return
    needs_plot = (
        kind == EntryKind.CONTROL
        and status == MigrationStatus.HEADLESS_PLOTTING
        and namelist in PLOT_SUPPORT_NAMELISTS
    )
    ps = plot_support or ""
    po = plot_option or ""
    if not needs_plot:
        if ps:
            errors.append(
                f"{origin}: non-empty 'plot_support' ({ps!r}) is only allowed "
                f"for headless_plotting controls in "
                f"{sorted(PLOT_SUPPORT_NAMELISTS)}"
            )
        if po:
            errors.append(
                f"{origin}: non-empty 'plot_option' ({po!r}) is only allowed "
                "when plot_support is 'honoured' or 'approximated'"
            )
        return
    if not ps and not require_plot_support:
        if po:
            errors.append(
                f"{origin}: non-empty 'plot_option' ({po!r}) is only allowed "
                "when plot_support is 'honoured' or 'approximated'"
            )
        return
    valid = {p.value for p in PlotSupport}
    if ps not in valid:
        errors.append(
            f"{origin}: 'plot_support' must be one of {sorted(valid)} for "
            f"headless_plotting control in namelist {namelist!r}, got {ps!r}"
        )
        return
    if ps in {PlotSupport.HONOURED.value, PlotSupport.APPROXIMATED.value}:
        if not po.strip():
            errors.append(
                f"{origin}: 'plot_option' is required when plot_support={ps!r}"
            )
        if evidence is not None and not any(
            tok.startswith("test:")
            and "test_migration_map_nonruntime.py" not in tok
            for tok in evidence.split()
        ):
            errors.append(
                f"{origin}: plot_support={ps!r} requires at least one "
                "plotting 'test:' evidence token"
            )
    else:
        if po:
            errors.append(
                f"{origin}: 'plot_option' must be empty when "
                "plot_support='ignored'"
            )
        if issues is not None and IGNORED_PLOTTING_ISSUE not in issues:
            errors.append(
                f"{origin}: plot_support='ignored' must cite "
                f"{IGNORED_PLOTTING_ISSUE!r} in 'issues'"
            )


def _validate_fortran_type(
    fortran_type: str | None,
    kind: EntryKind | None,
    *,
    origin: str,
    errors: list[str],
) -> None:
    if not fortran_type or kind is None:
        return
    if kind != EntryKind.CONTROL:
        errors.append(
            f"{origin}: non-empty 'fortran_type' ({fortran_type!r}) is only "
            f"valid for kind 'control', not {kind.value!r}"
        )
        return
    if _FORTRAN_TYPE_RE.fullmatch(fortran_type) is None:
        errors.append(
            f"{origin}: malformed fortran_type {fortran_type!r}: expected "
            "normalized '<base>' or '<base>, dimension(<dims>)'"
        )


def parse_row_mapping(
    raw: Mapping[str, Any],
    *,
    origin: str,
    expected_kind: EntryKind | None = None,
    require_plot_support: bool = True,
) -> tuple[MigrationEntry | None, list[str]]:
    """Parse and validate a single ``[[rows]]`` TOML table.

    Args:
        raw: Parsed TOML mapping for one row.
        origin: Diagnostic prefix (e.g. ``controls.toml#rows[0]``).
        expected_kind: Optional required ``EntryKind`` enforced by filename.

    Returns:
        Tuple ``(entry, errors)``. ``entry`` is ``None`` if any error occurred.
    """
    errors: list[str] = []
    extra = sorted(set(raw) - ALLOWED_ROW_KEYS)
    if extra:
        errors.append(f"{origin}: unknown field(s): {extra}")
    missing = sorted(REQUIRED_ROW_KEYS - set(raw))
    if missing:
        errors.append(f"{origin}: missing required field(s): {missing}")

    kind_str = _check_str_field(raw, "kind", origin=origin, errors=errors)
    mesa_name = _check_str_field(raw, "mesa_name", origin=origin, errors=errors)
    mesa_src = _check_str_field(
        raw, "mesa_source", origin=origin, errors=errors
    )
    rust_tgt = _check_str_field(
        raw, "rust_target", origin=origin, errors=errors
    )
    py_name = _check_str_field(raw, "python_name", origin=origin, errors=errors)
    status_str = _check_str_field(raw, "status", origin=origin, errors=errors)
    transform = _check_str_field(raw, "transform", origin=origin, errors=errors)
    evidence = _check_str_field(raw, "evidence", origin=origin, errors=errors)
    namelist = _check_str_field(raw, "namelist", origin=origin, errors=errors)
    fortran_type = _check_str_field(
        raw, "fortran_type", origin=origin, errors=errors
    )
    read_when = _check_str_field(raw, "read_when", origin=origin, errors=errors)
    notes = _check_str_field(raw, "notes", origin=origin, errors=errors)
    plot_support = _check_str_field(
        raw, "plot_support", origin=origin, errors=errors
    )
    plot_option = _check_str_field(
        raw, "plot_option", origin=origin, errors=errors
    )

    kind = _validate_row_kind_and_namelist(
        kind_str,
        namelist,
        has_kind="kind" in raw,
        expected_kind=expected_kind,
        origin=origin,
        errors=errors,
    )
    _validate_fortran_type(fortran_type, kind, origin=origin, errors=errors)
    _validate_identifier(
        raw, "mesa_name", mesa_name, origin=origin, errors=errors
    )
    if py_name:
        _validate_identifier(
            raw, "python_name", py_name, origin=origin, errors=errors
        )
    if mesa_src is not None and "mesa_source" in raw:
        try:
            parse_mesa_source(mesa_src)
        except ValueError as exc:
            errors.append(f"{origin}: {exc}")

    status = _validate_status_and_rust(
        raw, status_str, rust_tgt, origin=origin, errors=errors
    )
    _validate_status_text_field(
        raw,
        "transform",
        transform,
        status,
        TRANSFORM_REQUIRED_STATUSES,
        origin=origin,
        errors=errors,
    )
    issues = _validate_issues_field(raw, status, origin=origin, errors=errors)
    tracked_empty = (
        evidence == ""
        and issues is not None
        and UNEVIDENCED_TRACKING_ISSUE in issues
    )
    if not tracked_empty:
        _validate_status_text_field(
            raw,
            "evidence",
            evidence,
            status,
            EVIDENCE_REQUIRED_STATUSES,
            origin=origin,
            errors=errors,
        )
    for opt_name, opt_val in (
        ("read_when", read_when),
        ("notes", notes),
        ("plot_option", plot_option),
    ):
        if opt_val and not opt_val.strip():
            errors.append(f"{origin}: {opt_name!r} must not be whitespace-only")
    _validate_plot_support_fields(
        plot_support,
        plot_option,
        kind,
        namelist,
        status,
        evidence,
        issues,
        require_plot_support=require_plot_support,
        origin=origin,
        errors=errors,
    )
    if (
        errors
        or kind is None
        or status is None
        or issues is None
        or mesa_name is None
        or mesa_src is None
        or rust_tgt is None
        or py_name is None
        or transform is None
        or evidence is None
        or namelist is None
        or fortran_type is None
        or read_when is None
        or notes is None
        or plot_support is None
        or plot_option is None
    ):
        return (None, errors)

    return (
        MigrationEntry(
            kind=kind,
            mesa_name=mesa_name,
            mesa_source=mesa_src,
            rust_target=rust_tgt,
            python_name=py_name,
            status=status,
            transform=transform,
            evidence=evidence,
            issues=issues,
            namelist=namelist,
            fortran_type=fortran_type,
            read_when=read_when,
            notes=notes,
            plot_support=plot_support,
            plot_option=plot_option,
        ),
        errors,
    )


def parse_internal_write_mapping(
    raw: Mapping[str, Any],
    *,
    origin: str,
) -> tuple[InternalWriteEntry | None, list[str]]:
    """Parse and validate a single ``[[internal_writes]]`` TOML table.

    Args:
        raw: Parsed TOML mapping for one ``V2-S4`` internal-write site.
        origin: Diagnostic prefix (e.g. ``internal_writes.toml#0``).

    Returns:
        Tuple ``(entry, errors)``. ``entry`` is ``None`` if any error occurred.
    """
    errors: list[str] = []
    extra = sorted(set(raw) - ALLOWED_INTERNAL_WRITE_KEYS)
    if extra:
        errors.append(f"{origin}: unknown field(s): {extra}")
    missing = sorted(REQUIRED_INTERNAL_WRITE_KEYS - set(raw))
    if missing:
        errors.append(f"{origin}: missing required field(s): {missing}")

    site_id = _check_str_field(raw, "site_id", origin=origin, errors=errors)
    namelist = _check_str_field(raw, "namelist", origin=origin, errors=errors)
    mesa_name = _check_str_field(raw, "mesa_name", origin=origin, errors=errors)
    mesa_src = _check_str_field(
        raw, "mesa_source", origin=origin, errors=errors
    )
    rust_tgt = _check_str_field(
        raw, "rust_target", origin=origin, errors=errors
    )
    status_str = _check_str_field(raw, "status", origin=origin, errors=errors)
    trigger = _check_str_field(raw, "trigger", origin=origin, errors=errors)
    evidence = _check_str_field(raw, "evidence", origin=origin, errors=errors)
    notes = _check_str_field(raw, "notes", origin=origin, errors=errors)

    _validate_identifier(raw, "site_id", site_id, origin=origin, errors=errors)
    if (
        namelist is not None
        and "namelist" in raw
        and _NAMELIST_RE.fullmatch(namelist) is None
    ):
        errors.append(
            f"{origin}: malformed namelist {namelist!r}: expected lowercase "
            "identifier"
        )
    _validate_identifier(
        raw, "mesa_name", mesa_name, origin=origin, errors=errors
    )
    if mesa_src is not None and "mesa_source" in raw:
        try:
            parse_mesa_source(mesa_src)
        except ValueError as exc:
            errors.append(f"{origin}: {exc}")

    status = _validate_status_and_rust(
        raw, status_str, rust_tgt, origin=origin, errors=errors
    )
    _validate_status_text_field(
        raw,
        "trigger",
        trigger,
        status,
        TRANSFORM_REQUIRED_STATUSES,
        origin=origin,
        errors=errors,
    )
    issues = _validate_issues_field(raw, status, origin=origin, errors=errors)
    tracked_empty = (
        evidence == ""
        and issues is not None
        and UNEVIDENCED_TRACKING_ISSUE in issues
    )
    if not tracked_empty:
        _validate_status_text_field(
            raw,
            "evidence",
            evidence,
            status,
            EVIDENCE_REQUIRED_STATUSES,
            origin=origin,
            errors=errors,
        )
    if notes and not notes.strip():
        errors.append(f"{origin}: 'notes' must not be whitespace-only")
    if (
        errors
        or status is None
        or issues is None
        or site_id is None
        or namelist is None
        or mesa_name is None
        or mesa_src is None
        or rust_tgt is None
        or trigger is None
        or evidence is None
        or notes is None
    ):
        return (None, errors)

    return (
        InternalWriteEntry(
            site_id=site_id,
            namelist=namelist,
            mesa_name=mesa_name,
            mesa_source=mesa_src,
            rust_target=rust_tgt,
            status=status,
            trigger=trigger,
            evidence=evidence,
            issues=issues,
            notes=notes,
        ),
        errors,
    )


def _check_str_list_field(
    raw: Mapping[str, Any],
    field: str,
    *,
    origin: str,
    errors: list[str],
) -> tuple[str, ...] | None:
    if field not in raw:
        return None
    val = raw[field]
    if not isinstance(val, list):
        errors.append(f"{origin}: {field!r} must be a list of strings")
        return None
    out: list[str] = []
    for idx, item in enumerate(val):
        if not isinstance(item, str) or not item.strip():
            errors.append(
                f"{origin}: {field}[{idx}] must be a non-empty string"
            )
            return None
        out.append(item.strip())
    return tuple(out)


def parse_departure_mapping(
    raw: Mapping[str, Any],
    *,
    origin: str,
) -> tuple[DepartureEntry | None, list[str]]:
    """Parse and validate a single ``[[departures]]`` TOML table.

    Args:
        raw: Parsed TOML mapping for one departure row.
        origin: Diagnostic prefix (e.g. ``departures.toml#departures[0]``).

    Returns:
        Tuple ``(entry, errors)``. ``entry`` is ``None`` if any error occurred.
    """
    errors: list[str] = []
    extra = sorted(set(raw) - ALLOWED_DEPARTURE_KEYS)
    if extra:
        errors.append(f"{origin}: unknown field(s): {extra}")
    missing = sorted(REQUIRED_DEPARTURE_KEYS - set(raw))
    if missing:
        errors.append(f"{origin}: missing required field(s): {missing}")

    dep_id = _check_str_field(raw, "id", origin=origin, errors=errors)
    kind = _check_str_field(raw, "kind", origin=origin, errors=errors)
    map_row = _check_str_field(
        raw, "migration_map_row", origin=origin, errors=errors
    )
    batch = _check_str_field(raw, "batch", origin=origin, errors=errors)
    mechanism = _check_str_field(raw, "mechanism", origin=origin, errors=errors)
    approval_status = _check_str_field(
        raw, "approval_status", origin=origin, errors=errors
    )
    affected_controls = _check_str_list_field(
        raw, "affected_controls", origin=origin, errors=errors
    )
    affected_outputs = _check_str_list_field(
        raw, "affected_outputs", origin=origin, errors=errors
    )
    evidence = _check_str_list_field(
        raw, "evidence", origin=origin, errors=errors
    )

    deferred_issue = _check_str_field(
        raw, "deferred_issue", origin=origin, errors=errors
    )
    algorithm_name = _check_str_field(
        raw, "algorithm_name", origin=origin, errors=errors
    )
    approved_by = _check_str_field(
        raw, "approved_by", origin=origin, errors=errors
    )
    flag_name = _check_str_field(raw, "flag_name", origin=origin, errors=errors)
    flag_expires = _check_str_field(
        raw, "flag_expires", origin=origin, errors=errors
    )
    ledger_id = _check_str_field(raw, "ledger_id", origin=origin, errors=errors)
    mesa_shift = _check_str_field(
        raw, "mesa_shift", origin=origin, errors=errors
    )
    physics_argument = _check_str_field(
        raw, "physics_argument", origin=origin, errors=errors
    )
    notes = _check_str_field(raw, "notes", origin=origin, errors=errors)

    if dep_id is not None and "id" in raw:
        if not dep_id or _DEPARTURE_ID_RE.fullmatch(dep_id) is None:
            errors.append(f"{origin}: invalid departure id {dep_id!r}")
    if kind is not None and "kind" in raw and kind not in DEPARTURE_KINDS:
        errors.append(
            f"{origin}: invalid departure kind {kind!r} "
            f"(expected one of {DEPARTURE_KINDS})"
        )
    if map_row is not None and "migration_map_row" in raw:
        if parse_migration_map_row_key(map_row) is None:
            errors.append(
                f"{origin}: malformed migration_map_row {map_row!r} "
                "(expected control:<namelist>:<name>, column:<name>, "
                "hook:<name>, field:<name>, or routine:<path>::<name>)"
            )
    if batch is not None and "batch" in raw and not batch.strip():
        errors.append(f"{origin}: 'batch' must be non-empty")
    if mechanism is not None and "mechanism" in raw and not mechanism.strip():
        errors.append(f"{origin}: 'mechanism' must be non-empty")
    if approval_status is not None and "approval_status" in raw:
        if approval_status not in DEPARTURE_APPROVAL_STATUSES:
            errors.append(
                f"{origin}: invalid approval_status {approval_status!r} "
                f"(expected one of {DEPARTURE_APPROVAL_STATUSES})"
            )
        elif approval_status == "approved":
            if evidence == ():
                errors.append(
                    f"{origin}: 'evidence' must be non-empty when "
                    "approval_status == 'approved'"
                )
            if not (approved_by and approved_by.strip()):
                errors.append(
                    f"{origin}: 'approved_by' must be non-empty when "
                    "approval_status == 'approved'"
                )
            if not (mesa_shift and mesa_shift.strip()):
                errors.append(
                    f"{origin}: 'mesa_shift' must be non-empty when "
                    "approval_status == 'approved'"
                )
            if kind == "physics" and not (
                physics_argument and physics_argument.strip()
            ):
                errors.append(
                    f"{origin}: 'physics_argument' must be non-empty when a "
                    "departure of kind 'physics' is approved"
                )
    if deferred_issue:
        try:
            validate_issue_ref(deferred_issue)
        except ValueError as exc:
            errors.append(f"{origin}: {exc}")
    if flag_expires and _FLAG_EXPIRES_RE.fullmatch(flag_expires) is None:
        errors.append(
            f"{origin}: invalid flag_expires {flag_expires!r} "
            "(expected YYYY-MM-DD or vX.Y.Z)"
        )
    if flag_name:
        if not (ledger_id and ledger_id.strip()):
            errors.append(
                f"{origin}: live experiment flag {flag_name!r} requires a "
                "non-empty 'ledger_id'"
            )
        if not (flag_expires and flag_expires.strip()):
            errors.append(
                f"{origin}: live experiment flag {flag_name!r} requires a "
                "non-empty 'flag_expires'"
            )
    if (
        mesa_shift is not None
        and "mesa_shift" in raw
        and not mesa_shift.strip()
    ):
        errors.append(f"{origin}: 'mesa_shift' must not be whitespace-only")
    if (
        physics_argument is not None
        and "physics_argument" in raw
        and not physics_argument.strip()
    ):
        errors.append(
            f"{origin}: 'physics_argument' must not be whitespace-only"
        )
    if notes and not notes.strip():
        errors.append(f"{origin}: 'notes' must not be whitespace-only")

    if (
        errors
        or dep_id is None
        or kind is None
        or map_row is None
        or batch is None
        or mechanism is None
        or approval_status is None
        or affected_controls is None
        or affected_outputs is None
        or evidence is None
        or deferred_issue is None
        or algorithm_name is None
        or approved_by is None
        or flag_name is None
        or flag_expires is None
        or ledger_id is None
        or mesa_shift is None
        or physics_argument is None
        or notes is None
    ):
        return (None, errors)

    return (
        DepartureEntry(
            id=dep_id,
            kind=kind,
            migration_map_row=map_row,
            batch=batch,
            mechanism=mechanism,
            affected_controls=affected_controls,
            affected_outputs=affected_outputs,
            evidence=evidence,
            approval_status=approval_status,
            deferred_issue=deferred_issue,
            algorithm_name=algorithm_name,
            approved_by=approved_by,
            flag_name=flag_name,
            flag_expires=flag_expires,
            ledger_id=ledger_id,
            mesa_shift=mesa_shift,
            physics_argument=physics_argument,
            notes=notes,
        ),
        errors,
    )
