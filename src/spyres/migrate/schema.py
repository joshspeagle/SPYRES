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


class DepartureKind(enum.StrEnum):
    """Canonical category of a v0.3.0 engine departure from MESA 26.4.1."""

    NEW_ALGORITHM = "new_algorithm"
    CHANGED_CONTROL = "changed_control"
    FIXED_UPSTREAM_BUG = "fixed_upstream_bug"
    DIFFERENT_DEFAULT = "different_default"


class DepartureStatus(enum.StrEnum):
    """Approval lifecycle state of a recorded departure (#2209, §6)."""

    PROPOSED = "proposed"
    APPROVED = "approved"
    REJECTED = "rejected"
    RETIRED = "retired"


REQUIRED_DEPARTURE_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "kind",
        "mechanism",
        "status",
        "controls",
        "outputs",
        "evidence",
    }
)

OPTIONAL_DEPARTURE_KEYS: frozenset[str] = frozenset(
    {
        "approval_batch",
        "deferred_issue",
        "experiment_flag",
        "experiment_expiry",
        "ledger_id",
        "notes",
    }
)

ALLOWED_DEPARTURE_KEYS: frozenset[str] = (
    REQUIRED_DEPARTURE_KEYS | OPTIONAL_DEPARTURE_KEYS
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
    that single ``EntryKind``. ``internal_writes`` (and ``internal_writes_*``)
    restricts entries to ``[[internal_writes]]``; ``departures`` (and
    ``departures_*``) restricts entries to ``[[departures]]``. Custom stems
    return ``None``.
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


@dataclasses.dataclass(frozen=True, slots=True)
class DepartureEntry:
    """Recorded v0.3.0 engine departure from MESA 26.4.1 (#2209, §6).

    Attributes:
        id: Unique departure identifier.
        kind: Departure category from :class:`DepartureKind`.
        mechanism: Non-empty description of the physical or numerical change.
        status: Lifecycle status from :class:`DepartureStatus`.
        controls: Affected control names.
        outputs: Affected history, profile, or diagnostic outputs.
        evidence: Scorecard and ledger links supporting the departure.
        approval_batch: Approval batch id required when
            ``status == "approved"``.
        deferred_issue: Optional positive deferred-register issue number.
        experiment_flag: Optional temporary experiment flag name.
        experiment_expiry: Expiry required when ``experiment_flag`` is set.
        ledger_id: Open ledger id required when ``experiment_flag`` is set.
        notes: Optional human-readable notes.
    """

    id: str
    kind: DepartureKind
    mechanism: str
    status: DepartureStatus
    controls: tuple[str, ...]
    outputs: tuple[str, ...]
    evidence: tuple[str, ...]
    approval_batch: str = ""
    deferred_issue: int | None = None
    experiment_flag: str = ""
    experiment_expiry: str = ""
    ledger_id: str = ""
    notes: str = ""

    @property
    def identity_key(self) -> str:
        """Canonical case-insensitive unique identifier for this departure."""
        return self.id.strip().lower()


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
        errors.append(
            f"{origin}: field {field!r} must be a list of strings, "
            f"got {type(val).__name__}"
        )
        return None
    items: list[str] = []
    bad = False
    for idx, elem in enumerate(val):
        if not isinstance(elem, str):
            errors.append(
                f"{origin}: field '{field}[{idx}]' must be str, "
                f"got {type(elem).__name__}"
            )
            bad = True
        elif not elem.strip():
            errors.append(
                f"{origin}: field '{field}[{idx}]' must not be empty or "
                "whitespace-only"
            )
            bad = True
        else:
            items.append(elem)
    return None if bad else tuple(items)


def _check_nonempty_str(
    raw: Mapping[str, Any],
    field: str,
    *,
    origin: str,
    errors: list[str],
) -> str | None:
    val = _check_str_field(raw, field, origin=origin, errors=errors)
    if field in raw and val is not None and not val.strip():
        errors.append(
            f"{origin}: field {field!r} must not be empty or whitespace-only"
        )
        return None
    return val


def parse_departure_mapping(
    raw: Mapping[str, Any],
    *,
    origin: str,
) -> tuple[DepartureEntry | None, list[str]]:
    """Parse and validate a single ``[[departures]]`` TOML table (#2209).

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

    dep_id = _check_nonempty_str(raw, "id", origin=origin, errors=errors)
    kind_str = _check_nonempty_str(raw, "kind", origin=origin, errors=errors)
    mechanism = _check_nonempty_str(
        raw, "mechanism", origin=origin, errors=errors
    )
    status_str = _check_nonempty_str(
        raw, "status", origin=origin, errors=errors
    )
    controls = _check_str_list_field(
        raw, "controls", origin=origin, errors=errors
    )
    outputs = _check_str_list_field(
        raw, "outputs", origin=origin, errors=errors
    )
    evidence = _check_str_list_field(
        raw, "evidence", origin=origin, errors=errors
    )

    approval_batch = _check_str_field(
        raw, "approval_batch", origin=origin, errors=errors
    )
    experiment_flag = _check_str_field(
        raw, "experiment_flag", origin=origin, errors=errors
    )
    experiment_expiry = _check_str_field(
        raw, "experiment_expiry", origin=origin, errors=errors
    )
    ledger_id = _check_str_field(raw, "ledger_id", origin=origin, errors=errors)
    notes = _check_str_field(raw, "notes", origin=origin, errors=errors)

    if notes and not notes.strip():
        errors.append(f"{origin}: 'notes' must not be whitespace-only")

    kind: DepartureKind | None = None
    if kind_str is not None and "kind" in raw:
        try:
            kind = DepartureKind(kind_str)
        except ValueError:
            allowed = [k.value for k in DepartureKind]
            errors.append(
                f"{origin}: invalid kind {kind_str!r}; expected one of "
                f"{allowed}"
            )

    status: DepartureStatus | None = None
    if status_str is not None and "status" in raw:
        try:
            status = DepartureStatus(status_str)
        except ValueError:
            allowed = [s.value for s in DepartureStatus]
            errors.append(
                f"{origin}: invalid status {status_str!r}; expected one of "
                f"{allowed}"
            )

    deferred_issue: int | None = None
    if "deferred_issue" in raw:
        raw_di = raw["deferred_issue"]
        if type(raw_di) is not int or raw_di <= 0:
            errors.append(
                f"{origin}: field 'deferred_issue' must be a positive int, "
                f"got {raw_di!r}"
            )
        else:
            deferred_issue = raw_di

    if status == DepartureStatus.APPROVED:
        if approval_batch is None or not approval_batch.strip():
            errors.append(
                f"{origin}: status 'approved' requires non-empty "
                "'approval_batch'"
            )
        if evidence is not None and len(evidence) == 0:
            errors.append(
                f"{origin}: status 'approved' requires non-empty 'evidence'"
            )

    if experiment_flag is not None and experiment_flag.strip():
        if experiment_expiry is None or not experiment_expiry.strip():
            errors.append(
                f"{origin}: live 'experiment_flag' requires non-empty "
                "'experiment_expiry'"
            )
        if ledger_id is None or not ledger_id.strip():
            errors.append(
                f"{origin}: live 'experiment_flag' requires non-empty "
                "'ledger_id'"
            )

    if (
        errors
        or dep_id is None
        or kind is None
        or mechanism is None
        or status is None
        or controls is None
        or outputs is None
        or evidence is None
        or approval_batch is None
        or experiment_flag is None
        or experiment_expiry is None
        or ledger_id is None
        or notes is None
    ):
        return (None, errors)

    return (
        DepartureEntry(
            id=dep_id,
            kind=kind,
            mechanism=mechanism,
            status=status,
            controls=controls,
            outputs=outputs,
            evidence=evidence,
            approval_batch=approval_batch,
            deferred_issue=deferred_issue,
            experiment_flag=experiment_flag,
            experiment_expiry=experiment_expiry,
            ledger_id=ledger_id,
            notes=notes,
        ),
        errors,
    )
