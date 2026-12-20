# SPDX-License-Identifier: GPL-3.0-or-later
"""Fail-closed repository validator for ``benchmarks/migration_map/``."""

from __future__ import annotations

import dataclasses
import pathlib
import re
import tomllib

from spyres.migrate import schema, store

DEFAULT_EVIDENCE_ALLOWLIST_NAME: str = "migration_map_evidence_allowlist.toml"

M0_SEED_IDENTITY_KEYS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("control", "controls", "initial_mass"),
        ("control", "kap", "zbase"),
        ("column", "model_number"),
        ("field", "star_age"),
        ("hook", "extras_startup"),
        ("routine", "do_evolve_step_part1"),
    }
)

_ALLOWLIST_ALLOWED_KEYS: frozenset[str] = frozenset(
    {"schema_version", "remove_in_issue", "fragments"}
)

_RUST_STRIP_RE: re.Pattern[str] = re.compile(
    r"//[^\n]*|/\*[\s\S]*?\*/|\bb?r(#*)\"[\s\S]*?\"\1"
    r"|b?\"(?:\\[\s\S]|[^\"\\])*\""
    r"|(?:\bb)?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^'\n\\])'"
)


@dataclasses.dataclass(frozen=True, slots=True)
class ValidationReport:
    """Result returned by :func:`check_migration_map`.

    Attributes:
        ok: ``True`` when all structural, schema, and target checks passed.
        map_dir: Resolved migration-map fragment directory path.
        repo_root: Resolved repository root path used for target lookup.
        files_checked: Sorted fragment filenames inspected.
        entry_count: Number of parsed ``[[rows]]`` entries.
        internal_write_count: Number of parsed ``[[internal_writes]]`` entries.
        counts_by_kind: Row counts keyed by :class:`schema.EntryKind` value.
        counts_by_status: Row counts keyed by :class:`schema.MigrationStatus`.
        errors: Deterministic tuple of actionable validation errors.
        warnings: Deterministic tuple of transitional validation warnings.
    """

    ok: bool
    map_dir: str
    repo_root: str
    files_checked: tuple[str, ...]
    entry_count: int
    internal_write_count: int
    counts_by_kind: dict[str, int]
    counts_by_status: dict[str, int]
    errors: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Convert this report into a JSON-serializable dictionary."""
        return {
            "ok": self.ok,
            "map_dir": self.map_dir,
            "repo_root": self.repo_root,
            "files_checked": list(self.files_checked),
            "entry_count": self.entry_count,
            "internal_write_count": self.internal_write_count,
            "counts_by_kind": dict(self.counts_by_kind),
            "counts_by_status": dict(self.counts_by_status),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "warning_count": len(self.warnings),
        }


def strip_rust_comments_and_strings(text: str) -> str:
    """Replace Rust comments, strings, and char literals with whitespace.

    Args:
        text: Raw Rust source file text.

    Returns:
        Sanitized Rust source preserving line structure.
    """
    return _RUST_STRIP_RE.sub(
        lambda m: "\n" * m.group(0).count("\n") + " ",
        text,
    )


def _is_declared_rust_item(stripped: str, name: str) -> bool:
    esc = re.escape(name)
    if re.search(
        rf"\b(?:fn|struct|enum|trait|const|type|mod)\s+{esc}\b",
        stripped,
    ):
        return True
    if re.search(rf"\bstatic\s+(?:mut\s+)?{esc}\b", stripped):
        return True
    if re.search(rf"\bmacro_rules!\s*{esc}\b", stripped):
        return True
    if re.search(
        rf"\bpub(?:\([^)]*\))?\s+use\b[^;]*\b{esc}\b",
        stripped,
    ):
        return True
    return (
        re.search(
            r"\b(?:unary_method|unary3_method|pown3_method|crlibm_unary)!"
            rf"\s*\(\s*{esc}\s*,",
            stripped,
        )
        is not None
    )


def _rust_symbol_exists(stripped: str, symbol_path: str) -> bool:
    segments = symbol_path.split("::")
    owner = segments[0]
    if len(segments) == 1:
        return _is_declared_rust_item(stripped, owner)
    owner_ok = (
        _is_declared_rust_item(stripped, owner)
        or re.search(
            rf"\bimpl\b[^;{{]*\b{re.escape(owner)}\b",
            stripped,
        )
        is not None
    )
    if not owner_ok:
        return False
    return all(
        re.search(rf"\b{re.escape(seg)}\b", stripped) is not None
        for seg in segments[1:]
    )


def _check_rust_target(
    raw_target: str,
    *,
    origin: str,
    repo_root: pathlib.Path,
    resolved_root: pathlib.Path,
    rust_cache: dict[str, tuple[int, str] | None],
    errors: list[str],
) -> None:
    if not raw_target:
        return
    try:
        parsed = schema.parse_rust_target(raw_target)
    except ValueError:
        return

    rel_path = parsed.path
    if rel_path not in rust_cache:
        candidate = repo_root / rel_path
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if (
            not resolved.is_relative_to(resolved_root)
            or not candidate.is_file()
        ):
            rust_cache[rel_path] = None
        else:
            try:
                raw_text = candidate.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                rust_cache[rel_path] = None
            else:
                line_count = len(raw_text.splitlines())
                stripped = strip_rust_comments_and_strings(raw_text)
                rust_cache[rel_path] = (line_count, stripped)

    cached = rust_cache[rel_path]
    if cached is None:
        errors.append(
            f"{origin}: unresolved rust_target file {rel_path!r} under "
            f"{repo_root}"
        )
        return

    line_count, stripped = cached
    if parsed.line_end is not None and parsed.line_end > line_count:
        errors.append(
            f"{origin}: rust_target line {parsed.line_end} exceeds "
            f"{rel_path} length ({line_count})"
        )
    if parsed.symbol is not None and not _rust_symbol_exists(
        stripped, parsed.symbol
    ):
        errors.append(
            f"{origin}: unresolved Rust symbol {parsed.symbol!r} in {rel_path}"
        )


def _check_mesa_source_file(
    raw_source: str,
    *,
    origin: str,
    mesa_dir: pathlib.Path,
    resolved_mesa: pathlib.Path,
    line_cache: dict[str, int | None],
    errors: list[str],
) -> None:
    try:
        parsed = schema.parse_mesa_source(raw_source)
    except ValueError:
        return

    rel_path = parsed.path
    if rel_path not in line_cache:
        candidate = mesa_dir / rel_path
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if (
            not resolved.is_relative_to(resolved_mesa)
            or not candidate.is_file()
        ):
            line_cache[rel_path] = None
        else:
            text = candidate.read_text(encoding="utf-8", errors="replace")
            line_cache[rel_path] = len(text.splitlines())

    line_count = line_cache[rel_path]
    if line_count is None:
        errors.append(
            f"{origin}: unresolved mesa_source file {rel_path!r} under "
            f"{mesa_dir}"
        )
        return
    if parsed.line_end > line_count:
        errors.append(
            f"{origin}: mesa_source line {parsed.line_end} exceeds "
            f"{rel_path} length ({line_count})"
        )


def load_evidence_allowlist(
    path: pathlib.Path,
) -> tuple[frozenset[str], list[str]]:
    """Load and validate a transitional source-path evidence allowlist.

    Args:
        path: Path to ``migration_map_evidence_allowlist.toml``.

    Returns:
        Tuple ``(fragments, errors)`` with allowed fragment filenames and any
        validation diagnostics encountered.
    """
    errors: list[str] = []
    if not path.is_file():
        return (frozenset(), [f"evidence allowlist is not a file: {path}"])
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return (
            frozenset(),
            [f"{path.name}: failed to read/parse evidence allowlist: {exc}"],
        )

    extra = sorted(set(raw) - _ALLOWLIST_ALLOWED_KEYS)
    if extra:
        errors.append(f"{path.name}: unknown top-level key(s): {extra}")

    ver = raw.get("schema_version")
    if "schema_version" not in raw:
        errors.append(f"{path.name}: missing required 'schema_version'")
    elif type(ver) is not int or ver != schema.SCHEMA_VERSION:
        errors.append(
            f"{path.name}: 'schema_version' must equal "
            f"{schema.SCHEMA_VERSION}, got {ver!r}"
        )

    if "remove_in_issue" in raw:
        rem = raw["remove_in_issue"]
        if not isinstance(rem, str):
            errors.append(f"{path.name}: 'remove_in_issue' must be str")
        else:
            try:
                schema.validate_issue_ref(rem)
            except ValueError as exc:
                errors.append(f"{path.name}: {exc}")

    frags_raw = raw.get("fragments")
    if not isinstance(frags_raw, list) or not all(
        isinstance(item, str) for item in frags_raw
    ):
        errors.append(f"{path.name}: 'fragments' must be a list of strings")
        return (frozenset(), errors)

    allowed: set[str] = set()
    for item in frags_raw:
        if (
            not item.endswith(".toml")
            or "/" in item
            or "\\" in item
            or ".." in item
            or not schema.is_safe_relpath(item)
        ):
            errors.append(
                f"{path.name}: invalid allowlisted fragment filename {item!r}"
            )
            continue
        allowed.add(item)
    return (frozenset(allowed), errors)


def _check_evidence(
    raw_evidence: str,
    *,
    origin: str,
    identity_key: tuple[str, ...] | str,
    allowlisted_fragments: frozenset[str],
    errors: list[str],
    warnings: list[str],
) -> None:
    reason = schema.find_source_path_evidence(raw_evidence)
    if reason is None:
        return
    frag_name = origin.split("#", 1)[0]
    is_seed = identity_key in M0_SEED_IDENTITY_KEYS
    if frag_name in allowlisted_fragments and not is_seed:
        warnings.append(
            f"{origin}: source-path evidence {raw_evidence!r} ({reason}) is "
            "allowlisted transitionally pending V2-M7 (#2004)"
        )
    else:
        errors.append(
            f"{origin}: evidence must be a case, oracle, or test id, never a "
            f"source path: {raw_evidence!r} ({reason})"
        )


def check_migration_map(
    map_dir: pathlib.Path,
    repo_root: pathlib.Path,
    *,
    mesa_dir: pathlib.Path | None = None,
    evidence_allowlist: pathlib.Path | None = None,
) -> ValidationReport:
    """Validate migration-map fragments against schema and repository sources.

    Args:
        map_dir: Directory containing migration-map TOML fragments.
        repo_root: Repository root containing ``crates/*/src/`` Rust sources.
        mesa_dir: Optional MESA 26.4.1 root directory; when provided, every
            ``mesa_source`` file and line range is also verified on disk.
        evidence_allowlist: Optional path to a transitional evidence allowlist
            TOML file. When omitted, ``map_dir.parent /
            migration_map_evidence_allowlist.toml`` is loaded if present.

    Returns:
        :class:`ValidationReport` summarizing pass/fail status, counts, and
        all collected errors and warnings.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if not repo_root.is_dir():
        errors.append(f"repository root is not a directory: {repo_root}")
        return ValidationReport(
            ok=False,
            map_dir=str(map_dir),
            repo_root=str(repo_root),
            files_checked=(),
            entry_count=0,
            internal_write_count=0,
            counts_by_kind={k.value: 0 for k in schema.EntryKind},
            counts_by_status={s.value: 0 for s in schema.MigrationStatus},
            errors=tuple(errors),
            warnings=(),
        )

    if mesa_dir is not None and not mesa_dir.is_dir():
        errors.append(f"MESA directory is not a directory: {mesa_dir}")

    allowlisted_fragments: frozenset[str] = frozenset()
    if evidence_allowlist is not None:
        allowlisted_fragments, al_errors = load_evidence_allowlist(
            evidence_allowlist
        )
        errors.extend(al_errors)
    else:
        candidate = map_dir.parent / DEFAULT_EVIDENCE_ALLOWLIST_NAME
        if candidate.exists():
            allowlisted_fragments, al_errors = load_evidence_allowlist(
                candidate
            )
            errors.extend(al_errors)

    loaded, load_errors = store.collect_map_state(map_dir)
    errors.extend(load_errors)

    resolved_root = repo_root.resolve()
    rust_cache: dict[str, tuple[int, str] | None] = {}
    mesa_cache: dict[str, int | None] = {}
    resolved_mesa = mesa_dir.resolve() if mesa_dir is not None else None

    for entry in loaded.entries:
        origin = loaded.entry_origins[entry.identity_key]
        _check_rust_target(
            entry.rust_target,
            origin=origin,
            repo_root=repo_root,
            resolved_root=resolved_root,
            rust_cache=rust_cache,
            errors=errors,
        )
        _check_evidence(
            entry.evidence,
            origin=origin,
            identity_key=entry.identity_key,
            allowlisted_fragments=allowlisted_fragments,
            errors=errors,
            warnings=warnings,
        )
        if mesa_dir is not None and resolved_mesa is not None:
            _check_mesa_source_file(
                entry.mesa_source,
                origin=origin,
                mesa_dir=mesa_dir,
                resolved_mesa=resolved_mesa,
                line_cache=mesa_cache,
                errors=errors,
            )

    for iw in loaded.internal_writes:
        origin = loaded.internal_write_origins[iw.identity_key]
        _check_rust_target(
            iw.rust_target,
            origin=origin,
            repo_root=repo_root,
            resolved_root=resolved_root,
            rust_cache=rust_cache,
            errors=errors,
        )
        _check_evidence(
            iw.evidence,
            origin=origin,
            identity_key=iw.identity_key,
            allowlisted_fragments=allowlisted_fragments,
            errors=errors,
            warnings=warnings,
        )
        if mesa_dir is not None and resolved_mesa is not None:
            _check_mesa_source_file(
                iw.mesa_source,
                origin=origin,
                mesa_dir=mesa_dir,
                resolved_mesa=resolved_mesa,
                line_cache=mesa_cache,
                errors=errors,
            )

    return ValidationReport(
        ok=(len(errors) == 0),
        map_dir=str(map_dir),
        repo_root=str(repo_root),
        files_checked=loaded.files,
        entry_count=len(loaded.entries),
        internal_write_count=len(loaded.internal_writes),
        counts_by_kind=loaded.kind_counts(),
        counts_by_status=loaded.status_counts(),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
