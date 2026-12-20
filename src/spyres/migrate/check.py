# SPDX-License-Identifier: GPL-3.0-or-later
"""Fail-closed repository validator for ``benchmarks/migration_map/``."""

from __future__ import annotations

import dataclasses
import pathlib
import re
import tomllib
from collections.abc import Mapping

from spyres.migrate import schema, store

DEFAULT_EVIDENCE_ALLOWLIST_NAME: str = "migration_map_evidence_allowlist.toml"
DEFAULT_CASE_MANIFEST_RELPATH: pathlib.Path = (
    pathlib.Path("benchmarks") / "history_harness" / "case_manifest.toml"
)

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
    {
        "schema_version",
        "remove_in_issue",
        "max_warnings",
        "fragment_max_warnings",
    }
)

_RUST_KEYWORDS: frozenset[str] = frozenset(
    {
        "as",
        "async",
        "await",
        "break",
        "const",
        "continue",
        "crate",
        "dyn",
        "else",
        "enum",
        "extern",
        "false",
        "fn",
        "for",
        "if",
        "impl",
        "in",
        "let",
        "loop",
        "match",
        "mod",
        "move",
        "mut",
        "pub",
        "ref",
        "return",
        "self",
        "Self",
        "static",
        "struct",
        "super",
        "trait",
        "true",
        "type",
        "unsafe",
        "use",
        "where",
        "while",
    }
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


@dataclasses.dataclass(frozen=True, slots=True)
class EvidenceAllowlist:
    """Transitional source-path evidence allowlist with monotonic ceilings.

    Attributes:
        max_warnings: Maximum total allowlisted source-path warnings allowed.
        fragment_max_warnings: Per-fragment warning ceiling keyed by filename.
        remove_in_issue: Tracker issue responsible for deleting this allowlist.
    """

    max_warnings: int
    fragment_max_warnings: Mapping[str, int]
    remove_in_issue: str = ""

    @property
    def fragments(self) -> frozenset[str]:
        """Return the set of allowlisted fragment filenames."""
        return frozenset(self.fragment_max_warnings)


def _extract_brace_body(text: str, open_brace_idx: int) -> str | None:
    depth = 0
    for i in range(open_brace_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i]
    return None


def _top_level_body_text(body: str) -> str:
    out: list[str] = []
    depth = 0
    for ch in body:
        if ch == "{":
            depth += 1
            out.append(" ")
        elif ch == "}":
            if depth > 0:
                depth -= 1
            out.append(" ")
        elif depth == 0:
            out.append(ch)
        else:
            out.append("\n" if ch == "\n" else " ")
    return "".join(out)


def _strip_angle_brackets(header: str) -> str:
    out: list[str] = []
    depth = 0
    for ch in header:
        if ch == "<":
            depth += 1
            out.append(" ")
        elif ch == ">":
            if depth > 0:
                depth -= 1
            out.append(" ")
        elif depth == 0:
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


def _find_owner_blocks(stripped: str, owner: str) -> list[tuple[str, str]]:
    esc = re.escape(owner)
    blocks: list[tuple[str, str]] = []
    for match in re.finditer(rf"\b(struct|trait|enum|mod)\s+{esc}\b", stripped):
        kind = match.group(1)
        pos = match.end()
        brace = stripped.find("{", pos)
        semi = stripped.find(";", pos)
        if brace != -1 and (semi == -1 or brace < semi):
            body = _extract_brace_body(stripped, brace)
            if body is not None:
                blocks.append((kind, body))
    for match in re.finditer(r"\bimpl\b", stripped):
        pos = match.end()
        brace = stripped.find("{", pos)
        semi = stripped.find(";", pos)
        if brace == -1 or (semi != -1 and semi < brace):
            continue
        header = stripped[pos:brace]
        where_match = re.search(r"\bwhere\b", header)
        if where_match is not None:
            header = header[: where_match.start()]
        for_match = re.search(r"\bfor\b", header)
        target_part = header[for_match.end() :] if for_match else header
        no_gen = _strip_angle_brackets(target_part)
        if re.search(rf"\b{esc}\b", no_gen) is not None:
            body = _extract_brace_body(stripped, brace)
            if body is not None:
                blocks.append(("impl", body))
    return blocks


def _member_in_block(kind: str, body: str, member: str) -> bool:
    if member in _RUST_KEYWORDS:
        return False
    esc = re.escape(member)
    top = _top_level_body_text(body)
    if kind == "struct":
        pattern = (
            rf"(?:^|[,\n;{{])\s*(?:#\[[^\]]*\]\s*)*"
            rf"(?:pub(?:\([^)]*\))?\s+)?{esc}\s*:(?!:)"
        )
        return re.search(pattern, top) is not None
    if kind in {"impl", "trait"}:
        if re.search(rf"\bfn\s+{esc}\b", top) is not None:
            return True
        return re.search(rf"\b(?:const|type)\s+{esc}\b", top) is not None
    if kind == "enum":
        pattern = rf"(?:^|[,\n])\s*(?:#\[[^\]]*\]\s*)*{esc}\b"
        return re.search(pattern, top) is not None
    if kind == "mod":
        return _is_declared_rust_item(body, member)
    return False


def _rust_symbol_exists(stripped: str, symbol_path: str) -> bool:
    segments = symbol_path.split("::")
    if any(seg in _RUST_KEYWORDS for seg in segments):
        return False
    owner = segments[0]
    if len(segments) == 1:
        return _is_declared_rust_item(stripped, owner)
    blocks = _find_owner_blocks(stripped, owner)
    if not blocks:
        return False
    if len(segments) == 2:
        member = segments[1]
        return any(_member_in_block(k, b, member) for k, b in blocks)
    rest = "::".join(segments[1:])
    return any(k == "mod" and _rust_symbol_exists(b, rest) for k, b in blocks)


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


def load_case_manifest_ids(
    repo_root: pathlib.Path,
) -> tuple[frozenset[str] | None, list[str]]:
    """Load ``<suite>/<case>`` identifiers from ``case_manifest.toml``.

    Args:
        repo_root: Repository root containing
            ``benchmarks/history_harness/case_manifest.toml``.

    Returns:
        Tuple ``(case_ids, errors)``. ``case_ids`` is ``None`` if the manifest
        file is absent under ``repo_root``.
    """
    manifest_path = repo_root / DEFAULT_CASE_MANIFEST_RELPATH
    if not manifest_path.exists():
        return (None, [])
    if not manifest_path.is_file():
        return (
            None,
            [f"case manifest path is not a regular file: {manifest_path}"],
        )
    try:
        raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return (
            None,
            [f"{manifest_path.name}: failed to read/parse manifest: {exc}"],
        )
    cases_raw = raw.get("cases")
    if not isinstance(cases_raw, list):
        return (None, [f"{manifest_path.name}: 'cases' must be a list"])
    ids: set[str] = set()
    errors: list[str] = []
    for idx, entry in enumerate(cases_raw):
        if not isinstance(entry, Mapping):
            errors.append(f"{manifest_path.name}#cases[{idx}]: must be a table")
            continue
        suite = entry.get("suite")
        case = entry.get("case")
        if (
            not isinstance(suite, str)
            or not isinstance(case, str)
            or not suite
            or not case
        ):
            errors.append(
                f"{manifest_path.name}#cases[{idx}]: 'suite' and 'case' must "
                "be non-empty strings"
            )
            continue
        ids.add(f"{suite}/{case}")
    return (frozenset(ids), errors)


def load_evidence_allowlist(
    path: pathlib.Path,
) -> tuple[EvidenceAllowlist | None, list[str]]:
    """Load and validate a transitional source-path evidence allowlist.

    Args:
        path: Path to ``migration_map_evidence_allowlist.toml``.

    Returns:
        Tuple ``(allowlist, errors)`` with parsed ceilings and any validation
        diagnostics encountered.
    """
    errors: list[str] = []
    if not path.is_file():
        return (None, [f"evidence allowlist is not a file: {path}"])
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return (
            None,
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

    remove_in_issue = ""
    if "remove_in_issue" in raw:
        rem = raw["remove_in_issue"]
        if not isinstance(rem, str):
            errors.append(f"{path.name}: 'remove_in_issue' must be str")
        else:
            try:
                remove_in_issue = schema.validate_issue_ref(rem)
            except ValueError as exc:
                errors.append(f"{path.name}: {exc}")

    max_warnings_raw = raw.get("max_warnings")
    max_warnings: int | None = None
    if "max_warnings" not in raw:
        errors.append(f"{path.name}: missing required 'max_warnings'")
    elif type(max_warnings_raw) is not int or max_warnings_raw < 0:
        errors.append(
            f"{path.name}: 'max_warnings' must be a non-negative integer"
        )
    else:
        max_warnings = max_warnings_raw

    frag_caps_raw = raw.get("fragment_max_warnings")
    frag_caps: dict[str, int] = {}
    if "fragment_max_warnings" not in raw:
        errors.append(f"{path.name}: missing required 'fragment_max_warnings'")
    elif not isinstance(frag_caps_raw, Mapping):
        errors.append(
            f"{path.name}: 'fragment_max_warnings' must be a TOML table"
        )
    else:
        for item, cap in frag_caps_raw.items():
            if (
                not isinstance(item, str)
                or not item.endswith(".toml")
                or "/" in item
                or "\\" in item
                or ".." in item
                or not schema.is_safe_relpath(item)
            ):
                errors.append(
                    f"{path.name}: invalid allowlisted fragment filename "
                    f"{item!r}"
                )
                continue
            if type(cap) is not int or cap < 0:
                errors.append(
                    f"{path.name}: ceiling for {item!r} must be a non-negative "
                    "integer"
                )
                continue
            frag_caps[item] = cap

    if max_warnings is not None and isinstance(frag_caps_raw, Mapping):
        frag_sum = sum(frag_caps.values())
        if max_warnings > frag_sum:
            errors.append(
                f"{path.name}: 'max_warnings' ({max_warnings}) exceeds sum of "
                f"fragment ceilings ({frag_sum})"
            )

    if max_warnings is None or not isinstance(frag_caps_raw, Mapping):
        return (None, errors)
    return (
        EvidenceAllowlist(
            max_warnings=max_warnings,
            fragment_max_warnings=frag_caps,
            remove_in_issue=remove_in_issue,
        ),
        errors,
    )


def check_allowlist_ratchet(
    base: EvidenceAllowlist | None,
    current: EvidenceAllowlist | None,
) -> list[str]:
    """Ensure transitional allowlist warning ceilings never increase.

    Introducing the initial allowlist (``base is None``) or deleting it
    (``current is None``) is allowed.

    Args:
        base: Baseline allowlist from the base revision, if present.
        current: Candidate allowlist from the working tree, if present.

    Returns:
        List of violation messages (empty when monotonic).
    """
    if base is None or current is None:
        return []
    errors: list[str] = []
    if current.max_warnings > base.max_warnings:
        errors.append(
            f"allowlist max_warnings increased from {base.max_warnings} to "
            f"{current.max_warnings}; warning ceiling may only go down"
        )
    for frag, cap in sorted(current.fragment_max_warnings.items()):
        if frag not in base.fragment_max_warnings:
            errors.append(
                f"new allowlisted fragment {frag!r} added; allowlist may only "
                "shrink"
            )
        elif cap > base.fragment_max_warnings[frag]:
            base_cap = base.fragment_max_warnings[frag]
            errors.append(
                f"allowlist ceiling for {frag!r} increased from {base_cap} to "
                f"{cap}; warning ceiling may only go down"
            )
    return errors


def _check_evidence(
    raw_evidence: str,
    *,
    origin: str,
    identity_key: tuple[str, ...] | str,
    valid_cases: frozenset[str] | None,
    allowlisted_fragments: frozenset[str],
    errors: list[str],
    warnings: list[str],
    warnings_by_fragment: dict[str, int],
) -> None:
    reason = schema.find_source_path_evidence(
        raw_evidence,
        valid_cases=valid_cases,
    )
    if reason is None:
        return
    frag_name = origin.split("#", 1)[0]
    is_seed = identity_key in M0_SEED_IDENTITY_KEYS
    if frag_name in allowlisted_fragments and not is_seed:
        warnings.append(
            f"{origin}: source-path evidence {raw_evidence!r} ({reason}) is "
            "allowlisted transitionally pending V2-M7 (#2004)"
        )
        warnings_by_fragment[frag_name] = (
            warnings_by_fragment.get(frag_name, 0) + 1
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
            ``mesa_source`` file and line range is also checked on disk.
        evidence_allowlist: Optional path to a transitional evidence allowlist
            TOML file. When omitted, ``map_dir.parent /
            migration_map_evidence_allowlist.toml`` is loaded if present.

    Returns:
        :class:`ValidationReport` summarizing pass/fail status, counts, and
        all collected errors and warnings.
    """
    errors: list[str] = []
    warnings: list[str] = []
    warnings_by_fragment: dict[str, int] = {}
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

    valid_cases, manifest_errors = load_case_manifest_ids(repo_root)
    errors.extend(manifest_errors)

    allowlist: EvidenceAllowlist | None = None
    allowlist_name = DEFAULT_EVIDENCE_ALLOWLIST_NAME
    if evidence_allowlist is not None:
        allowlist_name = evidence_allowlist.name
        allowlist, al_errors = load_evidence_allowlist(evidence_allowlist)
        errors.extend(al_errors)
    else:
        candidate = map_dir.parent / DEFAULT_EVIDENCE_ALLOWLIST_NAME
        if candidate.exists():
            allowlist_name = candidate.name
            allowlist, al_errors = load_evidence_allowlist(candidate)
            errors.extend(al_errors)
    allowlisted_fragments: frozenset[str] = (
        allowlist.fragments if allowlist is not None else frozenset()
    )

    loaded, load_errors = store.collect_map_state(map_dir)
    errors.extend(load_errors)

    resolved_root = repo_root.resolve()
    rust_cache: dict[str, tuple[int, str] | None] = {}
    mesa_cache: dict[str, int | None] = {}
    resolved_mesa = mesa_dir.resolve() if mesa_dir is not None else None

    for idx, entry in enumerate(loaded.entries):
        origin = (
            loaded.entry_origin_list[idx]
            if idx < len(loaded.entry_origin_list)
            else loaded.entry_origins[entry.identity_key]
        )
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
            valid_cases=valid_cases,
            allowlisted_fragments=allowlisted_fragments,
            errors=errors,
            warnings=warnings,
            warnings_by_fragment=warnings_by_fragment,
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

    for idx, iw in enumerate(loaded.internal_writes):
        origin = (
            loaded.internal_write_origin_list[idx]
            if idx < len(loaded.internal_write_origin_list)
            else loaded.internal_write_origins[iw.identity_key]
        )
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
            valid_cases=valid_cases,
            allowlisted_fragments=allowlisted_fragments,
            errors=errors,
            warnings=warnings,
            warnings_by_fragment=warnings_by_fragment,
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

    if allowlist is not None:
        if len(warnings) > allowlist.max_warnings:
            errors.append(
                f"allowlisted source-path evidence warnings ({len(warnings)}) "
                f"exceed committed ceiling ({allowlist.max_warnings}) in "
                f"{allowlist_name}"
            )
        for frag, count in sorted(warnings_by_fragment.items()):
            cap = allowlist.fragment_max_warnings[frag]
            if count > cap:
                errors.append(
                    f"{frag}: allowlisted source-path evidence warnings "
                    f"({count}) exceed committed fragment ceiling ({cap})"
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
