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
_GYRE_SOURCES_TSV_RELPATH: pathlib.Path = (
    pathlib.Path("crates")
    / "spyres-gyre"
    / "tests"
    / "data"
    / "gyre_8_1"
    / "SOURCES.tsv"
)
_PORT_MANIFEST_DIR_RELPATH: pathlib.Path = (
    pathlib.Path("benchmarks") / "dashboard" / "port_manifest"
)
_PORT_MANIFEST_FILE_RELPATH: pathlib.Path = (
    pathlib.Path("benchmarks") / "dashboard" / "port_manifest.toml"
)
_BUNDLE_EXCLUDED_SUFFIXES: frozenset[str] = frozenset({".F90", ".fypp", ".fpp"})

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
        "fragments",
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
        warnings_by_fragment: Per-fragment allowlisted warning counts keyed by
            fragment filename.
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
    routine_table_count: int = 0
    routine_override_count: int = 0
    deferred_issue_count: int = 0
    github_snapshot: str = ""
    warnings: tuple[str, ...] = ()
    warnings_by_fragment: dict[str, int] = dataclasses.field(
        default_factory=dict
    )

    def to_dict(self) -> dict[str, object]:
        """Convert this report into a JSON-serializable dictionary."""
        return {
            "ok": self.ok,
            "map_dir": self.map_dir,
            "repo_root": self.repo_root,
            "files_checked": list(self.files_checked),
            "entry_count": self.entry_count,
            "internal_write_count": self.internal_write_count,
            "routine_table_count": self.routine_table_count,
            "routine_override_count": self.routine_override_count,
            "deferred_issue_count": self.deferred_issue_count,
            "github_snapshot": self.github_snapshot,
            "counts_by_kind": dict(self.counts_by_kind),
            "counts_by_status": dict(self.counts_by_status),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "warning_count": len(self.warnings),
            "warnings_by_fragment": dict(
                sorted(self.warnings_by_fragment.items())
            ),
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
    """Transitional evidence allowlist with per-fragment ceilings.

    Attributes:
        fragments: Set of allowlisted fragment filenames.
        fragment_max_warnings: Exact warning ceiling keyed by fragment
            filename (absent until the owning Wave 1 PR records it).
        remove_in_issue: Tracker issue responsible for deleting this allowlist.
    """

    fragments: frozenset[str]
    fragment_max_warnings: Mapping[str, int]
    remove_in_issue: str = ""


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
    for sym_path in parsed.symbols:
        if not _rust_symbol_exists(stripped, sym_path):
            errors.append(
                f"{origin}: unresolved Rust symbol {sym_path!r} in {rel_path}"
            )


def _is_bundle_omitted_mesa_path(
    rel_path: str,
    mesa_dir: pathlib.Path,
) -> bool:
    """Return True when ``rel_path`` is omitted by the CI test-inputs tree."""
    if rel_path.startswith("gyre/gyre/") and (
        (mesa_dir / "SHA256SUMS.tsv").is_file()
        or (mesa_dir / "gyre" / "gyre-8.1.tar.gz").is_file()
    ):
        return True
    return (
        pathlib.Path(rel_path).suffix in _BUNDLE_EXCLUDED_SUFFIXES
        and (mesa_dir / "SHA256SUMS.tsv").is_file()
    )


def _load_bundled_mesa_line_counts(repo_root: pathlib.Path) -> dict[str, int]:
    """Load committed line counts for sources omitted from CI test inputs."""
    counts: dict[str, int] = {}
    gyre_tsv = repo_root / _GYRE_SOURCES_TSV_RELPATH
    if gyre_tsv.is_file():
        for raw_line in gyre_tsv.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            try:
                line_count = int(parts[1])
            except ValueError:
                continue
            if line_count > 0:
                counts[f"gyre/gyre/{parts[0]}"] = line_count

    pm_dir = repo_root / _PORT_MANIFEST_DIR_RELPATH
    pm_files: list[pathlib.Path]
    if pm_dir.is_dir():
        pm_files = [
            path
            for path in sorted(pm_dir.glob("*.toml"))
            if not path.name.startswith("_")
        ]
    else:
        pm_single = repo_root / _PORT_MANIFEST_FILE_RELPATH
        pm_files = [pm_single] if pm_single.is_file() else []

    for pm_path in pm_files:
        try:
            raw = tomllib.loads(pm_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            continue
        files = raw.get("files", ())
        if not isinstance(files, list):
            continue
        for entry in files:
            if not isinstance(entry, dict):
                continue
            up = entry.get("upstream_path")
            n_lines = entry.get("upstream_lines")
            if (
                isinstance(up, str)
                and type(n_lines) is int
                and n_lines > 0
                and (
                    up.startswith("gyre/gyre/")
                    or pathlib.Path(up).suffix in _BUNDLE_EXCLUDED_SUFFIXES
                )
                and up not in counts
            ):
                counts[up] = n_lines
    return counts


def _check_mesa_source_file(
    raw_source: str,
    *,
    origin: str,
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
    resolved_mesa: pathlib.Path,
    line_cache: dict[str, int | None],
    manifest_lines_cache: list[dict[str, int] | None],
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
        if not resolved.is_relative_to(resolved_mesa):
            line_cache[rel_path] = None
        elif candidate.is_file():
            text = candidate.read_text(encoding="utf-8", errors="replace")
            line_cache[rel_path] = len(text.splitlines())
        elif _is_bundle_omitted_mesa_path(rel_path, mesa_dir):
            manifest_lines = manifest_lines_cache[0]
            if manifest_lines is None:
                manifest_lines = _load_bundled_mesa_line_counts(repo_root)
                manifest_lines_cache[0] = manifest_lines
            line_cache[rel_path] = manifest_lines.get(rel_path)
        else:
            line_cache[rel_path] = None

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
        Tuple ``(case_ids, errors)``. Returns ``(None, [error])`` if the
        manifest file is absent, unreadable, or invalid.
    """
    manifest_path = repo_root / DEFAULT_CASE_MANIFEST_RELPATH
    if not manifest_path.exists():
        return (None, [f"missing required case manifest: {manifest_path}"])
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


def _is_valid_allowlist_fragment_name(name: object) -> bool:
    return (
        isinstance(name, str)
        and name.endswith(".toml")
        and "/" not in name
        and "\\" not in name
        and ".." not in name
        and schema.is_safe_relpath(name)
    )


def parse_evidence_allowlist_text(
    text: str,
    *,
    origin: str,
) -> tuple[EvidenceAllowlist | None, list[str]]:
    """Parse and validate transitional evidence allowlist TOML text.

    Args:
        text: Raw TOML content of ``migration_map_evidence_allowlist.toml``.
        origin: Diagnostic prefix (typically the filename).

    Returns:
        Tuple ``(allowlist, errors)`` with parsed fragment list, per-fragment
        ceilings, and any validation diagnostics encountered.
    """
    errors: list[str] = []
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return (
            None,
            [f"{origin}: failed to read/parse evidence allowlist: {exc}"],
        )

    extra = sorted(set(raw) - _ALLOWLIST_ALLOWED_KEYS)
    if extra:
        errors.append(f"{origin}: unknown top-level key(s): {extra}")

    ver = raw.get("schema_version")
    if "schema_version" not in raw:
        errors.append(f"{origin}: missing required 'schema_version'")
    elif type(ver) is not int or ver != schema.SCHEMA_VERSION:
        errors.append(
            f"{origin}: 'schema_version' must equal "
            f"{schema.SCHEMA_VERSION}, got {ver!r}"
        )

    remove_in_issue = ""
    if "remove_in_issue" in raw:
        rem = raw["remove_in_issue"]
        if not isinstance(rem, str):
            errors.append(f"{origin}: 'remove_in_issue' must be str")
        else:
            try:
                remove_in_issue = schema.validate_issue_ref(rem)
            except ValueError as exc:
                errors.append(f"{origin}: {exc}")

    frags_raw = raw.get("fragments")
    seen_frags: set[str] = set()
    frags_is_list = isinstance(frags_raw, list)
    if "fragments" not in raw:
        errors.append(f"{origin}: missing required 'fragments'")
    elif not isinstance(frags_raw, list):
        errors.append(f"{origin}: 'fragments' must be a list of filenames")
    else:
        for item in frags_raw:
            if not _is_valid_allowlist_fragment_name(item):
                errors.append(
                    f"{origin}: invalid allowlisted fragment filename {item!r}"
                )
                continue
            assert isinstance(item, str)
            if item in seen_frags:
                errors.append(
                    f"{origin}: duplicate allowlisted fragment {item!r}"
                )
                continue
            seen_frags.add(item)

    frag_caps_raw = raw.get("fragment_max_warnings")
    frag_caps: dict[str, int] = {}
    caps_is_mapping = isinstance(frag_caps_raw, Mapping)
    if "fragment_max_warnings" not in raw:
        errors.append(f"{origin}: missing required 'fragment_max_warnings'")
    elif not isinstance(frag_caps_raw, Mapping):
        errors.append(f"{origin}: 'fragment_max_warnings' must be a TOML table")
    else:
        for item, cap in frag_caps_raw.items():
            if not _is_valid_allowlist_fragment_name(item):
                errors.append(
                    f"{origin}: invalid allowlisted fragment filename {item!r}"
                )
                continue
            assert isinstance(item, str)
            if frags_is_list and item not in seen_frags:
                errors.append(
                    f"{origin}: ceiling declared for unlisted fragment {item!r}"
                )
                continue
            if type(cap) is not int or cap < 0:
                errors.append(
                    f"{origin}: ceiling for {item!r} must be a non-negative "
                    "integer"
                )
                continue
            frag_caps[item] = cap

    if not frags_is_list or not caps_is_mapping:
        return (None, errors)
    return (
        EvidenceAllowlist(
            fragments=frozenset(seen_frags),
            fragment_max_warnings=frag_caps,
            remove_in_issue=remove_in_issue,
        ),
        errors,
    )


def load_evidence_allowlist(
    path: pathlib.Path,
) -> tuple[EvidenceAllowlist | None, list[str]]:
    """Load and validate a transitional evidence allowlist file.

    Args:
        path: Path to ``migration_map_evidence_allowlist.toml``.

    Returns:
        Tuple ``(allowlist, errors)`` with parsed fragment list, per-fragment
        ceilings, and any validation diagnostics encountered.
    """
    if not path.is_file():
        return (None, [f"evidence allowlist is not a file: {path}"])
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return (
            None,
            [f"{path.name}: failed to read/parse evidence allowlist: {exc}"],
        )
    return parse_evidence_allowlist_text(text, origin=path.name)


def check_allowlist_ratchet(
    base: EvidenceAllowlist | None,
    current: EvidenceAllowlist | None,
) -> list[str]:
    """Ensure transitional allowlist fragment ceilings never increase.

    Deleting the allowlist (``current is None``) is allowed. When ``base`` is
    ``None`` it is treated as an empty allowlist (never skipped). A ceiling
    absent in ``base`` may be added once for an allowlisted fragment; once
    present it may only be lowered (or dropped together with the fragment from
    ``fragments``).

    Args:
        base: Baseline allowlist from the base revision, if present.
        current: Candidate allowlist from the working tree, if present.

    Returns:
        List of violation messages (empty when monotonic).
    """
    if current is None:
        return []
    effective_base = (
        base
        if base is not None
        else EvidenceAllowlist(fragments=frozenset(), fragment_max_warnings={})
    )
    errors: list[str] = []
    if effective_base.fragments:
        for frag in sorted(current.fragments - effective_base.fragments):
            errors.append(
                f"new allowlisted fragment {frag!r} added; allowlist may only "
                "shrink"
            )
    for frag, cap in sorted(current.fragment_max_warnings.items()):
        if frag not in current.fragments:
            errors.append(
                f"ceiling declared for non-allowlisted fragment {frag!r}"
            )
        elif frag in effective_base.fragment_max_warnings:
            base_cap = effective_base.fragment_max_warnings[frag]
            if cap > base_cap:
                errors.append(
                    f"allowlist ceiling for {frag!r} increased from {base_cap} "
                    f"to {cap}; warning ceiling may only go down"
                )
    for frag in sorted(effective_base.fragment_max_warnings):
        if (
            frag in current.fragments
            and frag not in current.fragment_max_warnings
        ):
            base_cap = effective_base.fragment_max_warnings[frag]
            errors.append(
                f"allowlist ceiling for {frag!r} (was {base_cap}) was removed "
                f"while fragment remains in 'fragments'; lower it to 0 or "
                f"remove {frag!r} from 'fragments'"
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
            f"{origin}: non-conforming evidence {raw_evidence!r} ({reason}) is "
            "allowlisted transitionally pending V2-M7 (#2004)"
        )
        warnings_by_fragment[frag_name] = (
            warnings_by_fragment.get(frag_name, 0) + 1
        )
    else:
        errors.append(
            f"{origin}: evidence must be a case, oracle, or test id, never a "
            f"source path or free text: {raw_evidence!r} ({reason})"
        )


def check_migration_map(
    map_dir: pathlib.Path,
    repo_root: pathlib.Path,
    *,
    mesa_dir: pathlib.Path | None = None,
    include_routines: bool = True,
    github_snapshot: pathlib.Path | None = None,
    evidence_allowlist: pathlib.Path | None = None,
) -> ValidationReport:
    """Validate migration-map fragments against schema and repository sources.

    Args:
        map_dir: Directory containing migration-map TOML fragments.
        repo_root: Repository root containing ``crates/*/src/`` Rust sources.
        mesa_dir: Optional MESA 26.4.1 root directory; when provided, every
            ``mesa_source`` file and line range is also checked on disk.
        include_routines: When ``True`` (default), include ``routine_table``
            entries built from ``benchmarks/dashboard/``.
        github_snapshot: Optional path to an offline GitHub snapshot JSON file
            (defaults to ``benchmarks/dashboard/github_snapshot.json``).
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
            github_snapshot=(
                str(github_snapshot) if github_snapshot is not None else ""
            ),
            warnings=(),
            warnings_by_fragment={},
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

    loaded, load_errors = store.collect_map_state(
        map_dir,
        repo_root=repo_root,
        include_routines=include_routines,
        github_snapshot=github_snapshot,
    )
    errors.extend(load_errors)

    resolved_root = repo_root.resolve()
    rust_cache: dict[str, tuple[int, str] | None] = {}
    mesa_cache: dict[str, int | None] = {}
    manifest_lines_cache: list[dict[str, int] | None] = [None]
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
                repo_root=repo_root,
                mesa_dir=mesa_dir,
                resolved_mesa=resolved_mesa,
                line_cache=mesa_cache,
                manifest_lines_cache=manifest_lines_cache,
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
                repo_root=repo_root,
                mesa_dir=mesa_dir,
                resolved_mesa=resolved_mesa,
                line_cache=mesa_cache,
                manifest_lines_cache=manifest_lines_cache,
                errors=errors,
            )

    if allowlist is not None:
        checked_frags = sorted(
            set(warnings_by_fragment) | set(allowlist.fragment_max_warnings)
        )
        for frag in checked_frags:
            actual = warnings_by_fragment.get(frag, 0)
            if frag not in allowlist.fragment_max_warnings:
                if actual > 0:
                    errors.append(
                        f"{frag}: {actual} allowlisted evidence warning(s) "
                        f"have no committed ceiling in {allowlist_name}; "
                        f"add {frag!r} = {actual} under "
                        "[fragment_max_warnings] (generate with "
                        "'spyres map check --warning-counts')"
                    )
                continue
            cap = allowlist.fragment_max_warnings[frag]
            if actual > cap:
                errors.append(
                    f"{frag}: allowlisted evidence warnings ({actual}) "
                    f"exceed committed ceiling ({cap}) in {allowlist_name}"
                )
            elif actual < cap:
                errors.append(
                    f"{frag}: allowlisted evidence warnings ({actual}) are "
                    f"below committed ceiling ({cap}) in {allowlist_name}; "
                    f"lower ceiling to {actual}"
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
        routine_table_count=loaded.routine_table_count,
        routine_override_count=loaded.routine_override_count,
        deferred_issue_count=loaded.deferred_issue_count,
        github_snapshot=loaded.github_snapshot,
        warnings=tuple(warnings),
        warnings_by_fragment=dict(sorted(warnings_by_fragment.items())),
    )
