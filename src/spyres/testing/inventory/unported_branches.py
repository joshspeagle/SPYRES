# SPDX-License-Identifier: GPL-3.0-or-later
"""Token-aware Rust unported-branch inventory scanner and CI gate.

Scans ``crates/*/src/**/*.rs`` with lexical comment/string separation,
backslash-continuation joining, ``concat!()`` folding, and recursive
``#[cfg(test)]`` exclusion, then cross-references matched sites against
``port_manifest`` / ``routine_table``, declared exceptions in
``benchmarks/dashboard/unported_branches_declarations.toml``, and offline
issue states in ``benchmarks/dashboard/github_snapshot.json``.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import tomllib
from collections.abc import Sequence
from typing import Any

from spyres.testing.harness import gap_markers
from spyres.testing.inventory import (
    port_manifest,
    routine_gate,
    routine_inventory,
    routine_table,
)

DECLARATIONS_RELPATH = pathlib.Path(
    "benchmarks/dashboard/unported_branches_declarations.toml"
)
LEDGER_TOML_RELPATH = pathlib.Path(
    "benchmarks/dashboard/unported_branches.toml"
)
AUDIT_MD_RELPATH = pathlib.Path("notes/audit/unported_branches.md")

VALID_CLASSIFICATIONS = frozenset(
    {
        "unported_branch",
        "declared_unsupported",
        "deferred_scope",
        "api_subset",
        "upstream_faithful",
        "stale_scaffolding",
        "resolved",
    }
)
ISSUE_REQUIRED_CLASSIFICATIONS = frozenset(
    {
        "unported_branch",
        "declared_unsupported",
        "deferred_scope",
    }
)
CLOSED_ALLOWED_CLASSIFICATIONS = frozenset(
    {
        "upstream_faithful",
        "resolved",
    }
)
VALID_MANIFEST_POLICIES = frozenset(
    {
        "allow_full",
        "must_mark_partial",
        "not_applicable",
    }
)
FULL_SAFE_CLASSIFICATIONS = frozenset(
    {
        "upstream_faithful",
        "api_subset",
        "stale_scaffolding",
    }
)
EVIDENCE_REQUIRED_CLASSIFICATIONS = FULL_SAFE_CLASSIFICATIONS

_TIER1_CODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("macro:unimplemented!", re.compile(r"\bunimplemented!\s*\(")),
    ("macro:todo!", re.compile(r"\btodo!\s*\(")),
    ("ident:UnportedPath", re.compile(r"\bUnportedPath\b")),
    (
        "variant:Unported",
        re.compile(r"\b(?:GyreError|GyreDataError|Self)::Unported\b"),
    ),
    (
        "variant:GyreNumError",
        re.compile(
            r"\bGyreNumError::(?:MatmulLibraryPath|UnverifiedPowiChain)\b"
        ),
    ),
    (
        "variant:AdiplsError::UnsupportedControl",
        re.compile(r"\bAdiplsError::UnsupportedControl\b"),
    ),
    (
        "ident:op_mono_not_ported",
        re.compile(r"\b(?:OP_MONO_NOT_PORTED|calc_g_rad_not_ported)\b"),
    ),
    ("call:not_ported", re.compile(r"(?<!fn\s)\bnot_ported\s*\(")),
)

_TIER1_STRING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "str:not_ported",
        re.compile(r"\bnot(?:[_\s-]+yet)?[_\s-]+ported\b", re.IGNORECASE),
    ),
    ("str:unported", re.compile(r"\bunported\b", re.IGNORECASE)),
    (
        "str:not_implemented",
        re.compile(r"\bnot(?:[_\s-]+yet)?[_\s-]+implemented\b", re.IGNORECASE),
    ),
    ("str:unimplemented", re.compile(r"\bunimplemented\b", re.IGNORECASE)),
    (
        "str:does_not_support",
        re.compile(r"\b(?:does|do)\s+not\s+support\b", re.IGNORECASE),
    ),
    (
        "str:not_supported",
        re.compile(r"\bnot(?:\s+yet)?\s+supported\b", re.IGNORECASE),
    ),
    ("str:supported_only", re.compile(r"\bsupported\s+only\b", re.IGNORECASE)),
)

_TIER2_CODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "variant:PulseWriteError::Unsupported",
        re.compile(r"\bPulseWriteError::Unsupported\b"),
    ),
    (
        "variant:Hdf5Error::Unsupported",
        re.compile(r"\bHdf5Error::Unsupported\b"),
    ),
    (
        "ident:CONTROLS_SUPPORTED_ONLY_FALSE",
        re.compile(r"\bCONTROLS_SUPPORTED_ONLY_FALSE\b"),
    ),
    (
        "call:unsupported",
        re.compile(r"(?<!fn\s)(?:^|[.\s:(])unsupported\s*\("),
    ),
    (
        "ident:Unsupported",
        re.compile(r"\bUnsupported\b(?:\s*\(|\s*\{|\s*,\s*|$)"),
    ),
)

_TIER2_STRING_PATTERN: tuple[str, re.Pattern[str]] = (
    "str:unsupported",
    re.compile(r"\bunsupported\b", re.IGNORECASE),
)

_STALE_COMMENT_PATTERN = re.compile(
    r"\b(?:not(?:\s+yet)?\s+ported|unported|not(?:\s+yet)?\s+implemented|"
    r"TODO|FIXME)\b",
    re.IGNORECASE,
)

# Narrow validator, codec, replay, and #147 allowlist prefixes.
_TIER2_PATH_PREFIXES: tuple[str, ...] = (
    "crates/spyres-schema/src/",
    "crates/spyres-hdf5/src/",
    "crates/spyres-data/src/",
    "crates/spyres-utils/src/",
    "crates/spyres-star/src/inlist/inventory/",
    "crates/spyres-star/src/inlist/populate",
    "crates/spyres-astero/src/inlist/",
    "crates/spyres-binary/src/inlist/",
    "crates/spyres-py/src/",
    "crates/spyres-bench/src/",
    "crates/spyres-replay/src/",
    "crates/spyres-kap/src/h5/",
)
_TIER2_EXACT_PATHS: frozenset[str] = frozenset(
    {
        "crates/spyres-star/src/inlist/parser.rs",
        "crates/spyres-star/src/state/star_lib_namelist.rs",
        "crates/spyres-replay-state/src/generated.rs",
        "crates/spyres-kap/src/deflate.rs",
        "crates/spyres-kap/src/types.rs",
        "crates/spyres-kap/src/loader_ascii.rs",
        "crates/spyres-kap/src/loader_cache.rs",
        "crates/spyres-kap/src/op_mono/fortran_read.rs",
        "crates/spyres-gyre/src/hdf5io.rs",
        "crates/spyres-gyre/src/namelist.rs",
        "crates/spyres-ionization/src/ion_cache.rs",
        "crates/spyres-rates/src/raw_rates.rs",
        "crates/spyres-adipls/src/error.rs",
        "crates/spyres-crlibm-sys/src/lib.rs",
    }
)

_TIER2_LITERAL_ALLOWLIST: tuple[re.Pattern[str], ...] = (
    re.compile(r"^unsupported\s+ADIPLS\s+control\b"),
    re.compile(
        r"^unsupported\s+(?:HDF5|v\d+\s+offset|mandatory\s+HDF5|"
        r"zlib|dtype|float|kap(?:CN\s+metallicity|_[A-Za-z]+_prefix)|"
        r"format|edit|suite|degree\s+wildcard|"
        r"subscript\s+shape|escape\b|upstream\s+namelist|"
        r"control\(s\)|map\s+in\s+namelist|4D\s+EOS|binary\s+action|"
        r"astero\s+|star\s+|other_rsp_|overshoot_slot_0|"
        r"\{?[A-Za-z0-9_]+\}?\s+(?:version|tuple\s+tag|dict\s+key|"
        r"update\s+key))(?:\b|$|\()"
    ),
    re.compile(r"unsupported\s+raw\s+rate\s+op_code\b"),
    re.compile(r"^unrecognized/unsupported\s+'&\{?[\w]+\}?::\{?[\w]+\}?"),
    re.compile(r"^unsupported\s+'&\{?[\w]+\}?::\{?[\w]+\}?"),
    re.compile(r"--allow-unsupported-controls\b"),
    re.compile(r"ignored\s+fields\s+are\s+unsupported\s+in\s+binary\s+codec"),
    re.compile(r"^extras_after_evolve:\s+unsupported\s+termination\s+code\b"),
    re.compile(r"^free-form\s+'termination_code'\s+is\s+unsupported;"),
    re.compile(
        r"^t_xtra\s+termination_code_slot\s+is\s+only\s+supported\s+by\b"
    ),
    re.compile(r"^warning:\s+--allow-unsupported-controls\s+active;"),
    re.compile(r"^HDF5\s+feature\s+not\s+supported:"),
    re.compile(r"^HDF5\s+.*(?:not\s+supported|layout)$"),
    re.compile(
        r"\bin\s+(?:.*?)\(?&\{?[\w]+\}?\)?\s+(?:is|are)\s+not\s+supported$"
    ),
    re.compile(r"^unquoted\s+character\s+value\s+.*is\s+not\s+supported$"),
    re.compile(r"^normalization\s+method\s+not\s+implemented\s+yet$"),
    re.compile(
        r"^preset\s+zlib\s+dictionary\s+\(FDICT\)\s+is\s+not\s+supported$"
    ),
    re.compile(r"^E-scaling\s+method\s+not\s+supported$"),
    re.compile(
        r"^Inf/NaN\s+text\s+in\s+a\s+real\s+field\s+is\s+not\s+supported$"
    ),
    re.compile(r"subrecord\s+marker\s+.*\s+is\s+not\s+supported$"),
    re.compile(r"^MLT_option\s+.*\s+is\s+not\s+supported\s+by\s+set_mlt$"),
    re.compile(r"^spyres-crlibm-sys\s+does\s+not\s+support\s+32-bit\s+x86\b"),
    re.compile(
        r"^(?:solver\s+partials\s+test\s+hook|timing\s+counter),\s+not\s+ported$"
    ),
    re.compile(r"^hook\s+or\s+debug\s+path$"),
)

_ISSUE_RE = re.compile(r"^#([1-9][0-9]*)$")


@dataclasses.dataclass(frozen=True)
class _RawComment:
    """Comment span emitted by the Rust character lexer."""

    start_line: int
    end_line: int
    text: str


@dataclasses.dataclass(frozen=True)
class _LexToken:
    """Single Rust lexical token emitted by the character lexer."""

    kind: str  # "ident" | "punct" | "string"
    text: str
    line: int
    end_line: int


@dataclasses.dataclass(frozen=True)
class _ProcessedToken:
    """Token annotated with test-block status and enclosing Rust symbol."""

    kind: str
    text: str
    line: int
    end_line: int
    scope_symbol: str
    in_cfg_test: bool


@dataclasses.dataclass(frozen=True)
class ManifestRef:
    """Port-manifest file cross-reference linked to a Rust branch site."""

    upstream_path: str
    module: str
    status: str


@dataclasses.dataclass(frozen=True)
class CodeHit:
    """Unported-branch pattern hit found in non-test Rust code."""

    path: str
    line: int
    crate: str
    symbol: str
    pattern_tag: str
    snippet: str
    literal_text: str
    context_text: str
    is_unwired: bool
    tier: str  # "tier1" | "tier2_suppressed" | "tier2_unallowed"


@dataclasses.dataclass(frozen=True)
class CommentHit:
    """Comment or doc-comment line matching unported/unimplemented wording."""

    path: str
    line: int
    crate: str
    symbol: str
    pattern_tag: str
    snippet: str
    is_unwired: bool
    is_stale_comment: bool


@dataclasses.dataclass(frozen=True)
class DeclarationEntry:
    """Curated entry from ``unported_branches_declarations.toml``."""

    id: str
    crate: str
    symbol: str
    literal_fragment: str
    pattern_tag: str
    file_hint: str
    classification: str
    issue: int | None
    upstream_ref: str
    manifest_files: tuple[str, ...]
    manifest_policy: str
    notes: str
    manifest_routines: tuple[str, ...] = ()
    evidence: str = ""


@dataclasses.dataclass(frozen=True)
class MatchedBranch:
    """Matched inventory entry combining a Rust code hit and declaration."""

    path: str
    line: int
    crate: str
    symbol: str
    pattern_tag: str
    snippet: str
    is_unwired: bool
    declaration_id: str
    classification: str
    issue: int | None
    issue_state: str
    manifest_policy: str
    manifest_refs: tuple[ManifestRef, ...]
    is_full_mismatch: bool
    status_reason: str
    manifest_routines: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class InventoryReport:
    """Full inventory scan, cross-manifest audit, and gate diagnostics."""

    scanned_files: int
    test_files_excluded: int
    test_hits_excluded: int
    suppressed_tier2_count: int
    branches: tuple[MatchedBranch, ...]
    undeclared: tuple[CodeHit, ...]
    full_mismatches: tuple[MatchedBranch, ...]
    comment_hits: tuple[CommentHit, ...]
    stale_comment_hits: tuple[CommentHit, ...]
    stale_declarations: tuple[str, ...]
    declaration_errors: tuple[str, ...]
    snapshot_errors: tuple[str, ...]
    declarations: tuple[DeclarationEntry, ...]


def _is_unwired_relpath(rel_path: str) -> bool:
    name = pathlib.PurePosixPath(rel_path).name
    return "unwired" in name or "/ratelib_unwired/" in rel_path


def _is_unit_test_relpath(rel_path: str) -> bool:
    return "/unit_tests/" in rel_path


def _is_tier2_allowlisted_path(rel_path: str) -> bool:
    if rel_path in _TIER2_EXACT_PATHS:
        return True
    return any(rel_path.startswith(prefix) for prefix in _TIER2_PATH_PREFIXES)


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


def _consume_quoted_string(
    source: str, start: int, line: int
) -> tuple[str, int, int]:
    """Read a standard/byte/C Rust string literal starting at ``start``."""
    i = start + 1
    n = len(source)
    out: list[str] = []
    while i < n:
        ch = source[i]
        if ch == '"':
            return "".join(out), i + 1, line
        if ch == "\\":
            i += 1
            if i >= n:
                break
            esc = source[i]
            if esc in ("\n", "\r"):
                if esc == "\r" and i + 1 < n and source[i + 1] == "\n":
                    i += 2
                else:
                    i += 1
                line += 1
                while i < n and source[i] in (" ", "\t", "\r", "\n"):
                    if source[i] == "\n":
                        line += 1
                    i += 1
                continue
            escapes = {
                "n": "\n",
                "r": "\r",
                "t": "\t",
                "\\": "\\",
                '"': '"',
                "'": "'",
                "0": "\0",
            }
            out.append(escapes.get(esc, esc))
            i += 1
            continue
        if ch == "\n":
            line += 1
        out.append(ch)
        i += 1
    return "".join(out), i, line


def _try_consume_raw_string(
    source: str, start: int, line: int
) -> tuple[str, int, int] | None:
    """Try reading a Rust raw string starting at `r`, `br`, or `cr`."""
    n = len(source)
    prefix = ""
    pos = start
    if source.startswith(("br", "cr"), pos):
        prefix = source[pos : pos + 2]
        pos += 2
    elif source[pos] == "r":
        prefix = "r"
        pos += 1
    else:
        return None
    if not prefix:
        return None
    hashes = 0
    while pos < n and source[pos] == "#":
        hashes += 1
        pos += 1
    if pos >= n or source[pos] != '"':
        return None
    pos += 1
    closing = '"' + ("#" * hashes)
    close_idx = source.find(closing, pos)
    if close_idx == -1:
        body = source[pos:]
        return body, n, line + body.count("\n")
    body = source[pos:close_idx]
    return body, close_idx + len(closing), line + body.count("\n")


def _try_consume_char_or_lifetime(
    source: str, start: int, line: int
) -> tuple[_LexToken, int, int]:
    """Consume a Rust char literal or lifetime token starting at `'`."""
    n = len(source)
    if start + 1 >= n:
        return _LexToken("punct", "'", line, line), start + 1, line
    if source[start + 1] == "\\":
        i = start + 2
        if i < n and source[i] == "u" and i + 1 < n and source[i + 1] == "{":
            end_brace = source.find("}", i + 2)
            if (
                end_brace != -1
                and end_brace + 1 < n
                and source[end_brace + 1] == "'"
            ):
                tok = source[start : end_brace + 2]
                return _LexToken("char", tok, line, line), end_brace + 2, line
        if i < n and source[i] == "x" and i + 3 < n and source[i + 3] == "'":
            tok = source[start : i + 4]
            return _LexToken("char", tok, line, line), i + 4, line
        if i + 1 < n and source[i + 1] == "'":
            tok = source[start : i + 2]
            return _LexToken("char", tok, line, line), i + 2, line
    if (
        start + 2 < n
        and source[start + 1] != "\n"
        and source[start + 1] != "'"
        and source[start + 2] == "'"
    ):
        tok = source[start : start + 3]
        return _LexToken("char", tok, line, line), start + 3, line
    return _LexToken("punct", "'", line, line), start + 1, line


def _lex_rust_source(
    source: str,
) -> tuple[list[_LexToken], list[_RawComment]]:
    """Single-pass lexical split of Rust code tokens and comments."""
    tokens: list[_LexToken] = []
    comments: list[_RawComment] = []
    i = 0
    n = len(source)
    line = 1
    while i < n:
        ch = source[i]
        if ch in (" ", "\t", "\r"):
            i += 1
            continue
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            nl = source.find("\n", i + 2)
            end = n if nl == -1 else nl
            comments.append(_RawComment(line, line, source[i:end]))
            i = end
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_line = line
            j = i + 2
            depth = 1
            while j < n and depth > 0:
                if source[j] == "/" and j + 1 < n and source[j + 1] == "*":
                    depth += 1
                    j += 2
                    continue
                if source[j] == "*" and j + 1 < n and source[j + 1] == "/":
                    depth -= 1
                    j += 2
                    continue
                if source[j] == "\n":
                    line += 1
                j += 1
            comments.append(_RawComment(start_line, line, source[i:j]))
            i = j
            continue
        if ch in ("r", "b", "c"):
            raw = _try_consume_raw_string(source, i, line)
            if raw is not None:
                body, next_i, end_line = raw
                tokens.append(_LexToken("string", body, line, end_line))
                line = end_line
                i = next_i
                continue
        if ch in ("b", "c") and i + 1 < n and source[i + 1] == '"':
            body, next_i, end_line = _consume_quoted_string(source, i + 1, line)
            tokens.append(_LexToken("string", body, line, end_line))
            line = end_line
            i = next_i
            continue
        if ch == "b" and i + 1 < n and source[i + 1] == "'":
            tok, next_i, end_line = _try_consume_char_or_lifetime(
                source, i + 1, line
            )
            tokens.append(_LexToken(tok.kind, f"b{tok.text}", line, end_line))
            line = end_line
            i = next_i
            continue
        if ch == '"':
            body, next_i, end_line = _consume_quoted_string(source, i, line)
            tokens.append(_LexToken("string", body, line, end_line))
            line = end_line
            i = next_i
            continue
        if ch == "'":
            tok, next_i, end_line = _try_consume_char_or_lifetime(
                source, i, line
            )
            tokens.append(tok)
            line = end_line
            i = next_i
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            tokens.append(_LexToken("ident", source[i:j], line, line))
            i = j
            continue
        if ch.isdigit():
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] in ("_", ".")):
                if source[j] == "." and j + 1 < n and source[j + 1] == ".":
                    break
                j += 1
            tokens.append(_LexToken("number", source[i:j], line, line))
            i = j
            continue
        if ch == ":" and i + 1 < n and source[i + 1] == ":":
            tokens.append(_LexToken("punct", "::", line, line))
            i += 2
            continue
        tokens.append(_LexToken("punct", ch, line, line))
        i += 1
    return tokens, comments


def _extract_attr_span(
    tokens: Sequence[_LexToken], start: int
) -> tuple[list[_LexToken], int]:
    """Consume tokens inside `# [ ... ]` or `# ! [ ... ]`."""
    i = start + 1
    if i < len(tokens) and tokens[i].text == "!":
        i += 1
    if i >= len(tokens) or tokens[i].text != "[":
        return [], start + 1
    i += 1
    depth = 1
    inner: list[_LexToken] = []
    while i < len(tokens) and depth > 0:
        tok = tokens[i]
        if tok.text == "[":
            depth += 1
        elif tok.text == "]":
            depth -= 1
            if depth == 0:
                return inner, i + 1
        inner.append(tok)
        i += 1
    return inner, i


def _attr_is_cfg_test(attr_tokens: Sequence[_LexToken]) -> bool:
    texts = [t.text for t in attr_tokens]
    return texts == ["cfg", "(", "test", ")"] or (
        len(texts) >= 4
        and texts[0] == "cfg"
        and texts[1] == "("
        and "test" in texts
        and "not" not in texts
        and "any" not in texts
    )


def _attr_path_value(attr_tokens: Sequence[_LexToken]) -> str | None:
    if (
        len(attr_tokens) == 3
        and attr_tokens[0].text == "path"
        and attr_tokens[1].text == "="
        and attr_tokens[2].kind == "string"
    ):
        return attr_tokens[2].text
    return None


def _resolve_external_mod_path(
    current_file: pathlib.Path,
    mod_name: str,
    explicit_path: str | None,
) -> list[pathlib.Path]:
    parent = current_file.parent
    if explicit_path is not None:
        return [(parent / explicit_path).resolve()]
    candidates = [
        (parent / f"{mod_name}.rs").resolve(),
        (parent / mod_name / "mod.rs").resolve(),
    ]
    if current_file.name not in ("lib.rs", "main.rs", "mod.rs"):
        stem = current_file.stem
        candidates.extend(
            [
                (parent / stem / f"{mod_name}.rs").resolve(),
                (parent / stem / mod_name / "mod.rs").resolve(),
            ]
        )
    return candidates


def _infer_brace_symbol(
    header: Sequence[_LexToken], active_impl: str | None
) -> tuple[str | None, bool]:
    """Infer Rust symbol name and whether `{` opens an `impl` block."""
    if not header:
        return None, False
    texts = [t.text for t in header]
    if "fn" in texts:
        idx = texts.index("fn")
        if idx + 1 < len(header) and header[idx + 1].kind == "ident":
            fn_name = header[idx + 1].text
            if active_impl:
                return f"{active_impl}::{fn_name}", False
            return fn_name, False
    for kw in ("enum", "struct", "trait", "mod"):
        if kw in texts:
            idx = texts.index(kw)
            if idx + 1 < len(header) and header[idx + 1].kind == "ident":
                return header[idx + 1].text, False
    if "impl" in texts:
        idx = texts.index("impl")
        sub = list(header[idx + 1 :])
        # Split on top-level `for` outside `<...>` to get target type.
        angle = 0
        for_idx: int | None = None
        for pos, tok in enumerate(sub):
            if tok.text == "<":
                angle += 1
            elif tok.text == ">" and angle > 0:
                angle -= 1
            elif angle == 0 and tok.text == "for":
                for_idx = pos
        target = sub[for_idx + 1 :] if for_idx is not None else sub
        angle = 0
        last_ident: str | None = None
        for tok in target:
            if tok.text == "<":
                angle += 1
            elif tok.text == ">" and angle > 0:
                angle -= 1
            elif tok.text == "where" and angle == 0:
                break
            elif angle == 0 and tok.kind == "ident":
                last_ident = tok.text
        if last_ident is not None:
            return last_ident, True
    return None, False


def _infer_stmt_symbol(stmt_tokens: Sequence[_LexToken]) -> str | None:
    """Infer `const`/`static`/`compile_error` symbol for a non-brace stmt."""
    texts = [t.text for t in stmt_tokens]
    if "fn" not in texts:
        for kw in ("const", "static"):
            if kw in texts:
                idx = texts.index(kw)
                if (
                    idx + 1 < len(stmt_tokens)
                    and stmt_tokens[idx + 1].kind == "ident"
                ):
                    return stmt_tokens[idx + 1].text
    if (
        len(stmt_tokens) >= 2
        and stmt_tokens[0].text == "compile_error"
        and stmt_tokens[1].text == "!"
    ):
        return "compile_error"
    return None


def _retag_statement_scope(
    processed: list[_ProcessedToken],
    line_scopes: dict[int, tuple[str, bool]],
    stmt_start_idx: int,
    new_sym: str,
) -> None:
    """Propagate inferred item/declaration symbol across statement header."""
    for idx in range(stmt_start_idx, len(processed)):
        tok = processed[idx]
        processed[idx] = dataclasses.replace(tok, scope_symbol=new_sym)
        for ln in range(tok.line, tok.end_line + 1):
            _, in_test = line_scopes.get(ln, (new_sym, tok.in_cfg_test))
            line_scopes[ln] = (new_sym, in_test)


def _analyze_rust_file(
    file_path: pathlib.Path,
    rel_path: str,
    crate: str,
    is_cfg_test_file: bool,
) -> tuple[
    list[CodeHit],
    list[CommentHit],
    int,
    set[pathlib.Path],
]:
    """Scan one Rust file for unported branch hits and test modules."""
    source = file_path.read_text(encoding="utf-8")
    raw_tokens, raw_comments = _lex_rust_source(source)
    is_unwired = _is_unwired_relpath(rel_path)
    default_symbol = file_path.stem

    external_test_mods: set[pathlib.Path] = set()
    # Pass over tokens: track attributes, cfg(test), braces, symbol stack.
    processed: list[_ProcessedToken] = []
    # (brace_depth, symbol_override, is_impl, starts_cfg_test)
    brace_stack: list[tuple[int, str | None, bool, bool]] = []
    cfg_test_depths: list[int] = []
    pending_cfg_test = False
    pending_path: str | None = None
    stmt_tokens: list[_LexToken] = []
    stmt_start_idx = 0
    paren_depth = 0
    brace_depth = 0
    line_scopes: dict[int, tuple[str, bool]] = {}

    i = 0
    ntok = len(raw_tokens)
    while i < ntok:
        tok = raw_tokens[i]
        in_test_now = is_cfg_test_file or bool(cfg_test_depths)

        def _active_impl() -> str | None:
            for _, sym, is_impl, _ in reversed(brace_stack):
                if is_impl and sym is not None:
                    return sym
            return None

        def _active_symbol() -> str:
            for _, sym, _, _ in reversed(brace_stack):
                if sym is not None:
                    return sym
            stmt_sym = _infer_stmt_symbol(stmt_tokens)
            return stmt_sym or default_symbol

        if tok.text == "#" and paren_depth == 0:
            inner, next_i = _extract_attr_span(raw_tokens, i)
            if inner:
                if _attr_is_cfg_test(inner):
                    pending_cfg_test = True
                p_val = _attr_path_value(inner)
                if p_val is not None:
                    pending_path = p_val
                i = next_i
                continue

        if tok.text == "(":
            paren_depth += 1
        elif tok.text == ")" and paren_depth > 0:
            paren_depth -= 1

        if tok.text == "{":
            brace_depth += 1
            impl_name = _active_impl()
            sym, is_impl = _infer_brace_symbol(stmt_tokens, impl_name)
            if sym is not None and not is_impl:
                _retag_statement_scope(
                    processed, line_scopes, stmt_start_idx, sym
                )
            starts_test = pending_cfg_test and not cfg_test_depths
            if starts_test:
                cfg_test_depths.append(brace_depth)
            brace_stack.append((brace_depth, sym, is_impl, starts_test))
            pending_cfg_test = False
            pending_path = None
            stmt_tokens.clear()
            processed.append(
                _ProcessedToken(
                    tok.kind,
                    tok.text,
                    tok.line,
                    tok.end_line,
                    sym or _active_symbol(),
                    in_test_now or starts_test,
                )
            )
            stmt_start_idx = len(processed)
            i += 1
            continue

        if tok.text == "}":
            cur_sym = _active_symbol()
            processed.append(
                _ProcessedToken(
                    tok.kind,
                    tok.text,
                    tok.line,
                    tok.end_line,
                    cur_sym,
                    in_test_now,
                )
            )
            if brace_stack and brace_stack[-1][0] == brace_depth:
                _, _, _, started_test = brace_stack.pop()
                if started_test and cfg_test_depths:
                    cfg_test_depths.pop()
            if brace_depth > 0:
                brace_depth -= 1
            stmt_tokens.clear()
            stmt_start_idx = len(processed)
            i += 1
            continue

        if tok.text == ";" and paren_depth == 0:
            # Check `#[cfg(test)] mod name;`
            stmt_texts = [t.text for t in stmt_tokens]
            if pending_cfg_test and "mod" in stmt_texts:
                mod_idx = stmt_texts.index("mod")
                if (
                    mod_idx + 1 < len(stmt_tokens)
                    and stmt_tokens[mod_idx + 1].kind == "ident"
                ):
                    mod_name = stmt_tokens[mod_idx + 1].text
                    for cand in _resolve_external_mod_path(
                        file_path, mod_name, pending_path
                    ):
                        if cand.is_file():
                            external_test_mods.add(cand)
            stmt_sym = _infer_stmt_symbol(stmt_tokens)
            if stmt_sym is not None:
                _retag_statement_scope(
                    processed, line_scopes, stmt_start_idx, stmt_sym
                )
            pending_cfg_test = False
            pending_path = None
            cur_sym = _active_symbol()
            processed.append(
                _ProcessedToken(
                    tok.kind,
                    tok.text,
                    tok.line,
                    tok.end_line,
                    cur_sym,
                    in_test_now or pending_cfg_test,
                )
            )
            stmt_tokens.clear()
            stmt_start_idx = len(processed)
            i += 1
            continue

        # Regular token inside item/statement.
        cur_sym = _active_symbol()
        in_item_test = in_test_now or pending_cfg_test
        for ln in range(tok.line, tok.end_line + 1):
            line_scopes.setdefault(ln, (cur_sym, in_item_test))
        processed.append(
            _ProcessedToken(
                tok.kind,
                tok.text,
                tok.line,
                tok.end_line,
                cur_sym,
                in_item_test,
            )
        )
        stmt_tokens.append(tok)
        i += 1

    # Comments classification.
    comment_hits: list[CommentHit] = []
    test_hits_excluded = 0
    for c in raw_comments:
        scope_sym, in_test = line_scopes.get(
            c.start_line, (default_symbol, is_cfg_test_file)
        )
        if in_test:
            if any(
                pat.search(c.text)
                for _, pat in (*_TIER1_STRING_PATTERNS, _TIER2_STRING_PATTERN)
            ):
                test_hits_excluded += 1
            continue
        matched_tag = _match_comment_tag(c.text)
        if matched_tag is not None:
            comment_hits.append(
                CommentHit(
                    path=rel_path,
                    line=c.start_line,
                    crate=crate,
                    symbol=scope_sym,
                    pattern_tag=matched_tag,
                    snippet=_collapse_ws(c.text)[:160],
                    is_unwired=is_unwired,
                    is_stale_comment=_STALE_COMMENT_PATTERN.search(c.text)
                    is not None,
                )
            )

    code_hits, prod_test_hits = _extract_code_hits(
        processed=processed,
        source_lines=source.splitlines(),
        rel_path=rel_path,
        crate=crate,
        is_unwired=is_unwired,
    )
    return (
        code_hits,
        comment_hits,
        test_hits_excluded + prod_test_hits,
        external_test_mods,
    )


def _match_comment_tag(text: str) -> str | None:
    for tag, pat in _TIER1_STRING_PATTERNS:
        if pat.search(text):
            return tag
    tag, pat = _TIER2_STRING_PATTERN
    if pat.search(text):
        return tag
    return None


def _fold_concat_tokens(
    tokens: Sequence[_ProcessedToken],
) -> list[_ProcessedToken]:
    """Fold `concat!(...)` string literal slices into combined string tokens."""
    out: list[_ProcessedToken] = []
    i = 0
    n = len(tokens)
    while i < n:
        if (
            i + 2 < n
            and tokens[i].kind == "ident"
            and tokens[i].text == "concat"
            and tokens[i + 1].text == "!"
            and tokens[i + 2].text == "("
        ):
            j = i + 3
            parts: list[str] = []
            valid = True
            end_line = tokens[i].end_line
            while j < n and tokens[j].text != ")":
                t = tokens[j]
                if t.kind == "string":
                    parts.append(t.text)
                    end_line = max(end_line, t.end_line)
                elif t.text != ",":
                    valid = False
                    break
                j += 1
            if valid and j < n and tokens[j].text == ")" and parts:
                out.append(
                    _ProcessedToken(
                        kind="string",
                        text="".join(parts),
                        line=tokens[i].line,
                        end_line=end_line,
                        scope_symbol=tokens[i].scope_symbol,
                        in_cfg_test=tokens[i].in_cfg_test,
                    )
                )
                i = j + 1
                continue
        out.append(tokens[i])
        i += 1
    return out


def _render_token_stream_without_strings(
    tokens: Sequence[_ProcessedToken],
) -> str:
    """Join non-string tokens into space-separated code text."""
    pieces: list[str] = []
    for tok in tokens:
        if tok.kind == "string":
            pieces.append('""')
        else:
            pieces.append(tok.text)
    # Normalize `Foo :: Bar` and `not_ported (` spacing.
    text = " ".join(pieces)
    return text.replace(" :: ", "::").replace(" !", "!")


def _tier2_literal_allowed(literal: str) -> bool:
    collapsed = _collapse_ws(literal).strip()
    return any(pat.search(collapsed) for pat in _TIER2_LITERAL_ALLOWLIST)


def _chunk_opens_control_block(cur: Sequence[_ProcessedToken]) -> bool:
    """Return whether `{` after `cur` opens a block/item, not a struct."""
    control_kws = {
        "fn",
        "impl",
        "mod",
        "struct",
        "enum",
        "trait",
        "if",
        "else",
        "while",
        "for",
        "loop",
        "match",
    }
    return any(tok.text in control_kws for tok in cur)


def _split_code_chunks(
    folded: Sequence[_ProcessedToken],
) -> list[list[_ProcessedToken]]:
    """Group tokens into chunks while keeping struct `{...}` intact."""
    chunks: list[list[_ProcessedToken]] = []
    cur: list[_ProcessedToken] = []
    # Stack holds True for container blocks (`fn`/`if`/`match`) and False
    # for expression/pattern braces (`Foo { ... }` / `=> { ... }`).
    brace_is_container: list[bool] = []
    expr_brace_depth = 0
    paren_depth = 0

    def _flush() -> None:
        if cur:
            chunks.append(list(cur))
            cur.clear()

    prev_scope: str | None = None
    for tok in folded:
        if cur and tok.scope_symbol != prev_scope:
            _flush()
        prev_scope = tok.scope_symbol

        if tok.text == "(":
            paren_depth += 1
            cur.append(tok)
            continue
        if tok.text == ")":
            if paren_depth > 0:
                paren_depth -= 1
            cur.append(tok)
            continue
        if tok.text == ";":
            _flush()
            continue
        if tok.text == "{":
            if _chunk_opens_control_block(cur):
                _flush()
                brace_is_container.append(True)
            else:
                brace_is_container.append(False)
                expr_brace_depth += 1
                cur.append(tok)
            continue
        if tok.text == "}":
            was_container = (
                brace_is_container.pop() if brace_is_container else True
            )
            if was_container:
                _flush()
            else:
                if expr_brace_depth > 0:
                    expr_brace_depth -= 1
                cur.append(tok)
            continue
        if tok.text == "," and paren_depth == 0 and expr_brace_depth == 0:
            _flush()
            continue
        cur.append(tok)

    _flush()
    return chunks


def _extract_code_hits(
    *,
    processed: Sequence[_ProcessedToken],
    source_lines: Sequence[str],
    rel_path: str,
    crate: str,
    is_unwired: bool,
) -> tuple[list[CodeHit], int]:
    """Classify non-test code statements against Tier 1 and Tier 2 rules."""
    folded = _fold_concat_tokens(processed)
    chunks = _split_code_chunks(folded)

    # Also match brace-header enum variant declarations (`Unported {` at `{`).
    hits: list[CodeHit] = []
    test_hits_excluded = 0
    seen_line_keys: set[tuple[int, str, str]] = set()
    allowlisted_file = _is_tier2_allowlisted_path(rel_path)

    for chunk in chunks:
        if not chunk:
            continue
        if all(t.in_cfg_test for t in chunk):
            # Count excluded test hits cleanly.
            code_txt = _render_token_stream_without_strings(chunk)
            str_txt = " ".join(t.text for t in chunk if t.kind == "string")
            if any(
                p.search(code_txt)
                for _, p in (*_TIER1_CODE_PATTERNS, *_TIER2_CODE_PATTERNS)
            ) or any(
                p.search(str_txt)
                for _, p in (*_TIER1_STRING_PATTERNS, _TIER2_STRING_PATTERN)
            ):
                test_hits_excluded += 1
            continue

        # Check code tokens line-by-line within this chunk so line numbers
        # match source lines while literal context spans the statement.
        stmt_strings = [t for t in chunk if t.kind == "string"]
        stmt_literal = _collapse_ws(" ".join(t.text for t in stmt_strings))
        stmt_code = _render_token_stream_without_strings(chunk)
        stmt_context = _collapse_ws(f"{stmt_code} {stmt_literal}")

        # Group non-test tokens in this chunk by start line.
        tokens_by_line: dict[int, list[_ProcessedToken]] = {}
        for t in chunk:
            if not t.in_cfg_test:
                tokens_by_line.setdefault(t.line, []).append(t)

        # Match normalized strings (multiline strings carry their start line).
        for st in stmt_strings:
            tier1_tags = [
                tag
                for tag, pat in _TIER1_STRING_PATTERNS
                if pat.search(st.text)
            ]
            tier2_str_match = (
                _TIER2_STRING_PATTERN[1].search(st.text) is not None
            )
            if not tier1_tags and not tier2_str_match:
                continue

            primary_tag = (
                tier1_tags[0] if tier1_tags else _TIER2_STRING_PATTERN[0]
            )
            # Check if suppressed by Tier 2 validator/codec/#147 rules.
            if allowlisted_file and _tier2_literal_allowed(st.text):
                tier = "tier2_suppressed"
            else:
                tier = "tier1" if tier1_tags else "tier2_unallowed"

            key = (st.line, st.scope_symbol, primary_tag)
            if key in seen_line_keys:
                continue
            seen_line_keys.add(key)
            hits.append(
                CodeHit(
                    path=rel_path,
                    line=st.line,
                    crate=crate,
                    symbol=st.scope_symbol,
                    pattern_tag=primary_tag,
                    snippet=_collapse_ws(st.text)[:160],
                    literal_text=st.text,
                    context_text=stmt_context,
                    is_unwired=is_unwired,
                    tier=tier,
                )
            )

        # Match Tier 1 & Tier 2 code markers per line unless already recorded at
        # that line by string matching.
        for ln, line_toks in sorted(tokens_by_line.items()):
            line_code = _render_token_stream_without_strings(line_toks)
            scope_sym = line_toks[0].scope_symbol
            matched_t1 = [
                tag
                for tag, pat in _TIER1_CODE_PATTERNS
                if pat.search(line_code)
            ]
            matched_t2 = [
                tag
                for tag, pat in _TIER2_CODE_PATTERNS
                if pat.search(line_code)
            ]
            if not matched_t1 and not matched_t2:
                continue
            # If the line only matched a marker symbol and already has a
            # Tier 1/2 string hit on the same statement line, skip duplicate.
            if any(k[0] == ln and k[1] == scope_sym for k in seen_line_keys):
                continue

            if matched_t1:
                primary_tag = matched_t1[0]
                if (
                    allowlisted_file
                    and stmt_strings
                    and all(
                        _tier2_literal_allowed(s.text) for s in stmt_strings
                    )
                ):
                    tier = "tier2_suppressed"
                else:
                    tier = "tier1"
            else:
                primary_tag = matched_t2[0]
                is_structural_code = primary_tag in {
                    "variant:Hdf5Error::Unsupported",
                    "ident:CONTROLS_SUPPORTED_ONLY_FALSE",
                    "call:unsupported",
                    "ident:Unsupported",
                }
                if allowlisted_file and (
                    is_structural_code
                    or (
                        stmt_strings
                        and all(
                            _tier2_literal_allowed(s.text) for s in stmt_strings
                        )
                    )
                ):
                    tier = "tier2_suppressed"
                else:
                    tier = "tier2_unallowed"

            src_line = (
                source_lines[ln - 1] if 1 <= ln <= len(source_lines) else ""
            )
            key = (ln, scope_sym, primary_tag)
            if key in seen_line_keys:
                continue
            seen_line_keys.add(key)
            hits.append(
                CodeHit(
                    path=rel_path,
                    line=ln,
                    crate=crate,
                    symbol=scope_sym,
                    pattern_tag=primary_tag,
                    snippet=_collapse_ws(src_line)[:160],
                    literal_text=stmt_literal,
                    context_text=stmt_context,
                    is_unwired=is_unwired,
                    tier=tier,
                )
            )

    return hits, test_hits_excluded


def _crate_for_relpath(rel_path: str) -> str:
    parts = pathlib.PurePosixPath(rel_path).parts
    if len(parts) >= 2 and parts[0] == "crates":
        return parts[1]
    return "unknown"


def _scan_workspace(
    repo_root: pathlib.Path,
) -> tuple[list[CodeHit], list[CommentHit], int, int, int]:
    """Scan all `crates/*/src/**/*.rs` with recursive cfg(test) pruning."""
    all_rs = sorted(repo_root.glob("crates/*/src/**/*.rs"))
    resolved_files = [(p.resolve(), p) for p in all_rs]

    # Identify unit_tests/ files and cfg(test) external modules iteratively
    # starting from non-test files.
    cfg_test_files: set[pathlib.Path] = {
        res
        for res, raw in resolved_files
        if _is_unit_test_relpath(raw.relative_to(repo_root).as_posix())
    }

    per_file_results: dict[
        pathlib.Path,
        tuple[list[CodeHit], list[CommentHit], int, set[pathlib.Path]],
    ] = {}
    changed = True
    while changed:
        changed = False
        for res, raw in resolved_files:
            rel_path = raw.relative_to(repo_root).as_posix()
            crate = _crate_for_relpath(rel_path)
            is_test = res in cfg_test_files
            prev = per_file_results.get(res)
            if prev is not None and not is_test:
                continue
            if prev is not None and is_test:
                # Re-scan as test only if it wasn't scanned as test earlier.
                pass
            c_hits, cm_hits, t_excl, ext_mods = _analyze_rust_file(
                raw, rel_path, crate, is_test
            )
            per_file_results[res] = (c_hits, cm_hits, t_excl, ext_mods)
            for mod_path in ext_mods:
                if mod_path not in cfg_test_files:
                    cfg_test_files.add(mod_path)
                    changed = True

    code_hits: list[CodeHit] = []
    comment_hits: list[CommentHit] = []
    test_hits_excluded = 0
    for res, _ in resolved_files:
        c_hits, cm_hits, t_excl, _ = per_file_results[res]
        code_hits.extend(c_hits)
        comment_hits.extend(cm_hits)
        test_hits_excluded += t_excl

    code_hits.sort(key=lambda h: (h.path, h.line, h.symbol, h.pattern_tag))
    comment_hits.sort(key=lambda h: (h.path, h.line, h.symbol, h.pattern_tag))
    return (
        code_hits,
        comment_hits,
        len(resolved_files),
        len(cfg_test_files),
        test_hits_excluded,
    )


def _load_port_manifest_and_inventory(
    repo_root: pathlib.Path,
) -> tuple[port_manifest.PortManifest | None, dict[str, Any] | None]:
    """Load optional ``port_manifest`` and ``routine_inventory.json``."""
    manifest_path = (
        repo_root / "benchmarks" / "dashboard" / "port_manifest.toml"
    )
    frag_meta = (
        repo_root
        / "benchmarks"
        / "dashboard"
        / "port_manifest"
        / "_metadata.toml"
    )
    if not manifest_path.is_file() and not frag_meta.is_file():
        return None, None
    manifest = port_manifest.load_port_manifest(manifest_path)
    inv_path = repo_root / routine_inventory.INVENTORY_RELPATH
    inventory = (
        routine_inventory.load_inventory(inv_path)
        if inv_path.is_file()
        else None
    )
    return manifest, inventory


def _index_routine_map(
    manifest: port_manifest.PortManifest,
) -> tuple[
    set[tuple[str, str]],
    dict[str, list[tuple[str, str, tuple[str, ...]]]],
]:
    """Index valid ``(upstream_path, routine_key)`` pairs and Rust symbols."""
    valid_keys: set[tuple[str, str]] = set()
    by_rust_rm: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {}
    for mf in manifest.entries:
        for rk, target in mf.routine_map:
            valid_keys.add((mf.upstream_path, rk))
            rfile, sep, rsyms = target.partition("::")
            if sep and rfile and rsyms:
                syms = tuple(s for s in rsyms.split("+") if s)
                by_rust_rm.setdefault(rfile, []).append(
                    (mf.upstream_path, rk, syms)
                )
    return valid_keys, by_rust_rm


def _direct_routine_matches(
    hit_path: str,
    hit_symbol: str,
    by_rust_rm: dict[str, list[tuple[str, str, tuple[str, ...]]]],
) -> tuple[str, ...]:
    """Return direct ``<upstream_path>::<routine_key>`` matches for a hit."""
    matched: set[str] = set()
    for up, rk, syms in by_rust_rm.get(hit_path, ()):
        if hit_symbol in syms or any(
            hit_symbol.endswith(f"::{s}") for s in syms
        ):
            matched.add(f"{up}::{rk}")
    return tuple(sorted(matched))


def _load_manifest_status_index(
    repo_root: pathlib.Path,
    *,
    unported_routines: set[tuple[str, str]] | None = None,
    manifest: port_manifest.PortManifest | None = None,
    inventory: dict[str, Any] | None = None,
) -> tuple[dict[str, list[ManifestRef]], dict[str, ManifestRef]]:
    """Build Rust-file and upstream-path ManifestRef lookup indices."""
    if manifest is None:
        manifest, loaded_inv = _load_port_manifest_and_inventory(repo_root)
        if manifest is None:
            return {}, {}
        if inventory is None:
            inventory = loaded_inv
    elif inventory is None:
        inv_path = repo_root / routine_inventory.INVENTORY_RELPATH
        if inv_path.is_file():
            inventory = routine_inventory.load_inventory(inv_path)

    status_by_upstream: dict[str, str] = {}
    if inventory is not None:
        table = routine_table.build_table(
            manifest,
            inventory,
            repo_root,
            oracle_ids=(set(), set()),
            gaps=[],
            reach_demoted={},
            case_reached=("missing", {}, 0),
            unported_routines=unported_routines,
        )
        for row in table["files"]:
            status_by_upstream[str(row["upstream_path"])] = str(row["status"])
    else:
        fallback_unported = (
            unported_routines
            if unported_routines is not None
            else routine_table.load_unported_branch_routines(repo_root)
        )
        # Lightweight fallback when routine_inventory.json is absent in test
        # fixtures: respect optional explicit status, live unported routine
        # demotions, or derive from routine_map.
        for mf in manifest.entries:
            notes_l = mf.notes.lower()
            has_unported = any(
                (mf.upstream_path, k) in fallback_unported
                for k, _ in mf.routine_map
            )
            if (
                mf.routine_map_partial
                or has_unported
                or ("partial" in notes_l and "0 partial" not in notes_l)
            ):
                status_by_upstream[mf.upstream_path] = "partial"
            elif mf.routine_map:
                status_by_upstream[mf.upstream_path] = "full"
            else:
                status_by_upstream[mf.upstream_path] = "absent"

    by_rust: dict[str, list[ManifestRef]] = {}
    by_upstream: dict[str, ManifestRef] = {}
    for mf in manifest.entries:
        st = status_by_upstream.get(mf.upstream_path, "unknown")
        ref = ManifestRef(
            upstream_path=mf.upstream_path,
            module=mf.module,
            status=st,
        )
        by_upstream[mf.upstream_path] = ref
        rust_targets: set[str] = set(mf.spyres_files)
        for _, target in mf.routine_map:
            if "::" in target:
                rust_targets.add(target.split("::", 1)[0])
        for rust_file in sorted(rust_targets):
            by_rust.setdefault(rust_file, []).append(ref)

    for rust_file in by_rust:
        by_rust[rust_file].sort(key=lambda r: (r.module, r.upstream_path))
    return by_rust, by_upstream


def load_declarations(
    repo_root: pathlib.Path,
) -> tuple[tuple[DeclarationEntry, ...], tuple[str, ...]]:
    """Load and validate ``unported_branches_declarations.toml``."""
    path = repo_root / DECLARATIONS_RELPATH
    if not path.is_file():
        return (), (
            f"Missing declarations file: {DECLARATIONS_RELPATH.as_posix()}",
        )
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if raw.get("schema_version") != 1:
        errors.append(
            f"{DECLARATIONS_RELPATH.as_posix()}: schema_version must equal 1"
        )
    entries: list[DeclarationEntry] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw.get("entries", [])):
        if not isinstance(item, dict):
            errors.append(f"entries[{idx}] must be a table")
            continue
        eid = str(item.get("id", "")).strip()
        if not eid:
            errors.append(f"entries[{idx}]: missing non-empty 'id'")
            continue
        if eid in seen_ids:
            errors.append(f"Duplicate declaration id '{eid}'")
        seen_ids.add(eid)

        classification = str(item.get("classification", "")).strip()
        if classification not in VALID_CLASSIFICATIONS:
            errors.append(f"{eid}: invalid classification '{classification}'")

        manifest_policy = str(item.get("manifest_policy", "")).strip()
        if manifest_policy not in VALID_MANIFEST_POLICIES:
            errors.append(f"{eid}: invalid manifest_policy '{manifest_policy}'")

        issue_raw = str(item.get("issue", "")).strip()
        issue_num: int | None = None
        if issue_raw:
            match = _ISSUE_RE.match(issue_raw)
            if match is None:
                errors.append(
                    f"{eid}: issue must match '#<number>', got '{issue_raw}'"
                )
            else:
                issue_num = int(match.group(1))
        elif classification in ISSUE_REQUIRED_CLASSIFICATIONS:
            errors.append(
                f"{eid}: classification '{classification}' requires an open "
                "issue '#NNN'"
            )

        crate = str(item.get("crate", "")).strip()
        symbol = str(item.get("symbol", "")).strip()
        literal_fragment = str(item.get("literal_fragment", ""))
        pattern_tag = str(item.get("pattern_tag", "")).strip()
        file_hint = str(item.get("file_hint", "")).strip()
        if not crate or not symbol:
            errors.append(f"{eid}: 'crate' and 'symbol' are required")
        if not literal_fragment and not pattern_tag:
            errors.append(
                f"{eid}: at least one of 'literal_fragment' or 'pattern_tag' "
                "must be set"
            )

        mfiles_raw = item.get("manifest_files", [])
        if not isinstance(mfiles_raw, list) or not all(
            isinstance(x, str) for x in mfiles_raw
        ):
            errors.append(f"{eid}: 'manifest_files' must be a list of strings")
            mfiles: tuple[str, ...] = ()
        else:
            mfiles = tuple(str(x).strip() for x in mfiles_raw if str(x).strip())

        mroutines_raw = item.get("manifest_routines", [])
        mroutines_list: list[str] = []
        if not isinstance(mroutines_raw, list) or not all(
            isinstance(x, str) for x in mroutines_raw
        ):
            errors.append(
                f"{eid}: 'manifest_routines' must be a list of strings"
            )
        else:
            seen_mr: set[str] = set()
            for raw_mr in mroutines_raw:
                mr = raw_mr.strip()
                if not mr:
                    continue
                up, sep, rk = mr.partition("::")
                up_clean = up.strip()
                rk_clean = rk.strip()
                if not sep or not up_clean or not rk_clean:
                    errors.append(
                        f"{eid}: manifest_routines entry '{mr}' must match "
                        "'<upstream_path>::<routine_key>'"
                    )
                    continue
                norm = f"{up_clean}::{rk_clean}"
                if norm not in seen_mr:
                    seen_mr.add(norm)
                    mroutines_list.append(norm)
        mroutines = tuple(mroutines_list)

        evidence = str(item.get("evidence", "")).strip()
        if classification in EVIDENCE_REQUIRED_CLASSIFICATIONS and not evidence:
            errors.append(
                f"{eid}: classification '{classification}' requires non-empty "
                "'evidence'"
            )

        if classification in ISSUE_REQUIRED_CLASSIFICATIONS:
            if mfiles:
                if (
                    manifest_policy in VALID_MANIFEST_POLICIES
                    and manifest_policy != "must_mark_partial"
                ):
                    errors.append(
                        f"{eid}: classification '{classification}' with "
                        "non-empty manifest_files requires "
                        "manifest_policy='must_mark_partial'"
                    )
                if not mroutines:
                    errors.append(
                        f"{eid}: classification '{classification}' with "
                        "non-empty manifest_files requires non-empty "
                        "'manifest_routines'"
                    )
            elif (
                manifest_policy in VALID_MANIFEST_POLICIES
                and manifest_policy != "not_applicable"
            ):
                errors.append(
                    f"{eid}: classification '{classification}' with empty "
                    "manifest_files requires manifest_policy='not_applicable'"
                )
        elif manifest_policy == "allow_full":
            if classification not in FULL_SAFE_CLASSIFICATIONS:
                allowed = sorted(FULL_SAFE_CLASSIFICATIONS)
                errors.append(
                    f"{eid}: manifest_policy='allow_full' is only valid for "
                    f"{allowed}"
                )
        elif manifest_policy == "not_applicable" and mfiles:
            errors.append(
                f"{eid}: manifest_policy='not_applicable' requires empty "
                "manifest_files"
            )
        elif manifest_policy == "must_mark_partial" and not mfiles:
            errors.append(
                f"{eid}: manifest_policy='must_mark_partial' requires "
                "non-empty manifest_files"
            )

        entries.append(
            DeclarationEntry(
                id=eid,
                crate=crate,
                symbol=symbol,
                literal_fragment=literal_fragment,
                pattern_tag=pattern_tag,
                file_hint=file_hint,
                classification=classification,
                issue=issue_num,
                upstream_ref=str(item.get("upstream_ref", "")).strip(),
                manifest_files=mfiles,
                manifest_policy=manifest_policy,
                notes=str(item.get("notes", "")).strip(),
                manifest_routines=mroutines,
                evidence=evidence,
            )
        )
    return tuple(entries), tuple(errors)


def _match_declaration(
    hit: CodeHit, declarations: Sequence[DeclarationEntry]
) -> DeclarationEntry | None:
    """Find matching declaration entry for a scanned production code hit."""
    candidates: list[DeclarationEntry] = []
    for decl in declarations:
        if decl.crate != hit.crate:
            continue
        if decl.symbol != hit.symbol:
            continue
        if decl.file_hint and decl.file_hint != hit.path:
            continue
        if decl.pattern_tag and decl.pattern_tag != hit.pattern_tag:
            continue
        if decl.literal_fragment:
            frag = _collapse_ws(decl.literal_fragment)
            haystack = f"{_collapse_ws(hit.literal_text)} {hit.context_text}"
            if frag not in haystack:
                continue
        candidates.append(decl)
    if not candidates:
        return None
    # Prefer more specific matches (longer literal_fragment, then file_hint).
    candidates.sort(
        key=lambda d: (
            len(d.literal_fragment),
            1 if d.file_hint else 0,
            1 if d.pattern_tag else 0,
            d.id,
        ),
        reverse=True,
    )
    return candidates[0]


def _resolve_manifest_refs(
    hit_path: str,
    decl: DeclarationEntry | None,
    combined_routines: tuple[str, ...],
    by_rust: dict[str, list[ManifestRef]],
    by_upstream: dict[str, ManifestRef],
) -> tuple[ManifestRef, ...]:
    refs: dict[str, ManifestRef] = {}
    if decl is None or not decl.manifest_files:
        for ref in by_rust.get(hit_path, ()):
            refs[ref.upstream_path] = ref
    if decl is not None:
        for up in decl.manifest_files:
            if up in by_upstream:
                refs[up] = by_upstream[up]
    for mr in combined_routines:
        up, sep, _ = mr.partition("::")
        if sep and up in by_upstream:
            refs[up] = by_upstream[up]
    return tuple(refs[k] for k in sorted(refs))


def analyze_repo(repo_root: pathlib.Path) -> InventoryReport:
    """Scan workspace Rust files, validate declarations, and check manifests."""
    (
        code_hits,
        comment_hits,
        scanned_files,
        test_files_excluded,
        test_hits_excluded,
    ) = _scan_workspace(repo_root)
    declarations, decl_errors_list = load_declarations(repo_root)
    manifest, inventory = _load_port_manifest_and_inventory(repo_root)
    if manifest is not None:
        valid_routine_map_keys, by_rust_rm = _index_routine_map(manifest)
    else:
        valid_routine_map_keys = set()
        by_rust_rm = {}

    active_hits: list[
        tuple[CodeHit, DeclarationEntry | None, tuple[str, ...]]
    ] = []
    live_unported_routines: set[tuple[str, str]] = set()
    suppressed_tier2_count = 0
    for hit in code_hits:
        if hit.tier == "tier2_suppressed":
            suppressed_tier2_count += 1
            continue
        decl = _match_declaration(hit, declarations)
        direct_matches = _direct_routine_matches(
            hit.path, hit.symbol, by_rust_rm
        )
        if decl is not None:
            combined = tuple(
                sorted(set(decl.manifest_routines) | set(direct_matches))
            )
            if decl.classification in ISSUE_REQUIRED_CLASSIFICATIONS:
                for mr in combined:
                    up, sep, rk = mr.partition("::")
                    if sep and up and rk:
                        live_unported_routines.add((up, rk))
        else:
            combined = direct_matches
        active_hits.append((hit, decl, combined))

    by_rust, by_upstream = _load_manifest_status_index(
        repo_root,
        unported_routines=live_unported_routines,
        manifest=manifest,
        inventory=inventory,
    )

    cited_issues = sorted(
        {d.issue for d in declarations if d.issue is not None}
    )
    snapshot_path = (
        repo_root / "benchmarks" / "dashboard" / "github_snapshot.json"
    )
    issue_states: dict[int, str] = {}
    snapshot_errors: list[str] = []
    if snapshot_path.is_file():
        issue_states = gap_markers.load_issue_states(
            repo_root, extra_issue_numbers=cited_issues
        )
    elif cited_issues:
        snapshot_errors.append(
            "Missing benchmarks/dashboard/github_snapshot.json for cited issues"
        )

    decl_errors = list(decl_errors_list)
    inv_files = (
        inventory.get("files", {}) if isinstance(inventory, dict) else {}
    )
    for entry in declarations:
        if entry.issue is not None and snapshot_path.is_file():
            state = issue_states.get(entry.issue)
            if state is None:
                snapshot_errors.append(
                    f"{entry.id}: cited issue #{entry.issue} missing from "
                    "github_snapshot.json"
                )
            elif (
                state == "closed"
                and entry.classification not in CLOSED_ALLOWED_CLASSIFICATIONS
            ):
                snapshot_errors.append(
                    f"{entry.id}: cited issue #{entry.issue} is closed "
                    f"(forbidden for classification '{entry.classification}')"
                )
        for up in entry.manifest_files:
            if by_upstream and up not in by_upstream:
                decl_errors.append(
                    f"{entry.id}: manifest_files entry '{up}' not found in "
                    "port_manifest"
                )
        for mr in entry.manifest_routines:
            up, sep, rk = mr.partition("::")
            if not sep or not up or not rk:
                continue
            if (
                valid_routine_map_keys
                and (up, rk) not in valid_routine_map_keys
            ):
                decl_errors.append(
                    f"{entry.id}: manifest_routines entry '{mr}' not found in "
                    "port_manifest routine_map"
                )
            if inventory is not None:
                rec = inv_files.get(up)
                routines = (
                    rec.get("routines", []) if isinstance(rec, dict) else []
                )
                if not routines or not routine_gate.match_routines(
                    rk, routines
                ):
                    decl_errors.append(
                        f"{entry.id}: manifest_routines entry '{mr}' not found "
                        "in routine_inventory.json"
                    )

    matched_branches: list[MatchedBranch] = []
    undeclared: list[CodeHit] = []
    full_mismatches: list[MatchedBranch] = []
    used_decl_ids: set[str] = set()

    for hit, decl, combined in active_hits:
        refs = _resolve_manifest_refs(
            hit.path, decl, combined, by_rust, by_upstream
        )
        full_refs = [r for r in refs if r.status == "full"]

        if decl is None:
            undeclared.append(hit)
            mb = MatchedBranch(
                path=hit.path,
                line=hit.line,
                crate=hit.crate,
                symbol=hit.symbol,
                pattern_tag=hit.pattern_tag,
                snippet=hit.snippet,
                is_unwired=hit.is_unwired,
                declaration_id="",
                classification="undeclared",
                issue=None,
                issue_state="untracked",
                manifest_policy="none",
                manifest_refs=refs,
                is_full_mismatch=bool(full_refs),
                status_reason="undeclared branch",
                manifest_routines=combined,
            )
            matched_branches.append(mb)
            if full_refs:
                full_mismatches.append(mb)
            continue

        used_decl_ids.add(decl.id)
        issue_state = (
            issue_states.get(decl.issue, "missing")
            if decl.issue is not None
            else "none"
        )
        is_full_mismatch = False
        reason = "ok"
        if decl.classification == "resolved":
            is_full_mismatch = bool(full_refs)
            reason = "resolved declaration still hits active Rust code"
            decl_errors.append(
                f"{decl.id}: classification='resolved' still matches "
                f"{hit.path}:{hit.line}"
            )
        elif full_refs:
            if decl.manifest_policy == "must_mark_partial":
                is_full_mismatch = True
                reason = "manifest_policy=must_mark_partial while manifest=full"
            elif decl.manifest_policy == "not_applicable":
                is_full_mismatch = True
                reason = "not_applicable conflicts with full manifest"
            elif decl.manifest_policy == "allow_full":
                if decl.classification not in FULL_SAFE_CLASSIFICATIONS:
                    is_full_mismatch = True
                    reason = (
                        f"manifest_policy=allow_full requires safe "
                        f"classification, got '{decl.classification}'"
                    )

        mb = MatchedBranch(
            path=hit.path,
            line=hit.line,
            crate=hit.crate,
            symbol=hit.symbol,
            pattern_tag=hit.pattern_tag,
            snippet=hit.snippet,
            is_unwired=hit.is_unwired,
            declaration_id=decl.id,
            classification=decl.classification,
            issue=decl.issue,
            issue_state=issue_state,
            manifest_policy=decl.manifest_policy,
            manifest_refs=refs,
            is_full_mismatch=is_full_mismatch,
            status_reason=reason,
            manifest_routines=combined,
        )
        matched_branches.append(mb)
        if is_full_mismatch:
            full_mismatches.append(mb)

    matched_branches.sort(
        key=lambda mb: (
            mb.path,
            mb.symbol,
            mb.declaration_id,
            mb.pattern_tag,
            mb.snippet,
        )
    )
    full_mismatches.sort(
        key=lambda mb: (
            mb.path,
            mb.symbol,
            mb.declaration_id,
            mb.pattern_tag,
            mb.snippet,
        )
    )
    stale_declarations = [
        d.id
        for d in declarations
        if d.classification != "resolved" and d.id not in used_decl_ids
    ]
    stale_comment_hits = sorted(
        (c for c in comment_hits if c.is_stale_comment),
        key=lambda ch: (ch.path, ch.symbol, ch.pattern_tag, ch.snippet),
    )

    return InventoryReport(
        scanned_files=scanned_files,
        test_files_excluded=test_files_excluded,
        test_hits_excluded=test_hits_excluded,
        suppressed_tier2_count=suppressed_tier2_count,
        branches=tuple(matched_branches),
        undeclared=tuple(undeclared),
        full_mismatches=tuple(full_mismatches),
        comment_hits=tuple(comment_hits),
        stale_comment_hits=tuple(stale_comment_hits),
        stale_declarations=tuple(sorted(stale_declarations)),
        declaration_errors=tuple(sorted(set(decl_errors))),
        snapshot_errors=tuple(sorted(set(snapshot_errors))),
        declarations=declarations,
    )


def gate_errors(
    report: InventoryReport,
    *,
    fail_on_full_mismatch: bool = False,
) -> list[str]:
    """Collect blocking errors for `--check` and `--fail-on-full-mismatch`."""
    errors: list[str] = []
    errors.extend(report.declaration_errors)
    errors.extend(report.snapshot_errors)
    for hit in report.undeclared:
        errors.append(
            f"undeclared branch [{hit.tier}] {hit.path}:{hit.line} "
            f"({hit.crate}::{hit.symbol}) [{hit.pattern_tag}]: {hit.snippet}"
        )
    for did in report.stale_declarations:
        errors.append(f"stale declaration '{did}' matched 0 code sites")
    if fail_on_full_mismatch:
        for mb in report.full_mismatches:
            refs = ", ".join(
                r.upstream_path for r in mb.manifest_refs if r.status == "full"
            )
            errors.append(
                f"full-manifest mismatch {mb.path}:{mb.line} "
                f"({mb.symbol}): {mb.status_reason} [{refs}]"
            )
    return errors


def _toml_quote(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )
    return f'"{escaped}"'


def render_toml(report: InventoryReport) -> str:
    """Render deterministic, timestamp-free ``unported_branches.toml``."""
    cls_counts: dict[str, int] = {}
    for mb in report.branches:
        cls_counts[mb.classification] = cls_counts.get(mb.classification, 0) + 1

    unmapped_or_unwired = sum(
        1
        for mb in report.branches
        if mb.classification in {"unported_branch", "declared_unsupported"}
        and (mb.is_unwired or not mb.manifest_refs)
    )
    lines: list[str] = [
        "# GENERATED BY scripts/audit/render_unported_branches.py --write "
        "(#1736). DO NOT EDIT.",
        "# Timestamp-free inventory of non-test Rust unported/unsupported "
        "branches.",
        "",
        "[summary]",
        "schema_version = 1",
        f"scanned_rust_files = {report.scanned_files}",
        f"test_files_excluded = {report.test_files_excluded}",
        f"test_hits_excluded = {report.test_hits_excluded}",
        f"suppressed_tier2_hits = {report.suppressed_tier2_count}",
        f"tracked_branch_hits = {len(report.branches)}",
        f"undeclared_hits = {len(report.undeclared)}",
        f"full_mismatches = {len(report.full_mismatches)}",
        f"unmapped_or_unwired = {unmapped_or_unwired}",
        f"unported_branch = {cls_counts.get('unported_branch', 0)}",
        f"declared_unsupported = {cls_counts.get('declared_unsupported', 0)}",
        f"deferred_scope = {cls_counts.get('deferred_scope', 0)}",
        f"api_subset = {cls_counts.get('api_subset', 0)}",
        f"upstream_faithful = {cls_counts.get('upstream_faithful', 0)}",
        f"stale_scaffolding = {cls_counts.get('stale_scaffolding', 0)}",
        f"comment_hits = {len(report.comment_hits)}",
        f"stale_comments = {len(report.stale_comment_hits)}",
        "",
    ]

    for mb in report.branches:
        fallback_id = f"undeclared::{mb.path}::{mb.symbol}"
        branch_id = mb.declaration_id or fallback_id
        mismatch_s = "true" if mb.is_full_mismatch else "false"
        issue_str = f"#{mb.issue}" if mb.issue is not None else ""
        manifest_list = ", ".join(
            _toml_quote(f"{r.upstream_path} ({r.status})")
            for r in mb.manifest_refs
        )
        routine_list = ", ".join(_toml_quote(mr) for mr in mb.manifest_routines)
        lines.extend(
            [
                "[[branches]]",
                f"id = {_toml_quote(branch_id)}",
                f"crate = {_toml_quote(mb.crate)}",
                f"path = {_toml_quote(mb.path)}",
                f"symbol = {_toml_quote(mb.symbol)}",
                f"pattern_tag = {_toml_quote(mb.pattern_tag)}",
                f"classification = {_toml_quote(mb.classification)}",
                f"issue = {_toml_quote(issue_str)}",
                f"issue_state = {_toml_quote(mb.issue_state)}",
                f"manifest_policy = {_toml_quote(mb.manifest_policy)}",
                f"manifest_refs = [{manifest_list}]",
                f"manifest_routines = [{routine_list}]",
                f"is_unwired = {'true' if mb.is_unwired else 'false'}",
                f"is_full_mismatch = {mismatch_s}",
                f"status_reason = {_toml_quote(mb.status_reason)}",
                f"snippet = {_toml_quote(mb.snippet)}",
                "",
            ]
        )

    for ch in report.stale_comment_hits:
        lines.extend(
            [
                "[[stale_comments]]",
                f"path = {_toml_quote(ch.path)}",
                f"crate = {_toml_quote(ch.crate)}",
                f"symbol = {_toml_quote(ch.symbol)}",
                f"pattern_tag = {_toml_quote(ch.pattern_tag)}",
                f"is_unwired = {'true' if ch.is_unwired else 'false'}",
                f"snippet = {_toml_quote(ch.snippet)}",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("`", "'")


def render_markdown(report: InventoryReport) -> str:
    """Render deterministic ``notes/audit/unported_branches.md``."""
    cls_counts: dict[str, int] = {}
    for mb in report.branches:
        cls_counts[mb.classification] = cls_counts.get(mb.classification, 0) + 1

    n_unported = cls_counts.get("unported_branch", 0)
    n_decl_unsup = cls_counts.get("declared_unsupported", 0)
    n_deferred = cls_counts.get("deferred_scope", 0)
    n_subset = cls_counts.get("api_subset", 0)
    n_faithful = cls_counts.get("upstream_faithful", 0)
    n_stale = cls_counts.get("stale_scaffolding", 0)
    n_cmts = len(report.comment_hits)
    n_stale_cmts = len(report.stale_comment_hits)

    lines: list[str] = [
        "<!-- GENERATED BY scripts/audit/render_unported_branches.py --write "
        "(#1736). DO NOT EDIT. -->",
        "# Unported-Branch Inventory and Manifest Audit (#1736)",
        "",
        "## Summary",
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Scanned Rust files | {report.scanned_files} |",
        f"| Excluded test files | {report.test_files_excluded} |",
        f"| Excluded test pattern hits | {report.test_hits_excluded} |",
        f"| Suppressed Tier-2 hits | {report.suppressed_tier2_count} |",
        f"| Tracked code branch hits | {len(report.branches)} |",
        f"| Undeclared Tier-1/Tier-2 hits | {len(report.undeclared)} |",
        f"| Full-manifest contradictions | {len(report.full_mismatches)} |",
        f"| `unported_branch` hits | {n_unported} |",
        f"| `declared_unsupported` hits | {n_decl_unsup} |",
        f"| `deferred_scope` hits | {n_deferred} |",
        f"| `api_subset` hits | {n_subset} |",
        f"| `upstream_faithful` hits | {n_faithful} |",
        f"| `stale_scaffolding` hits | {n_stale} |",
        f"| Comment hits (stale comments) | {n_cmts} ({n_stale_cmts}) |",
        "",
        "## Tracked Production Code Branches",
        "",
        "| ID | Location | Symbol | Class | Issue | Policy | Manifest |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for mb in report.branches:
        loc = f"`{mb.path}`"
        issue_txt = (
            f"#{mb.issue} ({mb.issue_state})"
            if mb.issue is not None
            else "none"
        )
        m_status = (
            ", ".join(f"{r.upstream_path}:{r.status}" for r in mb.manifest_refs)
            if mb.manifest_refs
            else "unmapped"
        )
        lines.append(
            f"| `{_md_escape(mb.declaration_id or 'undeclared')}` | {loc} | "
            f"`{_md_escape(mb.symbol)}` | `{mb.classification}` | "
            f"{_md_escape(issue_txt)} | `{mb.manifest_policy}` | "
            f"{_md_escape(m_status)} |"
        )

    lines.extend(["", "## Full-Manifest Contradictions", ""])
    if report.full_mismatches:
        lines.extend(
            [
                "| Location | Symbol | Reason | Full Manifest Refs |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for mb in report.full_mismatches:
            refs = ", ".join(
                r.upstream_path for r in mb.manifest_refs if r.status == "full"
            )
            lines.append(
                f"| `{mb.path}` | `{_md_escape(mb.symbol)}` | "
                f"{_md_escape(mb.status_reason)} | `{_md_escape(refs)}` |"
            )
    else:
        lines.append("None.")

    lines.extend(["", "## Advisory Stale Scaffolding & Comments", ""])
    stale_code = [
        mb for mb in report.branches if mb.classification == "stale_scaffolding"
    ]
    lines.append(f"- **Stale scaffolding code hits:** {len(stale_code)}")
    for mb in stale_code:
        lines.append(
            f"  - `{mb.path}` (`{mb.symbol}`): `{_md_escape(mb.snippet)}`"
        )
    lines.append(
        f"- **Advisory stale comment hits:** {len(report.stale_comment_hits)}"
    )
    for ch in report.stale_comment_hits:
        lines.append(
            f"  - `{ch.path}` (`{ch.symbol}`): `{_md_escape(ch.snippet)}`"
        )
    lines.append("")
    return "\n".join(lines)
