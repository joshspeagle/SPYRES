#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify routine-level migration-map test evidence via per-test llvm-cov.

Selects claimed ``status = "ported"`` routine rows from
``benchmarks/migration_map/routines.toml`` (rows added or modified relative to
``--base`` and/or matching ``--mesa-prefix``), builds instrumented test
binaries once per crate with ``cargo llvm-cov show-env``, runs each unique
test binary entry in isolation with its own ``LLVM_PROFILE_FILE``, and checks
that every claimed Rust function body span executes at least one instrumented
line (``DA:<line>,<hits>`` with ``hits > 0``).

Usage:
    python3 scripts/audit/verify_routine_evidence_cov.py \\
        --base 81fee3ef1 \\
        --target-dir /path/to/cov-target \\
        --out notes/audit/routine_evidence_cov_gyre_2058.tsv
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Sequence

DEFAULT_ROUTINES_REL = pathlib.Path("benchmarks/migration_map/routines.toml")
TSV_HEADER = (
    "mesa_name",
    "rust_target",
    "evidence",
    "test_binary",
    "body_span",
    "exec_lines",
    "hit_lines",
    "max_hits",
    "status",
)
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*")
_RUST_KEYWORDS = frozenset(
    {
        "async",
        "const",
        "crate",
        "extern",
        "fn",
        "impl",
        "in",
        "mod",
        "pub",
        "self",
        "super",
        "unsafe",
        "where",
    }
)


@dataclasses.dataclass(frozen=True)
class ClaimRow:
    """One routine evidence claim selected from ``routines.toml``."""

    mesa_name: str
    rust_target: str
    evidence: str
    crate_name: str
    test_path: str
    file_rel: str
    symbols: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Token:
    """Minimal Rust lexical token retaining its 1-based line number."""

    kind: str
    value: str
    line: int


@dataclasses.dataclass(frozen=True)
class FnSpan:
    """Resolved Rust function body line span (1-based inclusive)."""

    symbol: str
    impl_type: str | None
    body_start: int
    body_end: int
    in_cfg_test: bool


@dataclasses.dataclass(frozen=True)
class TestBinary:
    """Instrumented Cargo test executable metadata."""

    label: str
    exe_path: pathlib.Path
    target_name: str


@dataclasses.dataclass(frozen=True)
class CovResultRow:
    """One deterministic TSV output row."""

    mesa_name: str
    rust_target: str
    evidence: str
    test_binary: str
    body_span: str
    exec_lines: int
    hit_lines: int
    max_hits: int
    status: str

    def to_tsv_line(self) -> str:
        """Render this result row as a single TSV line."""
        return "\t".join(
            [
                self.mesa_name,
                self.rust_target,
                self.evidence,
                self.test_binary,
                self.body_span,
                str(self.exec_lines),
                str(self.hit_lines),
                str(self.max_hits),
                self.status,
            ]
        )


def _default_repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def _tokenize_rust(source: str) -> list[Token]:
    """Tokenize Rust source while skipping comments, strings, and chars."""
    tokens: list[Token] = []
    n = len(source)
    i = 0
    line = 1
    while i < n:
        ch = source[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch.isspace():
            i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "\n":
                    line += 1
                    i += 1
                elif source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        # Raw string literals: r"...", br"...", r#"..."#, cr#"..."#.
        if ch in ("r", "b", "c"):
            j = i
            if ch in ("b", "c") and j + 1 < n and source[j + 1] == "r":
                j += 1
            if source[j] == "r":
                k = j + 1
                hashes = 0
                while k < n and source[k] == "#":
                    hashes += 1
                    k += 1
                if k < n and source[k] == '"':
                    i = k + 1
                    closer = '"' + ("#" * hashes)
                    while i < n and not source.startswith(closer, i):
                        if source[i] == "\n":
                            line += 1
                        i += 1
                    i += len(closer)
                    tokens.append(Token("STR", '""', line))
                    continue
        if ch == '"':
            i += 1
            while i < n:
                if source[i] == "\\":
                    if i + 1 < n and source[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if source[i] == "\n":
                    line += 1
                if source[i] == '"':
                    i += 1
                    break
                i += 1
            tokens.append(Token("STR", '""', line))
            continue
        if ch == "b" and i + 1 < n and source[i + 1] in ('"', "'"):
            quote = source[i + 1]
            i += 2
            while i < n:
                if source[i] == "\\":
                    if i + 1 < n and source[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if source[i] == "\n":
                    line += 1
                if source[i] == quote:
                    i += 1
                    break
                i += 1
            tokens.append(Token("STR", quote * 2, line))
            continue
        if ch == "'":
            # Distinguish char literals ('a', '\n', '{') from lifetimes ('a).
            if i + 2 < n and source[i + 1] != "\\" and source[i + 2] == "'":
                i += 3
                tokens.append(Token("CHAR", "''", line))
                continue
            if i + 1 < n and source[i + 1] == "\\":
                j = i + 2
                while j < n and source[j] != "'" and source[j] != "\n":
                    j += 1
                if j < n and source[j] == "'":
                    i = j + 1
                    tokens.append(Token("CHAR", "''", line))
                    continue
            tokens.append(Token("PUNCT", "'", line))
            i += 1
            continue
        if ch == "#" and i + 1 < n and source[i + 1] == "[":
            tokens.append(Token("ATTR_START", "#[", line))
            i += 2
            continue
        if ch == "#" and i + 2 < n and source[i + 1 : i + 3] == "![":
            tokens.append(Token("ATTR_START", "#![", line))
            i += 3
            continue
        m = _IDENT_RE.match(source[i:])
        if m is not None:
            word = m.group(0)
            tokens.append(Token("IDENT", word, line))
            i += len(word)
            continue
        if source.startswith("::", i):
            tokens.append(Token("PUNCT", "::", line))
            i += 2
            continue
        if source.startswith("->", i):
            tokens.append(Token("PUNCT", "->", line))
            i += 2
            continue
        tokens.append(Token("PUNCT", ch, line))
        i += 1
    return tokens


def _match_delim(
    tokens: Sequence[Token], start: int, opener: str, closer: str
) -> int:
    """Return index of matching closing delimiter or raise ``ValueError``."""
    depth = 0
    for idx in range(start, len(tokens)):
        tok = tokens[idx]
        if tok.kind == "PUNCT" and tok.value == opener:
            depth += 1
        elif tok.kind == "PUNCT" and tok.value == closer:
            depth -= 1
            if depth == 0:
                return idx
    raise ValueError(
        f"Unmatched {opener!r} starting at line {tokens[start].line}"
    )


def _extract_impl_type(
    tokens: Sequence[Token], idx: int, brace_idx: int
) -> str:
    """Extract the implementing simple type name from an ``impl`` header."""
    pos = idx + 1
    if (
        pos < brace_idx
        and tokens[pos].kind == "PUNCT"
        and tokens[pos].value == "<"
    ):
        pos = _match_delim(tokens, pos, "<", ">") + 1
    # Scan top-level tokens up to `where` or `{`; if `for` appears, use the
    # type right after `for`.
    angle = 0
    paren = 0
    bracket = 0
    header: list[Token] = []
    for_pos: int | None = None
    for j in range(pos, brace_idx):
        tok = tokens[j]
        if tok.kind == "PUNCT":
            if tok.value == "<":
                angle += 1
            elif tok.value == ">":
                angle = max(0, angle - 1)
            elif tok.value == "(":
                paren += 1
            elif tok.value == ")":
                paren = max(0, paren - 1)
            elif tok.value == "[":
                bracket += 1
            elif tok.value == "]":
                bracket = max(0, bracket - 1)
        if angle == 0 and paren == 0 and bracket == 0:
            if tok.kind == "IDENT" and tok.value == "where":
                break
            if tok.kind == "IDENT" and tok.value == "for":
                for_pos = len(header) + 1
        header.append(tok)
    target = header[for_pos:] if for_pos is not None else header
    # Walk target tokens before `<` and pick the final identifier (handles
    # `crate::foo::Bar<T>`).
    type_name = ""
    depth_a = 0
    for tok in target:
        if tok.kind == "PUNCT" and tok.value == "<":
            depth_a += 1
            continue
        if tok.kind == "PUNCT" and tok.value == ">":
            depth_a = max(0, depth_a - 1)
            continue
        if (
            depth_a == 0
            and tok.kind == "IDENT"
            and tok.value not in _RUST_KEYWORDS
        ):
            type_name = tok.value
    if not type_name:
        raise ValueError(
            f"Could not determine impl target type at line {tokens[idx].line}"
        )
    return type_name


def _attr_is_cfg_test(tokens: Sequence[Token], start: int, end: int) -> bool:
    """Return True when attribute tokens represent ``cfg(test)``."""
    vals = [t.value for t in tokens[start + 1 : end]]
    return vals == ["cfg", "(", "test", ")"]


def _skip_attr(tokens: Sequence[Token], idx: int) -> tuple[int, bool]:
    """Advance past one ``#[...]`` attribute; report whether ``cfg(test)``."""
    depth = 1
    j = idx + 1
    while j < len(tokens) and depth > 0:
        tok = tokens[j]
        if tok.kind == "ATTR_START":
            depth += 1
        elif tok.kind == "PUNCT" and tok.value == "[":
            depth += 1
        elif tok.kind == "PUNCT" and tok.value == "]":
            depth -= 1
        j += 1
    return j, _attr_is_cfg_test(tokens, idx, j - 1)


def _find_item_open_brace(
    tokens: Sequence[Token], start: int
) -> tuple[int, bool]:
    """Return ``(idx, found_brace)`` stopping at top-level ``{`` or ``;``."""
    angle = 0
    paren = 0
    bracket = 0
    for j in range(start, len(tokens)):
        tok = tokens[j]
        if tok.kind == "PUNCT":
            if tok.value == "<":
                angle += 1
            elif tok.value == ">":
                angle = max(0, angle - 1)
            elif tok.value == "(":
                paren += 1
            elif tok.value == ")":
                paren = max(0, paren - 1)
            elif tok.value == "[":
                bracket += 1
            elif tok.value == "]":
                bracket = max(0, bracket - 1)
            elif angle == 0 and paren == 0 and bracket == 0:
                if tok.value == "{":
                    return j, True
                if tok.value == ";":
                    return j, False
    raise ValueError(
        f"Unexpected EOF scanning item starting at line {tokens[start].line}"
    )


def _parse_rust_fn_spans(source: str) -> list[FnSpan]:
    """Parse all Rust function body spans in ``source``."""
    tokens = _tokenize_rust(source)
    lines = source.splitlines()
    spans: list[FnSpan] = []
    # Stack entries: (close_brace_idx, kind, impl_type, in_cfg_test)
    scope_stack: list[tuple[int, str, str | None, bool]] = []
    pending_cfg_test = False
    i = 0
    n = len(tokens)
    while i < n:
        while scope_stack and i > scope_stack[-1][0]:
            scope_stack.pop()
        tok = tokens[i]
        if tok.kind == "ATTR_START":
            next_i, is_cfg_test = _skip_attr(tokens, i)
            if is_cfg_test:
                pending_cfg_test = True
            i = next_i
            continue
        if tok.kind == "PUNCT" and tok.value == ";":
            pending_cfg_test = False
            i += 1
            continue
        if tok.kind == "PUNCT" and tok.value == "}":
            pending_cfg_test = False
            i += 1
            continue

        cur_impl: str | None = None
        cur_cfg_test = pending_cfg_test
        for _, skind, simpl, scfg in scope_stack:
            if skind == "impl":
                cur_impl = simpl
            if scfg:
                cur_cfg_test = True
        in_fn_body = any(skind == "fn" for _, skind, _, _ in scope_stack)

        # Track `mod foo { ... }` blocks (especially `#[cfg(test)] mod tests`).
        if tok.kind == "IDENT" and tok.value == "mod":
            end_idx, has_brace = _find_item_open_brace(tokens, i + 1)
            if has_brace:
                close_idx = _match_delim(tokens, end_idx, "{", "}")
                scope_stack.append((close_idx, "mod", None, cur_cfg_test))
                pending_cfg_test = False
                i = end_idx + 1
                continue
            pending_cfg_test = False
            i = end_idx + 1
            continue

        # Track `impl ... { ... }` items (skip `impl Trait` in fn signatures).
        if tok.kind == "IDENT" and tok.value == "impl":
            end_idx, has_brace = _find_item_open_brace(tokens, i + 1)
            if has_brace:
                impl_type = _extract_impl_type(tokens, i, end_idx)
                close_idx = _match_delim(tokens, end_idx, "{", "}")
                scope_stack.append((close_idx, "impl", impl_type, cur_cfg_test))
                pending_cfg_test = False
                i = end_idx + 1
                continue
            pending_cfg_test = False
            i = end_idx + 1
            continue

        # Parse `fn name... { ... }`.
        if tok.kind == "IDENT" and tok.value == "fn":
            if i + 1 < n and tokens[i + 1].kind == "IDENT":
                fn_name = tokens[i + 1].value
                end_idx, has_brace = _find_item_open_brace(tokens, i + 2)
                if has_brace:
                    close_idx = _match_delim(tokens, end_idx, "{", "}")
                    open_line = tokens[end_idx].line
                    close_line = tokens[close_idx].line
                    body_start = open_line
                    if open_line < close_line and 1 <= open_line <= len(lines):
                        # Exclude signature-only `{` line when nothing else
                        # follows `{` except optional line comment.
                        raw_open = lines[open_line - 1]
                        after_brace = raw_open.rsplit("{", 1)[-1].strip()
                        if not after_brace or after_brace.startswith("//"):
                            body_start = open_line + 1
                    body_end = close_line
                    if body_end > body_start and 1 <= close_line <= len(lines):
                        raw_close = lines[close_line - 1].strip()
                        if raw_close.startswith("}"):
                            body_end = close_line - 1
                    if body_end < body_start:
                        body_start = open_line
                        body_end = close_line
                    fn_impl = None if in_fn_body else cur_impl
                    spans.append(
                        FnSpan(
                            symbol=fn_name,
                            impl_type=fn_impl,
                            body_start=body_start,
                            body_end=body_end,
                            in_cfg_test=cur_cfg_test,
                        )
                    )
                    # Push fn scope so nested `fn` helpers are also discovered
                    # without inheriting enclosing `impl_type`.
                    scope_stack.append((close_idx, "fn", None, cur_cfg_test))
                    pending_cfg_test = False
                    i = end_idx + 1
                    continue
                pending_cfg_test = False
                i = end_idx + 1
                continue

        # Skip parenthesized expressions/signatures so `impl Trait` inside
        # `(x: impl Foo)` or `-> impl Foo` is never misread as an impl block.
        if tok.kind == "PUNCT" and tok.value == "(":
            i = _match_delim(tokens, i, "(", ")") + 1
            continue
        i += 1
    return spans


def _resolve_symbol_span(
    spans: Sequence[FnSpan], rel_path: str, symbol: str
) -> FnSpan:
    """Resolve one Rust symbol (``func`` or ``Type::method``) unambiguously."""
    if "::" in symbol:
        parts = symbol.split("::")
        if len(parts) != 2:
            raise ValueError(
                f"{rel_path}::{symbol}: unsupported multi-segment symbol path"
            )
        type_name, fn_name = parts
        matches = [
            s
            for s in spans
            if not s.in_cfg_test
            and s.impl_type == type_name
            and s.symbol == fn_name
        ]
    else:
        matches = [
            s
            for s in spans
            if not s.in_cfg_test and s.impl_type is None and s.symbol == symbol
        ]
        if not matches:
            matches = [
                s for s in spans if not s.in_cfg_test and s.symbol == symbol
            ]
    if len(matches) != 1:
        raise ValueError(
            f"{rel_path}::{symbol}: expected 1 non-test fn definition, "
            f"found {len(matches)} ({matches})"
        )
    return matches[0]


def _parse_claim_row(raw: dict[str, object]) -> ClaimRow:
    mesa_name = str(raw["mesa_name"])
    rust_target = str(raw["rust_target"])
    evidence = str(raw["evidence"])
    if not evidence.startswith("test:"):
        raise ValueError(
            f"{mesa_name}: unsupported evidence format {evidence!r} "
            "(expected 'test:<crate>::<test_path>')"
        )
    ev_body = evidence[len("test:") :]
    if "::" not in ev_body:
        raise ValueError(f"{mesa_name}: malformed test evidence {evidence!r}")
    crate_name, test_path = ev_body.split("::", 1)
    if "::" not in rust_target:
        raise ValueError(f"{mesa_name}: malformed rust_target {rust_target!r}")
    file_rel, sym_part = rust_target.split("::", 1)
    symbols = tuple(s.strip() for s in sym_part.split("+") if s.strip())
    if not symbols:
        raise ValueError(
            f"{mesa_name}: empty symbol list in rust_target {rust_target!r}"
        )
    return ClaimRow(
        mesa_name=mesa_name,
        rust_target=rust_target,
        evidence=evidence,
        crate_name=crate_name,
        test_path=test_path,
        file_rel=file_rel,
        symbols=symbols,
    )


def _find_call_chain_keys(routines_text: str) -> set[tuple[str, str]]:
    """Return ``(mesa_name, rust_target)`` pairs tagged by ``# call chain:``."""
    keys: set[tuple[str, str]] = set()
    lines = routines_text.splitlines()
    saw_call_chain = False
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("# call chain:"):
            saw_call_chain = True
            i += 1
            continue
        if stripped.startswith("#"):
            i += 1
            continue
        if stripped == "[[rows]]":
            if saw_call_chain:
                j = i + 1
                while j < len(lines):
                    nxt = lines[j].strip()
                    if nxt.startswith("[[") or nxt.startswith("#"):
                        break
                    j += 1
                parsed = tomllib.loads("\n".join(lines[i:j]))["rows"][0]
                keys.add((str(parsed["mesa_name"]), str(parsed["rust_target"])))
            saw_call_chain = False
            i += 1
            continue
        saw_call_chain = False
        i += 1
    return keys


def _load_selected_claims(
    repo_root: pathlib.Path,
    *,
    base_rev: str | None,
    mesa_prefix: str | None,
    call_chain_only: bool,
) -> list[ClaimRow]:
    if not base_rev and not mesa_prefix and not call_chain_only:
        raise ValueError(
            "Pass --base <git-rev>, --mesa-prefix <prefix>, "
            "and/or --call-chain-only"
        )
    routines_path = repo_root / DEFAULT_ROUTINES_REL
    routines_text = routines_path.read_text(encoding="utf-8")
    head_rows_raw = tomllib.loads(routines_text)["rows"]
    call_chain_keys = (
        _find_call_chain_keys(routines_text) if call_chain_only else set()
    )
    base_map: dict[tuple[str, str], dict[str, object]] = {}
    if base_rev:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "show",
                f"{base_rev}:{DEFAULT_ROUTINES_REL.as_posix()}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            rel_posix = DEFAULT_ROUTINES_REL.as_posix()
            raise RuntimeError(
                f"git show {base_rev}:{rel_posix} failed: {proc.stderr.strip()}"
            )
        for row in tomllib.loads(proc.stdout)["rows"]:
            base_map[(str(row["mesa_name"]), str(row["rust_target"]))] = row

    selected: list[ClaimRow] = []
    for raw in head_rows_raw:
        mesa_name = str(raw["mesa_name"])
        rust_target = str(raw["rust_target"])
        if call_chain_only and (mesa_name, rust_target) not in call_chain_keys:
            continue
        if base_rev and base_map.get((mesa_name, rust_target)) == raw:
            continue
        if mesa_prefix and not mesa_name.startswith(mesa_prefix):
            continue
        if str(raw.get("status", "")) != "ported":
            continue
        if str(raw.get("kind", "")) != "routine":
            continue
        selected.append(_parse_claim_row(raw))
    if not selected:
        raise ValueError(
            "No ported routine rows matched the selection filters."
        )
    selected.sort(key=lambda r: (r.mesa_name, r.rust_target, r.evidence))
    return selected


def _find_llvm_tool(tool_name: str) -> pathlib.Path:
    sysroot = subprocess.check_output(
        ["rustc", "--print", "sysroot"], text=True
    ).strip()
    vv = subprocess.check_output(["rustc", "-vV"], text=True)
    host = ""
    for line in vv.splitlines():
        if line.startswith("host: "):
            host = line[len("host: ") :].strip()
            break
    if not host:
        raise RuntimeError("Could not determine rustc host triple")
    tool = pathlib.Path(sysroot) / "lib" / "rustlib" / host / "bin" / tool_name
    if not tool.is_file():
        raise RuntimeError(
            f"Missing {tool_name} at {tool}; install llvm-tools component"
        )
    return tool


def _load_llvm_cov_env(
    repo_root: pathlib.Path, target_dir: pathlib.Path
) -> dict[str, str]:
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    proc = subprocess.run(
        ["cargo", "llvm-cov", "show-env", "--sh", "--no-cfg-coverage"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"cargo llvm-cov show-env failed: {proc.stderr.strip()}"
        )
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line.startswith("export "):
            continue
        assign = line[len("export ") :]
        key, _, val_expr = assign.partition("=")
        parsed = shlex.split(val_expr)
        env[key] = parsed[0] if parsed else ""
    env["CARGO_TARGET_DIR"] = str(target_dir)
    env["CARGO_LLVM_COV_TARGET_DIR"] = str(target_dir)
    env["CARGO_LLVM_COV_BUILD_DIR"] = str(target_dir)
    env.setdefault("RAYON_NUM_THREADS", "4")
    return env


def _build_crate_test_binaries(
    repo_root: pathlib.Path,
    crate_name: str,
    env: dict[str, str],
    *,
    release: bool,
) -> list[TestBinary]:
    cmd = [
        "cargo",
        "test",
        "--no-run",
        "--message-format=json",
        "-p",
        crate_name,
        "-j",
        "4",
    ]
    if release:
        cmd.append("--release")
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"cargo test --no-run -p {crate_name} failed:\n"
            f"{proc.stderr.strip()}"
        )
    bins: list[TestBinary] = []
    seen_paths: set[pathlib.Path] = set()
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact":
            continue
        exe = msg.get("executable")
        profile = msg.get("profile") or {}
        if not exe or not profile.get("test"):
            continue
        exe_path = pathlib.Path(exe)
        if exe_path in seen_paths:
            continue
        seen_paths.add(exe_path)
        target = msg.get("target") or {}
        target_name = str(target.get("name", exe_path.stem))
        kinds = target.get("kind") or []
        label = f"{target_name}:lib" if "lib" in kinds else target_name
        bins.append(
            TestBinary(label=label, exe_path=exe_path, target_name=target_name)
        )
    if not bins:
        raise RuntimeError(f"No test executables built for crate {crate_name}")
    return bins


def _list_tests(exe_path: pathlib.Path) -> list[str]:
    proc = subprocess.run(
        [str(exe_path), "--list", "--format=terse"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{exe_path} --list failed: {proc.stderr.strip()}")
    tests: list[str] = []
    for line in proc.stdout.splitlines():
        if line.endswith(": test"):
            tests.append(line[: -len(": test")])
    return tests


def _resolve_test_targets(
    crate_bins: dict[str, list[TestBinary]],
    unique_evidence: Sequence[tuple[str, str, str]],
) -> dict[str, tuple[TestBinary, str]]:
    """Map each ``evidence`` string to one ``(TestBinary, test_name)``."""
    listed: dict[pathlib.Path, list[str]] = {}
    for bins in crate_bins.values():
        for tb in bins:
            listed[tb.exe_path] = _list_tests(tb.exe_path)

    resolved: dict[str, tuple[TestBinary, str]] = {}
    for evidence, crate_name, test_path in unique_evidence:
        exact_matches: list[tuple[TestBinary, str]] = []
        prefixed_matches: list[tuple[TestBinary, str]] = []
        for tb in crate_bins[crate_name]:
            for tname in listed[tb.exe_path]:
                if tname == test_path:
                    exact_matches.append((tb, tname))
                elif f"{tb.target_name}::{tname}" == test_path:
                    prefixed_matches.append((tb, tname))
        matches = exact_matches if exact_matches else prefixed_matches
        if len(matches) != 1:
            raise RuntimeError(
                f"{evidence}: expected 1 test match in crate {crate_name}, "
                f"found {len(matches)}: {[(m[0].label, m[1]) for m in matches]}"
            )
        resolved[evidence] = matches[0]
    return resolved


def _parse_lcov(lcov_text: str) -> dict[pathlib.Path, dict[int, int]]:
    """Parse LCOV output into ``{resolved_source_path: {line: hits}}``."""
    data: dict[pathlib.Path, dict[int, int]] = {}
    cur_file: pathlib.Path | None = None
    for raw in lcov_text.splitlines():
        if raw.startswith("SF:"):
            cur_file = pathlib.Path(raw[3:]).resolve()
            data.setdefault(cur_file, {})
        elif raw.startswith("DA:") and cur_file is not None:
            parts = raw[3:].split(",")
            line_no = int(parts[0])
            hits = int(parts[1])
            prev = data[cur_file].get(line_no, 0)
            data[cur_file][line_no] = prev + hits
        elif raw == "end_of_record":
            cur_file = None
    return data


def _run_test_coverage(
    idx: int,
    tb: TestBinary,
    test_name: str,
    claimed_files: Sequence[pathlib.Path],
    tmpdir: pathlib.Path,
    llvm_profdata: pathlib.Path,
    llvm_cov: pathlib.Path,
    base_env: dict[str, str],
) -> dict[pathlib.Path, dict[int, int]]:
    profraw = tmpdir / f"{idx}.profraw"
    profdata = tmpdir / f"{idx}.profdata"
    env = dict(base_env)
    env["LLVM_PROFILE_FILE"] = str(profraw)
    proc = subprocess.run(
        [str(tb.exe_path), "--exact", test_name],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Test {tb.label}::{test_name} failed (exit {proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
    if "1 passed;" not in proc.stdout:
        raise RuntimeError(
            f"Test {tb.label}::{test_name} did not report '1 passed;':\n"
            f"{proc.stdout}"
        )
    if not profraw.is_file():
        raise RuntimeError(
            f"Missing profraw output {profraw} for {tb.label}::{test_name}"
        )
    merge_proc = subprocess.run(
        [
            str(llvm_profdata),
            "merge",
            "-sparse",
            str(profraw),
            "-o",
            str(profdata),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if merge_proc.returncode != 0:
        raise RuntimeError(
            f"llvm-profdata merge failed: {merge_proc.stderr.strip()}"
        )
    cov_cmd = [
        str(llvm_cov),
        "export",
        "--format=lcov",
        f"--instr-profile={profdata}",
        str(tb.exe_path),
        *[str(p) for p in claimed_files],
    ]
    cov_proc = subprocess.run(
        cov_cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if cov_proc.returncode != 0:
        raise RuntimeError(
            f"llvm-cov export failed for {tb.label}::{test_name}: "
            f"{cov_proc.stderr.strip()}"
        )
    return _parse_lcov(cov_proc.stdout)


def _evaluate_claims(
    repo_root: pathlib.Path,
    target_dir: pathlib.Path,
    claims: Sequence[ClaimRow],
    *,
    release: bool,
) -> list[CovResultRow]:
    # 1. Resolve every Rust symbol body span before spending time compiling.
    parsed_files: dict[str, list[FnSpan]] = {}
    claim_spans: list[tuple[ClaimRow, list[FnSpan]]] = []
    for claim in claims:
        if claim.file_rel not in parsed_files:
            full_path = repo_root / claim.file_rel
            if not full_path.is_file():
                raise FileNotFoundError(
                    f"{claim.mesa_name}: missing Rust source {claim.file_rel}"
                )
            parsed_files[claim.file_rel] = _parse_rust_fn_spans(
                full_path.read_text(encoding="utf-8")
            )
        spans = [
            _resolve_symbol_span(
                parsed_files[claim.file_rel], claim.file_rel, sym
            )
            for sym in claim.symbols
        ]
        claim_spans.append((claim, spans))

    # 2. Build instrumented test binaries once per crate.
    llvm_profdata = _find_llvm_tool("llvm-profdata")
    llvm_cov = _find_llvm_tool("llvm-cov")
    cov_env = _load_llvm_cov_env(repo_root, target_dir)
    crates = sorted({c.crate_name for c in claims})
    crate_bins: dict[str, list[TestBinary]] = {
        crate: _build_crate_test_binaries(
            repo_root, crate, cov_env, release=release
        )
        for crate in crates
    }

    # 3. Resolve each unique test evidence entry unambiguously.
    unique_ev = sorted(
        {(c.evidence, c.crate_name, c.test_path) for c in claims}
    )
    ev_targets = _resolve_test_targets(crate_bins, unique_ev)

    # 4. Run each unique test isolated and export LCOV for its claimed files.
    files_by_ev: dict[str, list[pathlib.Path]] = {}
    for claim in claims:
        abs_file = (repo_root / claim.file_rel).resolve()
        bucket = files_by_ev.setdefault(claim.evidence, [])
        if abs_file not in bucket:
            bucket.append(abs_file)

    lcov_by_ev: dict[str, dict[pathlib.Path, dict[int, int]]] = {}
    with tempfile.TemporaryDirectory() as tmp_str:
        tmpdir = pathlib.Path(tmp_str)
        for idx, (evidence, _, _) in enumerate(unique_ev):
            tb, test_name = ev_targets[evidence]
            lcov_by_ev[evidence] = _run_test_coverage(
                idx=idx,
                tb=tb,
                test_name=test_name,
                claimed_files=sorted(files_by_ev[evidence]),
                tmpdir=tmpdir,
                llvm_profdata=llvm_profdata,
                llvm_cov=llvm_cov,
                base_env=cov_env,
            )

    # 5. Evaluate every claim against its resolved body span(s).
    results: list[CovResultRow] = []
    for claim, spans in claim_spans:
        tb, _ = ev_targets[claim.evidence]
        abs_file = (repo_root / claim.file_rel).resolve()
        line_hits = lcov_by_ev[claim.evidence].get(abs_file, {})
        span_labels: list[str] = []
        total_exec = 0
        total_hit = 0
        max_hits = 0
        any_no_exec = False
        any_unreached = False
        for sp in spans:
            span_labels.append(f"{sp.body_start}-{sp.body_end}")
            exec_lines = 0
            hit_lines = 0
            for ln in range(sp.body_start, sp.body_end + 1):
                if ln not in line_hits:
                    continue
                hits = line_hits[ln]
                exec_lines += 1
                if hits > 0:
                    hit_lines += 1
                    if hits > max_hits:
                        max_hits = hits
            total_exec += exec_lines
            total_hit += hit_lines
            if exec_lines == 0:
                any_no_exec = True
            elif hit_lines == 0:
                any_unreached = True
        if any_no_exec:
            status = "NO_EXEC_LINES"
        elif any_unreached:
            status = "UNREACHED"
        else:
            status = "HIT"
        results.append(
            CovResultRow(
                mesa_name=claim.mesa_name,
                rust_target=claim.rust_target,
                evidence=claim.evidence,
                test_binary=tb.label,
                body_span="+".join(span_labels),
                exec_lines=total_exec,
                hit_lines=total_hit,
                max_hits=max_hits,
                status=status,
            )
        )
    return results


def _render_tsv(rows: Sequence[CovResultRow]) -> str:
    lines = ["\t".join(TSV_HEADER)]
    lines.extend(r.to_tsv_line() for r in rows)
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check per-test llvm-cov body-line reachability for claimed "
            "routine evidence rows in benchmarks/migration_map/routines.toml."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=None,
        help="Repository root directory (defaults to script's repo root).",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="Git revision; select rows added or modified relative to --base.",
    )
    parser.add_argument(
        "--mesa-prefix",
        default=None,
        help="Restrict selection to mesa_name values with this prefix.",
    )
    parser.add_argument(
        "--call-chain-only",
        action="store_true",
        help=(
            "Select only rows directly preceded by a '# call chain:' comment "
            "in benchmarks/migration_map/routines.toml."
        ),
    )
    parser.add_argument(
        "--target-dir",
        type=pathlib.Path,
        required=True,
        help="Dedicated CARGO_TARGET_DIR for instrumented llvm-cov builds.",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Build instrumented test binaries in release profile.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Output TSV path (relative to --repo-root or absolute).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail non-zero if any row is not HIT or if --out differs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit status."""
    args = _build_parser().parse_args(argv)
    repo_root = (
        args.repo_root.resolve()
        if args.repo_root is not None
        else _default_repo_root()
    )
    target_dir = args.target_dir.resolve()
    out_path: pathlib.Path | None = None
    if args.out is not None:
        out_path = args.out if args.out.is_absolute() else repo_root / args.out

    claims = _load_selected_claims(
        repo_root,
        base_rev=args.base,
        mesa_prefix=args.mesa_prefix,
        call_chain_only=bool(args.call_chain_only),
    )
    rows = _evaluate_claims(
        repo_root,
        target_dir,
        claims,
        release=bool(args.release),
    )
    tsv_text = _render_tsv(rows)
    hits = sum(1 for r in rows if r.status == "HIT")
    unreached = [r for r in rows if r.status == "UNREACHED"]
    no_exec = [r for r in rows if r.status == "NO_EXEC_LINES"]

    print(
        f"Routine evidence coverage: total={len(rows)} "
        f"HIT={hits} UNREACHED={len(unreached)} NO_EXEC_LINES={len(no_exec)}"
    )
    for row in unreached:
        print(
            f"UNREACHED: {row.mesa_name} | {row.rust_target} | "
            f"{row.evidence} | span={row.body_span} exec={row.exec_lines}",
            file=sys.stderr,
        )
    for row in no_exec:
        print(
            f"NO_EXEC_LINES: {row.mesa_name} | {row.rust_target} | "
            f"{row.evidence} | span={row.body_span}",
            file=sys.stderr,
        )

    if args.check:
        failed = False
        if out_path is not None:
            if not out_path.is_file():
                print(
                    f"ERROR: missing TSV file: {out_path}",
                    file=sys.stderr,
                )
                failed = True
            else:
                existing = out_path.read_text(encoding="utf-8")
                if existing != tsv_text:
                    print(
                        f"ERROR: TSV differs from disk: {out_path}",
                        file=sys.stderr,
                    )
                    failed = True
        if unreached or no_exec:
            failed = True
        return 1 if failed else 0

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(tsv_text, encoding="utf-8")
    else:
        sys.stdout.write(tsv_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
