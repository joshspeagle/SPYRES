#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check that ``crates/spyres-*`` sources contain zero test-case names.

Implements the CI check specified in ``docs/design/rust-extras-loading.md``
(Section 6, ``#148``, ``#2002``):

1. Scans non-test Rust source files under ``crates/spyres-*/src/**/*.rs``
   (excluding ``src/unit_tests/``, ``tests.rs``, ``unit_tests.rs``,
   ``*_tests.rs``, and ``#[cfg(test)]`` items) after stripping comments.
2. Flags any quoted string literal matching a manifest ``<case>``,
   ``<suite>/<case>``, or containing ``test_suite/<case>`` from
   ``benchmarks/history_harness/case_manifest.toml`` (106 entries).
3. Allows only explicit MESA namelist control-name collisions checked
   against ``crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt``, and
   fails if any allowlist entry is stale (matches zero files).
4. Fails if any ``crates/spyres-*/Cargo.toml`` depends on ``examples/extras``.

Usage:
    python scripts/audit/check_no_crate_case_names.py --check
    python scripts/audit/check_no_crate_case_names.py --check --json
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import pathlib
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_REL = "benchmarks/history_harness/case_manifest.toml"
DEFAULT_NAMELIST_KEYS_REL = (
    "crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt"
)
REMEDIATION = (
    "move per-case handler code to examples/extras/ or tests/case_extras/"
)
FORBIDDEN_DEP_FRAGMENT = "examples/extras"

DEFAULT_ALLOWLIST: dict[str, str] = {
    "accreted_material_j": "MESA star controls field name",
    "evolve_both_stars": "MESA binary_job control name",
}

_TEST_SUITE_RE = re.compile(r"test_suite/([A-Za-z0-9_.-]+)")
_CFG_TEST_RE = re.compile(
    r"^cfg\(\s*(?:test|all\((?:(?!not\().)*\btest\b(?:(?!not\().)*\))\s*\)$"
)
_DEP_SECTIONS: tuple[str, ...] = (
    "dependencies",
    "build-dependencies",
    "dev-dependencies",
)


@dataclasses.dataclass(frozen=True)
class Violation:
    """One forbidden literal, dependency, or allowlist failure."""

    kind: str
    path: str
    line: int
    literal: str
    matched_case: str
    message: str

    def format_text(self) -> str:
        """Render a concise single-line diagnostic."""
        if self.line > 0:
            loc = f"{self.path}:{self.line}"
        else:
            loc = self.path
        return f"{loc}: {self.message}"


@dataclasses.dataclass(frozen=True)
class AuditReport:
    """Structured result of running the crate case-name check."""

    manifest_cases: int
    rust_files_scanned: int
    cargo_files_scanned: int
    violations: tuple[Violation, ...]
    allowlist_hits: dict[str, int]

    @property
    def ok(self) -> bool:
        """Return ``True`` when zero violations were found."""
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        """Serialize report fields into a deterministic JSON-ready dict."""
        return {
            "ok": self.ok,
            "manifest_cases": self.manifest_cases,
            "rust_files_scanned": self.rust_files_scanned,
            "cargo_files_scanned": self.cargo_files_scanned,
            "allowlist_hits": dict(sorted(self.allowlist_hits.items())),
            "violations": [dataclasses.asdict(v) for v in self.violations],
        }


def load_manifest_cases(
    manifest_path: pathlib.Path,
) -> tuple[dict[str, str], dict[str, str]]:
    """Load ``<case> -> <suite>/<case>`` and ``<suite>/<case>`` mappings.

    Args:
        manifest_path: Path to ``case_manifest.toml``.

    Returns:
        Tuple ``(case_to_full, full_to_full)`` covering every manifest case.

    Raises:
        FileNotFoundError: If ``manifest_path`` does not exist.
        ValueError: If the manifest has no valid ``cases`` entries.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Case manifest not found: {manifest_path}")
    raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    cases = raw.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{manifest_path.name}: 'cases' must be non-empty")
    case_to_full: dict[str, str] = {}
    full_to_full: dict[str, str] = {}
    for entry in cases:
        if not isinstance(entry, dict):
            raise ValueError(
                f"{manifest_path.name}: invalid case row {entry!r}"
            )
        suite = str(entry.get("suite", "")).strip()
        case = str(entry.get("case", "")).strip()
        if not suite or not case:
            raise ValueError(
                f"{manifest_path.name}: missing suite or case in {entry!r}"
            )
        full = f"{suite}/{case}"
        case_to_full.setdefault(case, full)
        full_to_full[full] = full
    return case_to_full, full_to_full


def load_namelist_keys(namelist_keys_path: pathlib.Path) -> frozenset[str]:
    """Load bare MESA namelist keys (one key per non-comment line)."""
    if not namelist_keys_path.is_file():
        raise FileNotFoundError(
            f"Namelist key inventory not found: {namelist_keys_path}"
        )
    keys: set[str] = set()
    for line in namelist_keys_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        keys.add(stripped.lower())
    return frozenset(keys)


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _consume_line_comment(src: str, pos: int) -> tuple[int, int]:
    """Advance past ``//...`` to the newline (without consuming newline)."""
    n = len(src)
    while pos < n and src[pos] != "\n":
        pos += 1
    return pos, 0


def _consume_block_comment(src: str, pos: int) -> tuple[int, int]:
    """Advance past nested ``/* ... */`` block comment."""
    n = len(src)
    newlines = 0
    depth = 1
    pos += 2
    while pos < n and depth > 0:
        ch = src[pos]
        if ch == "\n":
            newlines += 1
            pos += 1
        elif ch == "/" and pos + 1 < n and src[pos + 1] == "*":
            depth += 1
            pos += 2
        elif ch == "*" and pos + 1 < n and src[pos + 1] == "/":
            depth -= 1
            pos += 2
        else:
            pos += 1
    return pos, newlines


def _consume_raw_string(src: str, pos: int) -> tuple[str, int, int] | None:
    """Parse Rust raw string starting at ``r`` (or after ``b``/``c``)."""
    n = len(src)
    if pos >= n or src[pos] != "r":
        return None
    j = pos + 1
    hashes = 0
    while j < n and src[j] == "#":
        hashes += 1
        j += 1
    if j >= n or src[j] != '"':
        return None
    j += 1
    start = j
    closing = '"' + ("#" * hashes)
    newlines = 0
    while j < n:
        if src.startswith(closing, j):
            return src[start:j], j + len(closing), newlines
        if src[j] == "\n":
            newlines += 1
        j += 1
    return src[start:n], n, newlines


def _consume_quoted_string(src: str, pos: int) -> tuple[str, int, int]:
    """Parse standard double-quoted Rust string starting at ``\"``."""
    n = len(src)
    start = pos + 1
    j = start
    newlines = 0
    while j < n:
        ch = src[j]
        if ch == "\\":
            if j + 1 < n and src[j + 1] == "\n":
                newlines += 1
            j += 2
            continue
        if ch == '"':
            return src[start:j], j + 1, newlines
        if ch == "\n":
            newlines += 1
        j += 1
    return src[start:n], n, newlines


def _consume_char_or_lifetime(src: str, pos: int) -> tuple[int, int]:
    """Advance past a Rust character literal or a single quote lifetime."""
    n = len(src)
    if pos + 1 < n and src[pos + 1] == "\\":
        j = pos + 2
        newlines = 0
        while j < n and src[j] != "\n":
            if src[j] == "\\":
                j += 2
                continue
            if src[j] == "'":
                return j + 1, newlines
            j += 1
        return pos + 1, 0
    if pos + 2 < n and src[pos + 2] == "'":
        return pos + 3, 1 if src[pos + 1] == "\n" else 0
    return pos + 1, 0


def _consume_balanced_attr(src: str, pos: int) -> tuple[str, int, int]:
    """Consume balanced ``[...]`` starting at ``[`` and return inner text."""
    n = len(src)
    assert src[pos] == "["
    j = pos + 1
    inner_start = j
    depth = 1
    newlines = 0
    while j < n and depth > 0:
        ch = src[j]
        if ch == "\n":
            newlines += 1
            j += 1
        elif ch == "/" and j + 1 < n and src[j + 1] == "/":
            j, nl = _consume_line_comment(src, j + 2)
            newlines += nl
        elif ch == "/" and j + 1 < n and src[j + 1] == "*":
            j, nl = _consume_block_comment(src, j)
            newlines += nl
        elif ch == '"':
            _, j, nl = _consume_quoted_string(src, j)
            newlines += nl
        elif ch == "r" and (j == 0 or not _is_ident_char(src[j - 1])):
            raw = _consume_raw_string(src, j)
            if raw is not None:
                _, j, nl = raw
                newlines += nl
                continue
            j += 1
        elif ch == "'":
            j, nl = _consume_char_or_lifetime(src, j)
            newlines += nl
        elif ch == "[":
            depth += 1
            j += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return src[inner_start:j], j + 1, newlines
            j += 1
        else:
            j += 1
    return src[inner_start:n], n, newlines


def _is_cfg_test_attr(attr_inner: str) -> bool:
    """Return ``True`` when an attribute body enables test compilation."""
    compact = re.sub(r"\s+", " ", attr_inner).strip()
    return _CFG_TEST_RE.match(compact) is not None


def _try_consume_string(src: str, pos: int) -> tuple[str, int, int] | None:
    """Parse any Rust string literal starting at ``pos``, or return ``None``."""
    n = len(src)
    ch = src[pos]
    prev_ok = pos == 0 or not _is_ident_char(src[pos - 1])
    if ch == '"':
        return _consume_quoted_string(src, pos)
    if prev_ok and ch in ("b", "c") and pos + 1 < n:
        if src[pos + 1] == '"':
            return _consume_quoted_string(src, pos + 1)
        if src[pos + 1] == "r":
            return _consume_raw_string(src, pos + 1)
    if prev_ok and ch == "r":
        return _consume_raw_string(src, pos)
    return None


def extract_non_test_string_literals(src: str) -> list[tuple[int, str]]:
    """Return ``(line_no, text)`` for string literals outside comments/tests.

    Skips line comments (``//``, ``///``, ``//!``), nested block comments
    (``/* ... */``), file-level ``#![cfg(test)]`` modules, and any item
    annotated with ``#[cfg(test)]`` (supporting subsequent attributes such as
    ``#[path = ...]`` and brace-depth tracking for inline modules/functions).
    """
    n = len(src)
    pos = 0
    line = 1
    literals: list[tuple[int, str]] = []
    skip_state: str | None = None
    brace_depth = 0

    while pos < n:
        ch = src[pos]
        if ch == "\n":
            line += 1
            pos += 1
            continue
        if ch == "/" and pos + 1 < n and src[pos + 1] == "/":
            pos, nl = _consume_line_comment(src, pos + 2)
            line += nl
            continue
        if ch == "/" and pos + 1 < n and src[pos + 1] == "*":
            pos, nl = _consume_block_comment(src, pos)
            line += nl
            continue
        if ch == "'":
            pos, nl = _consume_char_or_lifetime(src, pos)
            line += nl
            continue

        str_tok = _try_consume_string(src, pos)
        if str_tok is not None:
            val, next_pos, nl = str_tok
            if skip_state is None:
                literals.append((line, val))
            line += nl
            pos = next_pos
            continue

        if ch == "#":
            j = pos + 1
            is_inner = j < n and src[j] == "!"
            if is_inner:
                j += 1
            while j < n and src[j] in (" ", "\t", "\r", "\n"):
                if src[j] == "\n":
                    line += 1
                j += 1
            if j < n and src[j] == "[":
                inner, next_pos, nl = _consume_balanced_attr(src, j)
                line += nl
                pos = next_pos
                if skip_state is None and _is_cfg_test_attr(inner):
                    if is_inner:
                        return literals
                    skip_state = "await_item"
                continue
            pos += 1
            continue

        if skip_state == "await_item":
            if ch == "{":
                skip_state = "in_braces"
                brace_depth = 1
            elif ch == ";":
                skip_state = None
            pos += 1
            continue

        if skip_state == "in_braces":
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
                if brace_depth == 0:
                    skip_state = None
            pos += 1
            continue

        pos += 1

    return literals


def _is_excluded_rust_file(rel_to_src: pathlib.PurePosixPath) -> bool:
    """Return ``True`` for unit-test files inside ``crates/spyres-*/src/``."""
    if "unit_tests" in rel_to_src.parts:
        return True
    name = rel_to_src.name
    return name in ("tests.rs", "unit_tests.rs") or name.endswith("_tests.rs")


def _find_line_for_needle(text: str, needle: str, key: str = "") -> int:
    """Return 1-based line number containing ``needle`` (and ``key`` if set)."""
    lines = text.splitlines()
    if key:
        for idx, raw in enumerate(lines, 1):
            if needle in raw and key in raw:
                return idx
    for idx, raw in enumerate(lines, 1):
        if needle in raw:
            return idx
    return 1


def _dep_tables(
    cargo_data: Mapping[str, Any],
) -> list[tuple[str, Mapping[str, Any]]]:
    """Collect ``(section_name, table)`` pairs for all Cargo dep sections."""
    out: list[tuple[str, Mapping[str, Any]]] = []
    for section in _DEP_SECTIONS:
        table = cargo_data.get(section)
        if isinstance(table, dict):
            out.append((section, table))
    targets = cargo_data.get("target")
    if isinstance(targets, dict):
        for cfg_name, target_tbl in targets.items():
            if not isinstance(target_tbl, dict):
                continue
            for section in _DEP_SECTIONS:
                table = target_tbl.get(section)
                if isinstance(table, dict):
                    out.append((f"target.{cfg_name}.{section}", table))
    return out


def _references_examples_extras(raw_path: str) -> bool:
    """Return ``True`` when a Cargo path points at ``examples/extras``."""
    norm = raw_path.replace("\\", "/").strip("/")
    return (
        norm == FORBIDDEN_DEP_FRAGMENT
        or f"/{FORBIDDEN_DEP_FRAGMENT}/" in f"/{norm}/"
    )


def _scan_cargo_manifest(
    cargo_path: pathlib.Path,
    repo_root: pathlib.Path,
) -> list[Violation]:
    """Check one ``Cargo.toml`` for forbidden ``examples/extras`` deps."""
    rel = cargo_path.relative_to(repo_root).as_posix()
    text = cargo_path.read_text(encoding="utf-8")
    data = tomllib.loads(text)
    violations: list[Violation] = []
    for section, table in _dep_tables(data):
        for dep_name, spec in table.items():
            if not isinstance(spec, dict):
                continue
            raw_path = spec.get("path")
            if isinstance(raw_path, str) and _references_examples_extras(
                raw_path
            ):
                line_no = _find_line_for_needle(
                    text, FORBIDDEN_DEP_FRAGMENT, dep_name
                )
                violations.append(
                    Violation(
                        kind="forbidden_dependency",
                        path=rel,
                        line=line_no,
                        literal=raw_path,
                        matched_case="",
                        message=(
                            f"[{section}] dependency {dep_name!r} references "
                            f"{raw_path!r}; library crates must not depend on "
                            "examples/extras/"
                        ),
                    )
                )
    return violations


def check_repository(
    repo_root: pathlib.Path = REPO_ROOT,
    *,
    manifest_path: pathlib.Path | None = None,
    namelist_keys_path: pathlib.Path | None = None,
    allowlist: Mapping[str, str] | None = None,
) -> AuditReport:
    """Audit ``crates/spyres-*`` for test-case names and example deps.

    Args:
        repo_root: Repository root containing ``crates/`` and ``benchmarks/``.
        manifest_path: Optional override for ``case_manifest.toml``.
        namelist_keys_path: Optional override for
            ``mesa_26_4_1_namelist_keys.txt``.
        allowlist: Optional override mapping exact colliding control names to
            rationales (defaults to ``DEFAULT_ALLOWLIST``).

    Returns:
        ``AuditReport`` with scan counts, allowlist hit counts, and violations.
    """
    eff_manifest = (
        manifest_path
        if manifest_path is not None
        else repo_root / DEFAULT_MANIFEST_REL
    )
    eff_keys = (
        namelist_keys_path
        if namelist_keys_path is not None
        else repo_root / DEFAULT_NAMELIST_KEYS_REL
    )
    eff_allowlist: dict[str, str] = dict(
        DEFAULT_ALLOWLIST if allowlist is None else allowlist
    )

    case_to_full, full_to_full = load_manifest_cases(eff_manifest)
    namelist_keys = load_namelist_keys(eff_keys)

    violations: list[Violation] = []
    for allowed_key, rationale in sorted(eff_allowlist.items()):
        if allowed_key.lower() not in namelist_keys:
            violations.append(
                Violation(
                    kind="invalid_allowlist_entry",
                    path=eff_keys.relative_to(repo_root).as_posix()
                    if eff_keys.is_relative_to(repo_root)
                    else str(eff_keys),
                    line=0,
                    literal=allowed_key,
                    matched_case=case_to_full.get(allowed_key, ""),
                    message=(
                        f"allowlist entry {allowed_key!r} ({rationale}) is "
                        "absent from mesa_26_4_1_namelist_keys.txt"
                    ),
                )
            )

    crates_dir = repo_root / "crates"
    if not crates_dir.is_dir():
        raise FileNotFoundError(f"Crates directory not found: {crates_dir}")

    rust_files_scanned = 0
    cargo_files_scanned = 0
    allowlist_hits: collections.Counter[str] = collections.Counter()

    for crate_dir in sorted(crates_dir.iterdir()):
        if not crate_dir.is_dir() or not crate_dir.name.startswith("spyres-"):
            continue
        cargo_toml = crate_dir / "Cargo.toml"
        if cargo_toml.is_file():
            cargo_files_scanned += 1
            violations.extend(_scan_cargo_manifest(cargo_toml, repo_root))

        src_dir = crate_dir / "src"
        if not src_dir.is_dir():
            continue
        for rs_path in sorted(src_dir.rglob("*.rs")):
            rel_to_src = pathlib.PurePosixPath(
                rs_path.relative_to(src_dir).as_posix()
            )
            if _is_excluded_rust_file(rel_to_src):
                continue
            rust_files_scanned += 1
            rel = rs_path.relative_to(repo_root).as_posix()
            text = rs_path.read_text(encoding="utf-8")
            for line_no, literal in extract_non_test_string_literals(text):
                if literal in case_to_full:
                    if literal in eff_allowlist:
                        allowlist_hits[literal] += 1
                        continue
                    matched = case_to_full[literal]
                    violations.append(
                        Violation(
                            kind="forbidden_case_literal",
                            path=rel,
                            line=line_no,
                            literal=literal,
                            matched_case=matched,
                            message=(
                                f"forbidden literal {literal!r} matches "
                                f"manifest case {matched!r}; {REMEDIATION}"
                            ),
                        )
                    )
                    continue
                if literal in full_to_full:
                    matched = full_to_full[literal]
                    violations.append(
                        Violation(
                            kind="forbidden_suite_case_literal",
                            path=rel,
                            line=line_no,
                            literal=literal,
                            matched_case=matched,
                            message=(
                                f"forbidden literal {literal!r} matches "
                                f"manifest case {matched!r}; {REMEDIATION}"
                            ),
                        )
                    )
                    continue
                for ts_match in _TEST_SUITE_RE.finditer(literal):
                    candidate = ts_match.group(1)
                    if candidate in case_to_full:
                        matched = case_to_full[candidate]
                        violations.append(
                            Violation(
                                kind="forbidden_test_suite_path",
                                path=rel,
                                line=line_no,
                                literal=literal,
                                matched_case=matched,
                                message=(
                                    f"forbidden literal {literal!r} references "
                                    f"test_suite/{candidate} (manifest case "
                                    f"{matched!r}); {REMEDIATION}"
                                ),
                            )
                        )
                        break

    for allowed_key in sorted(eff_allowlist):
        if allowlist_hits[allowed_key] == 0:
            violations.append(
                Violation(
                    kind="stale_allowlist_entry",
                    path="scripts/audit/check_no_crate_case_names.py",
                    line=0,
                    literal=allowed_key,
                    matched_case=case_to_full.get(allowed_key, ""),
                    message=(
                        f"stale allowlist entry {allowed_key!r} matched zero "
                        "non-test crate files; remove it"
                    ),
                )
            )

    hit_map = {key: allowlist_hits[key] for key in sorted(eff_allowlist)}
    return AuditReport(
        manifest_cases=len(full_to_full),
        rust_files_scanned=rust_files_scanned,
        cargo_files_scanned=cargo_files_scanned,
        violations=tuple(violations),
        allowlist_hits=hit_map,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check that crates/spyres-* contain zero test-case names and "
            "zero examples/extras dependencies (#148, #2002)."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root directory (defaults to this checkout).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero on any violation (default behavior).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = _build_parser().parse_args(argv)
    report = check_repository(args.repo_root.resolve())
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    elif report.ok:
        hits_str = ", ".join(
            f"{k}={v}" for k, v in sorted(report.allowlist_hits.items())
        )
        print(
            f"OK: 0 violations across {report.rust_files_scanned} Rust source "
            f"files and {report.cargo_files_scanned} Cargo.toml files "
            f"({report.manifest_cases} manifest cases; allowlist hits: "
            f"{hits_str})."
        )
    else:
        for violation in report.violations:
            print(violation.format_text(), file=sys.stderr)
        print(
            f"FAILED: {len(report.violations)} violation(s) across "
            f"{report.rust_files_scanned} Rust source files and "
            f"{report.cargo_files_scanned} Cargo.toml files.",
            file=sys.stderr,
        )
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
