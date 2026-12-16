#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Merge per-shard LCOV reports into a ``cargo llvm-cov`` summary JSON (`#345`).

The dashboard's Rust coverage runs as shards (`coverage-rust-shard` and
optionally `coverage-case-shard`). Each shard writes an LCOV report with
``cargo llvm-cov`` or ``llvm-cov export --format=lcov``. This script takes the
union of those reports, line by line: a line is instrumented if any shard
reports it, and covered if any shard hit it. Test-only Rust sources under
``unit_tests/`` or ``tests/``, ``tests.rs`` / ``*_tests.rs`` modules, and
inline ``#[cfg(test)]`` items inside engine source files are excluded by default
(`#345`, ``L-coverage-denominator``) so the headline gate measures non-test
engine code (pass ``--include-tests`` to retain them). It writes the result in
the shape of ``cargo llvm-cov --json --summary-only``
(``data[0].files[].filename`` and ``.summary.lines.{count,covered}``), which
``spyres.testing.dashboard._coverage.parse_llvm_cov_summary`` reads.

Usage::

    python scripts/dashboard/merge_lcov.py --out rust_cov.json shard*.lcov
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

_CFG_TEST_RE = re.compile(r"\Acfg\s*\(\s*test\s*\)\Z")


def is_test_only_rust_source(filename: str) -> bool:
    """Return ``True`` for test-only Rust sources excluded from coverage."""
    parts = [p for p in filename.replace("\\", "/").split("/") if p]
    name = parts[-1] if parts else ""
    return (
        "unit_tests" in parts
        or "tests" in parts
        or name == "tests.rs"
        or name.endswith("_tests.rs")
    )


def _crate_and_rel(filename: str) -> tuple[str, str] | None:
    """Return ``(crate_name, rel_under_crates)`` when ``/crates/`` appears."""
    norm = filename.replace("\\", "/")
    marker = "/crates/"
    idx = norm.find(marker)
    if idx >= 0:
        rest = norm[idx + len(marker) :]
    elif norm.startswith("crates/"):
        rest = norm[len("crates/") :]
    else:
        return None
    parts = rest.split("/")
    if not parts or not parts[0]:
        return None
    return parts[0], rest


def _normalize_filename(
    filename: str,
    repo_root: pathlib.Path | None,
) -> str:
    """Normalize checkout-prefixed ``.../crates/...`` paths when requested."""
    if repo_root is None:
        return filename
    crate_info = _crate_and_rel(filename)
    if crate_info is None:
        return filename
    _, rest = crate_info
    return f"{repo_root.resolve().as_posix()}/crates/{rest}"


def _resolve_source_path(
    filename: str,
    repo_root: pathlib.Path | None,
) -> pathlib.Path | None:
    """Resolve an LCOV ``SF:`` path on disk when available."""
    if repo_root is not None:
        crate_info = _crate_and_rel(filename)
        if crate_info is not None:
            candidate = repo_root / "crates" / crate_info[1]
            if candidate.is_file():
                return candidate
    direct = pathlib.Path(filename)
    if direct.is_file():
        return direct
    return None


def _consume_line_comment(source: str, i: int, line_no: int) -> tuple[int, int]:
    """Advance ``i`` past a ``//`` comment, returning ``(next_i, line_no)``."""
    nl = source.find("\n", i + 2)
    if nl < 0:
        return len(source), line_no
    return nl + 1, line_no + 1


def _consume_block_comment(
    source: str, i: int, line_no: int
) -> tuple[int, int]:
    """Advance ``i`` past a possibly nested ``/* ... */`` block comment."""
    n = len(source)
    i += 2
    depth = 1
    while i < n and depth > 0:
        if source.startswith("/*", i):
            depth += 1
            i += 2
        elif source.startswith("*/", i):
            depth -= 1
            i += 2
        else:
            if source[i] == "\n":
                line_no += 1
            i += 1
    return i, line_no


def _try_consume_raw_string(
    source: str, i: int, line_no: int
) -> tuple[int, int] | None:
    """Consume a Rust raw string (``r/br/cr#*\"...\"#*``) if at ``i``."""
    n = len(source)
    if i > 0 and (source[i - 1].isalnum() or source[i - 1] == "_"):
        return None
    if source.startswith(("br", "cr"), i):
        j = i + 2
    elif source[i] == "r":
        j = i + 1
    else:
        return None
    hashes = 0
    while j < n and source[j] == "#":
        hashes += 1
        j += 1
    if j >= n or source[j] != '"':
        return None
    j += 1
    closing = '"' + ("#" * hashes)
    end_idx = source.find(closing, j)
    if end_idx < 0:
        line_no += source.count("\n", j)
        return n, line_no
    line_no += source.count("\n", j, end_idx)
    return end_idx + len(closing), line_no


def _consume_quoted_string(
    source: str, quote_idx: int, line_no: int
) -> tuple[int, int]:
    """Advance past a normal ``"..."`` string starting at ``quote_idx``."""
    n = len(source)
    i = quote_idx + 1
    while i < n:
        ch = source[i]
        if ch == "\\":
            if i + 1 < n:
                if source[i + 1] == "\n":
                    line_no += 1
                i += 2
            else:
                i += 1
        elif ch == '"':
            return i + 1, line_no
        else:
            if ch == "\n":
                line_no += 1
            i += 1
    return n, line_no


def _try_consume_char_literal(source: str, i: int) -> int | None:
    """Consume a Rust char literal (e.g. ``'x'``) while skipping lifetimes."""
    n = len(source)
    if source[i] != "'" or i + 1 >= n:
        return None
    nxt = source[i + 1]
    if nxt == "\\":
        j = i + 2
        while j < n:
            if source[j] == "\\":
                j += 2
                continue
            if source[j] == "'":
                return j + 1
            if source[j] == "\n":
                return None
            j += 1
        return None
    if i + 2 < n and source[i + 2] == "'" and nxt not in ("\n", "\r", "'"):
        return i + 3
    return None


def _skip_non_code(source: str, i: int, line_no: int) -> tuple[int, int] | None:
    """Advance past Rust comments, strings, or char literals if present."""
    if source.startswith("//", i):
        return _consume_line_comment(source, i, line_no)
    if source.startswith("/*", i):
        return _consume_block_comment(source, i, line_no)
    raw = _try_consume_raw_string(source, i, line_no)
    if raw is not None:
        return raw
    if source.startswith(('b"', 'c"'), i):
        if i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_"):
            return _consume_quoted_string(source, i + 1, line_no)
    if source[i] == '"':
        return _consume_quoted_string(source, i, line_no)
    if source.startswith("b'", i):
        if i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_"):
            char_end = _try_consume_char_literal(source, i + 1)
            if char_end is not None:
                return char_end, line_no
    if source[i] == "'":
        char_end = _try_consume_char_literal(source, i)
        if char_end is not None:
            return char_end, line_no
    return None


def _consume_outer_attr(
    source: str, i: int, line_no: int
) -> tuple[int, int, str]:
    """Consume an outer ``#[...]`` attribute starting at ``i``."""
    n = len(source)
    start_content = i + 2
    i += 2
    depth = 1
    while i < n and depth > 0:
        skipped = _skip_non_code(source, i, line_no)
        if skipped is not None:
            i, line_no = skipped
            continue
        ch = source[i]
        if ch == "\n":
            line_no += 1
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return i + 1, line_no, source[start_content:i]
        i += 1
    return n, line_no, source[start_content:n]


def cfg_test_line_ranges(source: str) -> frozenset[int]:
    """Return 1-based line numbers belonging to inline ``#[cfg(test)]`` items.

    Identifies outer ``#[cfg(test)]`` attributes (ignoring occurrences inside
    strings, raw strings, char literals, line comments, and nested block
    comments, as well as inner ``#![...]`` attributes or ``cfg(not(test))``)
    and captures every line spanned by the attribute, any trailing outer
    attributes on the same item, and the attached item (terminated at
    top-level ``;`` or balanced ``{ ... }``).
    """
    if "cfg" not in source or "test" not in source:
        return frozenset()
    n = len(source)
    i = 0
    line_no = 1
    excluded: set[int] = set()

    while i < n:
        skipped = _skip_non_code(source, i, line_no)
        if skipped is not None:
            i, line_no = skipped
            continue
        if source.startswith("#[", i):
            attr_start_line = line_no
            next_i, next_line, attr_text = _consume_outer_attr(
                source, i, line_no
            )
            i, line_no = next_i, next_line
            if _CFG_TEST_RE.match(attr_text.strip()) is None:
                continue
            # Scan past trailing outer attrs/comments, then the attached item.
            paren_depth = 0
            bracket_depth = 0
            brace_depth = 0
            saw_brace = False
            while i < n:
                skipped = _skip_non_code(source, i, line_no)
                if skipped is not None:
                    i, line_no = skipped
                    continue
                if (
                    brace_depth == 0
                    and paren_depth == 0
                    and bracket_depth == 0
                    and source.startswith("#[", i)
                ):
                    i, line_no, _ = _consume_outer_attr(source, i, line_no)
                    continue
                ch = source[i]
                if ch == "\n":
                    line_no += 1
                    i += 1
                    continue
                if ch == "(":
                    paren_depth += 1
                elif ch == ")" and paren_depth > 0:
                    paren_depth -= 1
                elif ch == "[":
                    bracket_depth += 1
                elif ch == "]" and bracket_depth > 0:
                    bracket_depth -= 1
                elif ch == "{":
                    brace_depth += 1
                    saw_brace = True
                elif ch == "}":
                    if brace_depth > 0:
                        brace_depth -= 1
                        if brace_depth == 0 and saw_brace:
                            excluded.update(range(attr_start_line, line_no + 1))
                            i += 1
                            break
                elif (
                    ch == ";"
                    and brace_depth == 0
                    and paren_depth == 0
                    and bracket_depth == 0
                ):
                    excluded.update(range(attr_start_line, line_no + 1))
                    i += 1
                    break
                i += 1
            else:
                excluded.update(range(attr_start_line, line_no + 1))
            continue
        if source[i] == "\n":
            line_no += 1
        i += 1
    return frozenset(excluded)


def read_lcov(
    path: pathlib.Path,
    lines: dict[str, dict[int, int]],
    *,
    exclude_tests: bool = True,
    repo_root: pathlib.Path | None = None,
    exclude_crates: frozenset[str] = frozenset(),
    _cfg_test_cache: dict[pathlib.Path, frozenset[int]] | None = None,
) -> None:
    """Add the ``DA`` records of one LCOV file to ``lines``.

    Args:
        path: LCOV file.
        lines: Mapping of source file to line number to hit count, updated in
            place with the maximum hit count seen for each line.
        exclude_tests: When ``True`` (default), skip test-only Rust source
            records matched by :func:`is_test_only_rust_source` and inline
            ``#[cfg(test)]`` items matched by :func:`cfg_test_line_ranges`.
        repo_root: Optional repository root used both to normalize checkout
            paths before ``/crates/`` and to locate ``.rs`` files on disk for
            inline ``#[cfg(test)]`` range stripping.
        exclude_crates: Optional crate names under ``crates/<name>/`` to drop
            (e.g. ``{"spyres-py"}``).
        _cfg_test_cache: Optional internal cache of stripped line sets keyed by
            resolved source path.
    """
    cache = {} if _cfg_test_cache is None else _cfg_test_cache
    current: dict[int, int] | None = None
    current_excluded: frozenset[int] = frozenset()
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("SF:"):
            raw_sf = raw[3:]
            crate_info = _crate_and_rel(raw_sf)
            if (
                exclude_crates
                and crate_info is not None
                and crate_info[0] in exclude_crates
            ):
                current = None
                current_excluded = frozenset()
                continue
            if exclude_tests and is_test_only_rust_source(raw_sf):
                current = None
                current_excluded = frozenset()
                continue
            sf = _normalize_filename(raw_sf, repo_root)
            current = lines.setdefault(sf, {})
            if exclude_tests and raw_sf.endswith(".rs"):
                src_path = _resolve_source_path(raw_sf, repo_root)
                if src_path is not None:
                    if src_path not in cache:
                        cache[src_path] = cfg_test_line_ranges(
                            src_path.read_text(encoding="utf-8")
                        )
                    current_excluded = cache[src_path]
                else:
                    current_excluded = frozenset()
            else:
                current_excluded = frozenset()
        elif raw.startswith("DA:") and current is not None:
            fields = raw[3:].split(",")
            line_no, hits = int(fields[0]), int(fields[1])
            if line_no in current_excluded:
                continue
            current[line_no] = max(current.get(line_no, 0), hits)
        elif raw == "end_of_record":
            current = None
            current_excluded = frozenset()


def summary_json(lines: dict[str, dict[int, int]]) -> dict[str, object]:
    """Return the merged report in ``cargo llvm-cov`` summary shape."""
    files = []
    for filename in sorted(lines):
        hits = lines[filename]
        if not hits:
            continue
        files.append(
            {
                "filename": filename,
                "summary": {
                    "lines": {
                        "count": len(hits),
                        "covered": sum(1 for h in hits.values() if h > 0),
                    }
                },
            }
        )
    return {"type": "llvm.coverage.json.export", "data": [{"files": files}]}


def write_lcov(
    lines: dict[str, dict[int, int]], out_path: pathlib.Path
) -> None:
    """Write merged LCOV ``SF``/``DA`` records sorted by file and line."""
    with out_path.open("w", encoding="utf-8") as fh:
        for filename in sorted(lines):
            hits = lines[filename]
            if not hits:
                continue
            fh.write(f"TN:\nSF:{filename}\n")
            covered = 0
            for line_no in sorted(hits):
                count = hits[line_no]
                if count > 0:
                    covered += 1
                fh.write(f"DA:{line_no},{count}\n")
            fh.write(f"LF:{len(hits)}\nLH:{covered}\nend_of_record\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for merging LCOV shard reports."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument(
        "--lcov-out",
        type=pathlib.Path,
        default=None,
        help="Optional merged LCOV output path.",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=None,
        help=(
            "Repository root for normalizing checkout prefixes and stripping "
            "inline #[cfg(test)] items on disk."
        ),
    )
    parser.add_argument(
        "--exclude-crate",
        action="append",
        default=[],
        help="Crate name under crates/ to exclude (repeatable).",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help=(
            "Include test-only Rust sources and inline #[cfg(test)] items "
            "(unit_tests/, tests.rs, *_tests.rs)."
        ),
    )
    parser.add_argument("lcov", type=pathlib.Path, nargs="+")
    ns = parser.parse_args(argv)
    lines: dict[str, dict[int, int]] = {}
    cache: dict[pathlib.Path, frozenset[int]] = {}
    exclude_crates = frozenset(ns.exclude_crate)
    for path in ns.lcov:
        read_lcov(
            path,
            lines,
            exclude_tests=not ns.include_tests,
            repo_root=ns.repo_root,
            exclude_crates=exclude_crates,
            _cfg_test_cache=cache,
        )
    lines = {k: v for k, v in lines.items() if v}
    if not lines:
        parser.error("no DA records found in the LCOV inputs")
    ns.out.parent.mkdir(parents=True, exist_ok=True)
    ns.out.write_text(json.dumps(summary_json(lines)) + "\n", encoding="utf-8")
    if ns.lcov_out is not None:
        ns.lcov_out.parent.mkdir(parents=True, exist_ok=True)
        write_lcov(lines, ns.lcov_out)
    total = sum(len(v) for v in lines.values())
    covered = sum(1 for v in lines.values() for h in v.values() if h > 0)
    print(f"merged {len(ns.lcov)} reports: {covered}/{total} lines covered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
