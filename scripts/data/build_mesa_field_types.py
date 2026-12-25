#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate ``tests/fixtures/mesa_field_types_26_4_1.tsv`` from MESA ``*.inc``.

Parses every ``star_data/public/*.inc`` and ``binary/public/*.inc`` file in a
MESA ``26.4.1`` checkout (tag commit ``c8c2026``) and emits a sorted TSV of
declared field names, base Fortran types, array ranks, shapes, and exact
``<relpath>:<line>`` source locations, along with per-file SHA-256 provenance
headers.

Usage::

    python3 scripts/data/build_mesa_field_types.py \\
        --mesa-dir /path/to/mesa-26.04.1 [--out PATH] [--check]
"""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import hashlib
import os
import pathlib
import re
import sys
from collections.abc import Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures" / "mesa_field_types_26_4_1.tsv"
MESA_RELEASE = "26.4.1"
MESA_COMMIT = "c8c2026"

_SCOPE_BY_RELPATH: dict[str, str] = {
    "star_data/public/star_data.inc": "star",
    "star_data/public/star_data_step_input.inc": "star",
    "star_data/public/star_data_step_work.inc": "star",
    "star_data/public/star_data_def.inc": "star_def",
    "star_data/public/star_data_procedures.inc": "star_proc",
    "binary/public/binary_data.inc": "binary",
    "binary/public/binary_controls.inc": "binary_controls",
    "binary/public/pgbinary_controls.inc": "pgbinary_controls",
}

_DECL_TYPE_PREFIX_RE = re.compile(
    r"^\s*(real|integer|logical|character|type|complex|procedure)\b",
    re.IGNORECASE,
)
_DIM_ATTR_RE = re.compile(r"\bdimension\s*\(([^)]*)\)", re.IGNORECASE)
_IDENT_SHAPE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?")


@dataclasses.dataclass(frozen=True)
class FieldDecl:
    """One parsed Fortran field declaration from a MESA ``*.inc`` file."""

    scope: str
    name: str
    fortran_type: str
    rank: int
    shape: str
    file_line: str

    def to_tsv_row(self) -> str:
        """Render as one TSV data row."""
        return (
            f"{self.scope}\t{self.name}\t{self.fortran_type}\t"
            f"{self.rank}\t{self.shape}\t{self.file_line}"
        )


def _strip_comment(line: str) -> str:
    """Strip trailing Fortran ``!`` comment outside single/double quotes."""
    in_sq = False
    in_dq = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "!" and not in_sq and not in_dq:
            return line[:idx]
    return line


def _split_top_level_commas(text: str) -> list[str]:
    """Split ``text`` on commas outside parentheses and string literals."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_sq = False
    in_dq = False
    for ch in text:
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _normalize_type(lhs: str) -> str:
    """Extract canonical lowercase base type from the declaration LHS."""
    first = _split_top_level_commas(lhs)[0].strip()
    compact = re.sub(r"\s+", "", first.lower())
    if compact.startswith("real"):
        if "dp" in compact or "8" in compact:
            return "real(dp)"
        return compact
    if compact.startswith("integer"):
        if "8" in compact:
            return "integer(8)"
        return compact
    if compact.startswith("logical"):
        return "logical"
    if compact.startswith("character"):
        return "character"
    if compact.startswith("type(") and compact.endswith(")"):
        return f"type({compact[5:-1]})"
    if compact.startswith("procedure"):
        return "procedure"
    return compact


def _shape_rank(shape_raw: str) -> tuple[int, str]:
    """Normalize a Fortran dimension spec to ``(rank, shape_str)``."""
    clean = re.sub(r"\s+", "", shape_raw.strip())
    if not clean:
        return 0, "scalar"
    dims = _split_top_level_commas(clean)
    return len(dims), f"({','.join(dims)})"


def _join_continuations(
    lines: Sequence[str],
) -> list[tuple[list[tuple[int, str]], str]]:
    """Group free-form Fortran continuation lines into logical statements.

    Returns pairs ``(pieces, joined_text)`` where each piece is
    ``(1-based line_no, code_without_comment)``.
    """
    stmts: list[tuple[list[tuple[int, str]], str]] = []
    cur_pieces: list[tuple[int, str]] = []
    cur_buf = ""
    continuing = False
    for line_no, raw in enumerate(lines, start=1):
        code = _strip_comment(raw).rstrip()
        stripped = code.strip()
        if not stripped:
            continue
        if continuing and stripped.startswith("&"):
            stripped = stripped[1:].lstrip()
        has_cont = stripped.endswith("&")
        if has_cont:
            stripped = stripped[:-1].rstrip()
        if stripped:
            cur_pieces.append((line_no, stripped))
            cur_buf += stripped
        if has_cont:
            continuing = True
        else:
            if cur_pieces:
                stmts.append((cur_pieces, cur_buf))
            cur_pieces = []
            cur_buf = ""
            continuing = False
    if cur_pieces:
        stmts.append((cur_pieces, cur_buf))
    return stmts


def _find_ident_line(
    pieces: Sequence[tuple[int, str]],
    ident: str,
    after_colons: bool = True,
) -> int:
    """Locate the exact 1-based source line declaring ``ident``."""
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(ident)}(?![A-Za-z0-9_])")
    seen_colons = not after_colons
    for line_no, text in pieces:
        haystack = text
        if not seen_colons:
            if "::" not in text:
                continue
            haystack = text.split("::", 1)[1]
            seen_colons = True
        if pat.search(haystack):
            return line_no
    return pieces[0][0]


def parse_inc_file(
    relpath: str,
    text: str,
    scope: str,
) -> list[FieldDecl]:
    """Parse declarations from one MESA ``*.inc`` file."""
    lines = text.splitlines()
    stmts = _join_continuations(lines)
    decls: list[FieldDecl] = []
    for pieces, joined in stmts:
        if "::" not in joined:
            continue
        if not _DECL_TYPE_PREFIX_RE.match(joined):
            continue
        lhs, rhs = joined.split("::", 1)
        lhs_low = lhs.lower()
        # Skip compile-time Fortran parameters (not runtime struct fields).
        if re.search(r"\bparameter\b", lhs_low):
            continue
        # Skip nested `type foo` definitions or `contains` statements.
        ftype = _normalize_type(lhs)
        if ftype == "procedure":
            continue
        dim_match = _DIM_ATTR_RE.search(lhs)
        attr_shape = dim_match.group(1) if dim_match is not None else ""
        for item in _split_top_level_commas(rhs):
            # Drop default initializer `= ...` on declarators if present.
            decl_part = item.split("=", 1)[0].strip()
            if not decl_part:
                continue
            ident_match = _IDENT_SHAPE_RE.match(decl_part)
            if ident_match is None:
                continue
            name = ident_match.group(1)
            local_shape = ident_match.group(2) or ""
            rank, shape = _shape_rank(local_shape or attr_shape)
            line_no = _find_ident_line(pieces, name)
            decls.append(
                FieldDecl(
                    scope=scope,
                    name=name,
                    fortran_type=ftype,
                    rank=rank,
                    shape=shape,
                    file_line=f"{relpath}:{line_no}",
                )
            )
    return decls


def discover_inc_paths(mesa_dir: pathlib.Path) -> list[str]:
    """Return sorted relative paths of ``{star_data,binary}/public/*.inc``."""
    rels: list[str] = []
    for subdir in ("star_data/public", "binary/public"):
        folder = mesa_dir / subdir
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing MESA public dir: {folder}")
        for path in sorted(folder.glob("*.inc")):
            rels.append(path.relative_to(mesa_dir).as_posix())
    return sorted(rels)


def render_fixture_tsv(mesa_dir: pathlib.Path) -> str:
    """Build the complete ``mesa_field_types_26_4_1.tsv`` text in memory."""
    root = mesa_dir.resolve()
    relpaths = discover_inc_paths(root)
    header = [
        f"# MESA {MESA_RELEASE} field type and shape fixture "
        f"(tag commit {MESA_COMMIT})",
        "# Generated by scripts/data/build_mesa_field_types.py --mesa-dir ...",
    ]
    all_decls: list[FieldDecl] = []
    for rel in relpaths:
        raw_bytes = (root / rel).read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        header.append(f"# source: {rel} sha256={sha}")
        scope = _SCOPE_BY_RELPATH.get(rel)
        if scope is None:
            raise ValueError(f"No scope mapping defined for {rel!r}")
        text = raw_bytes.decode("utf-8", errors="replace")
        all_decls.extend(parse_inc_file(rel, text, scope))

    all_decls.sort(key=lambda d: (d.scope, d.name.lower(), d.name, d.file_line))
    lines = [
        *header,
        "scope\tname\tfortran_type\trank\tshape\tfile_line",
        *(d.to_tsv_row() for d in all_decls),
    ]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate tests/fixtures/mesa_field_types_26_4_1.tsv from MESA "
            "star_data/public/*.inc and binary/public/*.inc."
        )
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Path to a MESA 26.4.1 checkout (defaults to $MESA_DIR).",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=DEFAULT_OUT,
        help=f"Output TSV path (default: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Regenerate in memory and fail with a diff if --out differs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on success and 1 on drift or error."""
    args = build_parser().parse_args(argv)
    mesa_dir = args.mesa_dir
    if mesa_dir is None:
        env_mesa = os.environ.get("MESA_DIR", "").strip()
        if not env_mesa:
            print(
                "ERROR: pass --mesa-dir or set MESA_DIR to a MESA 26.4.1 tree",
                file=sys.stderr,
            )
            return 1
        mesa_dir = pathlib.Path(env_mesa)

    expected = render_fixture_tsv(mesa_dir)
    out_path: pathlib.Path = args.out
    if args.check:
        if not out_path.is_file():
            print(
                f"ERROR: fixture not found: {out_path}",
                file=sys.stderr,
            )
            return 1
        actual = out_path.read_text(encoding="utf-8")
        if actual != expected:
            diff = "".join(
                difflib.unified_diff(
                    actual.splitlines(keepends=True),
                    expected.splitlines(keepends=True),
                    fromfile=str(out_path),
                    tofile=f"{out_path} (generated)",
                )
            )
            sys.stderr.write(diff)
            return 1
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(expected, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
