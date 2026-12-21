# SPDX-License-Identifier: GPL-3.0-or-later
"""Low-level free-form Fortran scanner for MESA extras files.

Provides comment/string stripping, local ``include`` expansion, routine
splitting (canonical implementation shared with
``tests/case_extras/routine_diff.py``), logical statement
joining, derived-type member chain parsing, and pointer-binding vs assignment
classification without importing from ``tests/`` or ``spyres._rust``.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
from collections.abc import Sequence

LocatedLine = tuple[str, int, str]

_INCLUDE_RE = re.compile(
    r"""^\s*include\s+['"]([^'"]+)['"]\s*(?:!.*)?$""", re.IGNORECASE
)
_TYPE_SPEC = (
    r"(?:integer|logical|real|complex|character|double ?precision|type|class)"
    r"(?: ?\((?:[^()]|\([^()]*\))*\)| ?\* ?\d+)?"
)
_PREFIX = (
    r"(?:(?:pure|impure|elemental|recursive|non_recursive|module)"
    rf"|{_TYPE_SPEC})"
)
_START_RE = re.compile(rf"^(?:{_PREFIX} )*(subroutine|function) (\w+)")
_END_RE = re.compile(r"^end ?(subroutine|function)\b")
DECL_RE = re.compile(
    r"^(?:use\b|implicit\b|include\b|"
    r"(?:integer|real|logical|character|complex|double precision|type)\b"
    r".*::[^=]*$)"
)
_STAR_PTR_DECL_RE = re.compile(
    r"^\s*type\s*\(\s*star_info\s*\).*::\s*(.+)$", re.IGNORECASE
)
_BINARY_PTR_DECL_RE = re.compile(
    r"^\s*type\s*\(\s*binary_info\s*\).*::\s*(.+)$", re.IGNORECASE
)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PROC_TARGET_RE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_]*|null\s*\(\s*\))$", re.IGNORECASE
)
_SKIP_STMT_PREFIX_RE = re.compile(
    r"^(?:use|implicit|include|subroutine|function|end|module|contains)\b",
    re.IGNORECASE,
)
_READ_OUT_KW = frozenset({"iostat", "size", "iomsg"})


@dataclasses.dataclass(frozen=True, slots=True)
class JoinedStatement:
    """One logical Fortran statement with its routine and source location."""

    file: str
    line: int
    routine: str
    text: str


@dataclasses.dataclass(frozen=True, slots=True)
class RawPointerBinding:
    """Parsed procedure pointer binding ``root%... => target``."""

    root: str
    segments: tuple[str, ...]
    target: str
    lhs_expression: str
    routine: str
    file: str
    line: int


@dataclasses.dataclass(frozen=True, slots=True)
class RawMemberAccess:
    """Parsed ``s%...`` or ``b%...`` derived-type field access."""

    root: str
    segments: tuple[str, ...]
    is_write: bool
    routine: str
    file: str
    line: int


def strip_fortran_comments(line: str, *, blank_strings: bool = False) -> str:
    """Strip free-form Fortran ``!`` comments while respecting string literals.

    Args:
        line: Single physical Fortran line.
        blank_strings: When ``True``, replace character literal contents with
            empty quotes (``''`` or ``""``) so string text cannot spoof tokens.

    Returns:
        Comment-free code text.
    """
    out: list[str] = []
    i = 0
    n = len(line)
    quote: str | None = None
    while i < n:
        ch = line[i]
        if quote is not None:
            if ch == quote:
                if i + 1 < n and line[i + 1] == quote:
                    if not blank_strings:
                        out.append(ch)
                        out.append(ch)
                    i += 2
                    continue
                out.append(ch)
                quote = None
            elif not blank_strings:
                out.append(ch)
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
        elif ch == "!":
            break
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def normalize_routine_line(line: str) -> str:
    """Return a lowercased, comment-free, whitespace-collapsed line."""
    code = strip_fortran_comments(line, blank_strings=False)
    return " ".join(code.lower().split())


def line_key(line: str) -> str:
    """Comparison key of a normalized line with all whitespace removed."""
    return re.sub(r"\s+", "", line)


def locate_lines(text: str, source: str = "<source>") -> list[LocatedLine]:
    """Attach ``(source, 1-based line_no, text)`` metadata to raw text."""
    return [(source, idx, ln) for idx, ln in enumerate(text.splitlines(), 1)]


def inline_includes(
    path: pathlib.Path,
    include_dirs: Sequence[pathlib.Path],
    *,
    max_depth: int = 4,
) -> list[LocatedLine]:
    """Read ``path`` and inline ``include`` files found in ``include_dirs``.

    Args:
        path: Root Fortran file to read.
        include_dirs: Ordered directories searched for included files.
        max_depth: Maximum recursive include expansion depth.

    Returns:
        Flattened list of :data:`LocatedLine` tuples preserving exact source
        filenames and 1-based line numbers.
    """

    def _expand(file_path: pathlib.Path, depth: int) -> list[LocatedLine]:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        out: list[LocatedLine] = []
        for loc in locate_lines(text, str(file_path)):
            match = _INCLUDE_RE.match(loc[2]) if depth < max_depth else None
            cand = (
                next(
                    (
                        inc_dir / match.group(1)
                        for inc_dir in include_dirs
                        if (inc_dir / match.group(1)).is_file()
                    ),
                    None,
                )
                if match is not None
                else None
            )
            if cand is not None:
                out.extend(_expand(cand, depth + 1))
            else:
                out.append(loc)
        return out

    return _expand(path, 0)


def locate_routines(
    text: str | Sequence[LocatedLine],
    source: str = "<source>",
    *,
    include_comments_and_blanks: bool = False,
) -> dict[str, tuple[LocatedLine, ...]]:
    """Split Fortran source into verbatim located lines per top-level routine.

    Args:
        text: Raw Fortran source text or pre-located source lines.
        source: Filename reported in error messages when ``text`` is a string.
        include_comments_and_blanks: When ``True``, retain blank and
            comment-only physical lines inside each open routine body so
            consecutive source line numbers stay intact. Defaults to ``False``
            for callers such as :func:`split_routines`.

    Returns:
        Mapping from lowercased top-level routine name to its tuple of
        original :data:`LocatedLine` entries. Nested ``contains`` routines
        remain part of their enclosing host routine.

    Raises:
        ValueError: If an ``end subroutine`` or ``end function`` has no open
            routine, or if a routine is never closed.
    """
    located = locate_lines(text, source) if isinstance(text, str) else text
    routines: dict[str, tuple[LocatedLine, ...]] = {}
    name: str | None = None
    opened: LocatedLine = (source, 0, "")
    buf: list[LocatedLine] = []
    depth = 0

    for loc in located:
        ln = normalize_routine_line(loc[2])
        if not ln:
            if include_comments_and_blanks and name is not None:
                buf.append(loc)
            continue
        start = _START_RE.match(ln)
        if start is not None:
            if name is None:
                name, buf, depth, opened = start.group(2), [loc], 1, loc
                continue
            depth += 1
        end = _END_RE.match(ln)
        if end is not None and name is None:
            raise ValueError(
                f"{loc[0]}:{loc[1]}: `end {end.group(1)}` with no open "
                "subroutine or function"
            )
        if name is not None:
            buf.append(loc)
            if end is not None:
                depth -= 1
                if depth == 0:
                    routines[name] = tuple(buf)
                    name = None

    if name is not None:
        raise ValueError(
            f"{opened[0]}:{opened[1]}: routine `{name}` is never closed by "
            "`end subroutine` or `end function`"
        )
    return routines


def split_routines(
    text: str | Sequence[LocatedLine],
    source: str = "<source>",
) -> dict[str, tuple[str, ...]]:
    """Split Fortran source into top-level routines.

    Args:
        text: Raw Fortran source text or pre-located source lines.
        source: Filename reported in error messages when ``text`` is a string.

    Returns:
        Mapping from lowercased top-level routine name to its tuple of
        normalized body lines. Nested ``contains`` routines remain part of
        their enclosing host routine.

    Raises:
        ValueError: If an ``end subroutine`` or ``end function`` has no open
            routine, or if a routine is never closed.
    """
    return {
        rname: tuple(normalize_routine_line(loc[2]) for loc in body)
        for rname, body in locate_routines(text, source).items()
    }


def _split_top_level_delims(text: str, delim: str) -> list[str]:
    """Split ``text`` on ``delim`` outside parentheses/brackets."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth > 0:
            depth -= 1
        elif ch == delim and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _parse_declared_ptr_names(rhs: str) -> list[str]:
    names: list[str] = []
    for item in _split_top_level_delims(rhs, ","):
        bare = item.split("=", 1)[0].strip()
        match = _IDENT_RE.match(bare)
        if match is not None:
            names.append(match.group(0).lower())
    return names


def _append_continued(buf: list[str], chunk: str, tight_prev: bool) -> bool:
    """Append continuation ``chunk`` to ``buf`` and return next tight flag."""
    if not buf:
        buf.append(chunk)
        return bool(chunk) and (chunk[-1].isalnum() or chunk[-1] == "_")
    has_leading_amp = chunk.startswith("&")
    body = chunk[1:] if has_leading_amp else chunk
    if (
        tight_prev
        and has_leading_amp
        and body
        and (body[0].isalnum() or body[0] == "_")
    ):
        buf[-1] = buf[-1] + body
    else:
        stripped = body.lstrip()
        if stripped:
            buf.append(stripped)
    if not buf[-1]:
        return False
    return buf[-1][-1].isalnum() or buf[-1][-1] == "_"


def collect_statements(
    located: Sequence[LocatedLine],
) -> tuple[list[JoinedStatement], dict[str, set[str]], dict[str, set[str]]]:
    """Join continued Fortran statements and track per-routine pointer names.

    Args:
        located: Sequence of ``(file, line, raw_line)`` tuples.

    Returns:
        Tuple ``(statements, star_vars_by_routine, binary_vars_by_routine)``
        where ``"<module>"`` holds module-scope declarations.
    """
    statements: list[JoinedStatement] = []
    star_vars: dict[str, set[str]] = {"<module>": {"s"}}
    binary_vars: dict[str, set[str]] = {"<module>": {"b"}}

    routine_name: str | None = None
    depth = 0
    buf: list[str] = []
    stmt_file = ""
    stmt_line = 0
    stmt_routine = "<module>"
    tight_prev = False

    def _flush() -> None:
        nonlocal buf, tight_prev
        if not buf:
            return
        joined = " ".join(part for part in buf if part).strip()
        buf = []
        tight_prev = False
        if not joined:
            return
        for piece in _split_top_level_delims(joined, ";"):
            clean = piece.strip()
            if not clean:
                continue
            statements.append(
                JoinedStatement(
                    file=stmt_file,
                    line=stmt_line,
                    routine=stmt_routine,
                    text=clean,
                )
            )
            star_m = _STAR_PTR_DECL_RE.match(clean)
            if star_m is not None:
                star_vars.setdefault(stmt_routine, {"s"}).update(
                    _parse_declared_ptr_names(star_m.group(1))
                )
            bin_m = _BINARY_PTR_DECL_RE.match(clean)
            if bin_m is not None:
                binary_vars.setdefault(stmt_routine, {"b"}).update(
                    _parse_declared_ptr_names(bin_m.group(1))
                )

    for src_file, lineno, raw in located:
        norm = normalize_routine_line(raw)
        if norm:
            start = _START_RE.match(norm)
            if start is not None:
                if routine_name is None:
                    _flush()
                    routine_name = start.group(2)
                    depth = 1
                    star_vars.setdefault(routine_name, {"s"})
                    binary_vars.setdefault(routine_name, {"b"})
                else:
                    depth += 1
            elif _END_RE.match(norm) is not None and routine_name is not None:
                depth -= 1
                if depth == 0:
                    _flush()
                    routine_name = None

        code = strip_fortran_comments(raw, blank_strings=True).strip()
        if not code:
            continue
        if not buf:
            stmt_file = src_file
            stmt_line = lineno
            stmt_routine = (
                routine_name if routine_name is not None else "<module>"
            )
        has_cont = code.endswith("&")
        chunk = code[:-1] if has_cont else code
        if not buf:
            chunk = chunk.lstrip()
        if has_cont:
            tight_prev = _append_continued(
                buf, chunk.rstrip() if not buf else chunk, tight_prev
            )
            if not tight_prev and buf:
                buf[-1] = buf[-1].rstrip()
        else:
            _append_continued(buf, chunk.rstrip(), tight_prev)
            _flush()

    _flush()
    return statements, star_vars, binary_vars


def _find_matching_paren(text: str, open_idx: int) -> int:
    """Return index of matching ``)`` for ``text[open_idx] == '('`` or -1."""
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _unwrap_single_line_guard(stmt: str) -> tuple[str | None, str]:
    """Split ``if (<cond>) <action>`` or ``where (<mask>) <action>``."""
    match = re.match(r"^\s*(?:if|where)\s*\(", stmt, re.IGNORECASE)
    if match is None:
        return None, stmt
    end_paren = _find_matching_paren(stmt, match.end() - 1)
    if end_paren < 0:
        return None, stmt
    rest = stmt[end_paren + 1 :].strip()
    if not rest or re.match(r"^then\b", rest, re.IGNORECASE):
        return None, stmt
    cond = stmt[match.end() : end_paren].strip()
    return cond, rest


def _find_top_level_assign(stmt: str) -> tuple[str, str, str] | None:
    """Split top-level ``=>`` or ``=`` (not ``==``, ``/=``, ``<=``, ``>=``)."""
    depth = 0
    idx = 0
    n = len(stmt)
    while idx < n:
        ch = stmt[idx]
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth > 0:
            depth -= 1
        elif depth == 0 and ch == "=":
            if idx + 1 < n and stmt[idx + 1] == ">":
                return (stmt[:idx].strip(), "=>", stmt[idx + 2 :].strip())
            if idx + 1 < n and stmt[idx + 1] == "=":
                idx += 2
                continue
            if idx > 0 and stmt[idx - 1] in ("/", "<", ">", "="):
                idx += 1
                continue
            return (stmt[:idx].strip(), "=", stmt[idx + 1 :].strip())
        idx += 1
    return None


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    return pos


def _parse_designator(
    text: str, start: int
) -> tuple[str, tuple[str, ...], list[str], bool, int] | None:
    """Parse ``root [% seg [(subs)]]+`` starting at ``start``.

    Returns:
        ``(root, segments, subscripts, had_leaf_subscript, end_pos)`` or
        ``None`` when ``text[start:]`` is not a ``%`` member chain.
    """
    n = len(text)
    pos = _skip_ws(text, start)
    m_root = _IDENT_RE.match(text, pos)
    if m_root is None:
        return None
    root = m_root.group(0).lower()
    pos = _skip_ws(text, m_root.end())
    if pos >= n or text[pos] != "%":
        return None

    segments: list[str] = []
    subscripts: list[str] = []
    had_leaf_sub = False
    while pos < n and text[pos] == "%":
        pos = _skip_ws(text, pos + 1)
        m_seg = _IDENT_RE.match(text, pos)
        if m_seg is None:
            return None
        segments.append(m_seg.group(0))
        pos = _skip_ws(text, m_seg.end())
        had_leaf_sub = False
        while pos < n and text[pos] == "(":
            end_p = _find_matching_paren(text, pos)
            if end_p < 0:
                return None
            subscripts.append(text[pos + 1 : end_p])
            had_leaf_sub = True
            pos = _skip_ws(text, end_p + 1)
    return (root, tuple(segments), subscripts, had_leaf_sub, pos)


def _scan_expr_reads(
    expr: str,
    *,
    star_vars: set[str],
    binary_vars: set[str],
    routine: str,
    file: str,
    line: int,
    accesses: list[RawMemberAccess],
) -> None:
    """Recursively extract all ``s%...`` / ``b%...`` reads in ``expr``."""
    target_roots = star_vars | binary_vars
    n = len(expr)
    idx = 0
    while idx < n:
        ch = expr[idx]
        if ch.isalpha() or ch == "_":
            prev_char = expr[idx - 1] if idx > 0 else ""
            at_word_start = not (prev_char.isalnum() or prev_char == "_")
            prev_idx = idx - 1
            while prev_idx >= 0 and expr[prev_idx].isspace():
                prev_idx -= 1
            preceded_by_pct = prev_idx >= 0 and expr[prev_idx] == "%"
            match = _IDENT_RE.match(expr, idx)
            assert match is not None
            ident_low = match.group(0).lower()
            if (
                at_word_start
                and not preceded_by_pct
                and ident_low in target_roots
            ):
                parsed = _parse_designator(expr, idx)
                if parsed is not None:
                    root, segments, subscripts, _leaf_sub, end_pos = parsed
                    accesses.append(
                        RawMemberAccess(
                            root=root,
                            segments=segments,
                            is_write=False,
                            routine=routine,
                            file=file,
                            line=line,
                        )
                    )
                    for sub in subscripts:
                        _scan_expr_reads(
                            sub,
                            star_vars=star_vars,
                            binary_vars=binary_vars,
                            routine=routine,
                            file=file,
                            line=line,
                            accesses=accesses,
                        )
                    idx = end_pos
                    continue
            idx = match.end()
        else:
            idx += 1


def _handle_read_statement(
    stmt: str,
    *,
    star_vars: set[str],
    binary_vars: set[str],
    routine: str,
    file: str,
    line: int,
    accesses: list[RawMemberAccess],
) -> bool:
    """Handle Fortran ``read(...) <io-list>`` writes; return True if matched."""
    match = re.match(r"^\s*read\s*\(", stmt, re.IGNORECASE)
    if match is None:
        return False
    end_paren = _find_matching_paren(stmt, match.end() - 1)
    if end_paren < 0:
        return False
    ctrl_spec = stmt[match.end() : end_paren]
    for part in _split_top_level_delims(ctrl_spec, ","):
        assign = _find_top_level_assign(part)
        if assign is not None:
            kw, op, val = assign
            if op == "=" and kw.lower() in _READ_OUT_KW:
                _process_lhs_target(
                    val,
                    star_vars=star_vars,
                    binary_vars=binary_vars,
                    routine=routine,
                    file=file,
                    line=line,
                    accesses=accesses,
                )
            else:
                _scan_expr_reads(
                    part,
                    star_vars=star_vars,
                    binary_vars=binary_vars,
                    routine=routine,
                    file=file,
                    line=line,
                    accesses=accesses,
                )
        else:
            _scan_expr_reads(
                part,
                star_vars=star_vars,
                binary_vars=binary_vars,
                routine=routine,
                file=file,
                line=line,
                accesses=accesses,
            )

    io_list = stmt[end_paren + 1 :].strip()
    if io_list:
        for item in _split_top_level_delims(io_list, ","):
            _process_lhs_target(
                item,
                star_vars=star_vars,
                binary_vars=binary_vars,
                routine=routine,
                file=file,
                line=line,
                accesses=accesses,
            )
    return True


def _process_lhs_target(
    lhs: str,
    *,
    star_vars: set[str],
    binary_vars: set[str],
    routine: str,
    file: str,
    line: int,
    accesses: list[RawMemberAccess],
) -> None:
    """Record a write if ``lhs`` is a full ``s%...``/``b%...`` target."""
    target_roots = star_vars | binary_vars
    parsed = _parse_designator(lhs, 0)
    if (
        parsed is not None
        and parsed[0] in target_roots
        and _skip_ws(lhs, parsed[4]) == len(lhs)
    ):
        root, segments, subscripts, _leaf_sub, _end_pos = parsed
        accesses.append(
            RawMemberAccess(
                root=root,
                segments=segments,
                is_write=True,
                routine=routine,
                file=file,
                line=line,
            )
        )
        for sub in subscripts:
            _scan_expr_reads(
                sub,
                star_vars=star_vars,
                binary_vars=binary_vars,
                routine=routine,
                file=file,
                line=line,
                accesses=accesses,
            )
        return
    _scan_expr_reads(
        lhs,
        star_vars=star_vars,
        binary_vars=binary_vars,
        routine=routine,
        file=file,
        line=line,
        accesses=accesses,
    )


def extract_accesses_and_bindings(
    statements: Sequence[JoinedStatement],
    star_vars_by_routine: dict[str, set[str]],
    binary_vars_by_routine: dict[str, set[str]],
) -> tuple[list[RawPointerBinding], list[RawMemberAccess]]:
    """Extract pointer bindings (``=>``) and field reads/writes from statements.

    Args:
        statements: Logical Fortran statements from :func:`collect_statements`.
        star_vars_by_routine: ``star_info`` pointer names per routine.
        binary_vars_by_routine: ``binary_info`` pointer names per routine.

    Returns:
        Tuple ``(bindings, accesses)``.
    """
    bindings: list[RawPointerBinding] = []
    accesses: list[RawMemberAccess] = []
    mod_star = star_vars_by_routine.get("<module>", {"s"})
    mod_bin = binary_vars_by_routine.get("<module>", {"b"})

    for st in statements:
        if _SKIP_STMT_PREFIX_RE.match(st.text):
            continue
        star_vars = mod_star | star_vars_by_routine.get(st.routine, {"s"})
        binary_vars = mod_bin | binary_vars_by_routine.get(st.routine, {"b"})
        hook_roots = (
            star_vars
            | binary_vars
            | {
                "star_astero_procs",
                "astero_other_procs",
                "star_simplex_procs",
            }
        )

        cond, action = _unwrap_single_line_guard(st.text)
        if cond is not None:
            _scan_expr_reads(
                cond,
                star_vars=star_vars,
                binary_vars=binary_vars,
                routine=st.routine,
                file=st.file,
                line=st.line,
                accesses=accesses,
            )

        if "::" in action:
            _, decl_rhs = action.split("::", 1)
            _scan_expr_reads(
                decl_rhs,
                star_vars=star_vars,
                binary_vars=binary_vars,
                routine=st.routine,
                file=st.file,
                line=st.line,
                accesses=accesses,
            )
            continue

        if _handle_read_statement(
            action,
            star_vars=star_vars,
            binary_vars=binary_vars,
            routine=st.routine,
            file=st.file,
            line=st.line,
            accesses=accesses,
        ):
            continue

        assign = _find_top_level_assign(action)
        if assign is None:
            _scan_expr_reads(
                action,
                star_vars=star_vars,
                binary_vars=binary_vars,
                routine=st.routine,
                file=st.file,
                line=st.line,
                accesses=accesses,
            )
            continue

        lhs, op, rhs = assign
        if op == "=>":
            parsed = _parse_designator(lhs, 0)
            if (
                parsed is not None
                and parsed[0] in hook_roots
                and not parsed[3]
                and _skip_ws(lhs, parsed[4]) == len(lhs)
                and _PROC_TARGET_RE.match(rhs) is not None
            ):
                root, segments, subscripts, _leaf_sub, _end_pos = parsed
                for sub in subscripts:
                    _scan_expr_reads(
                        sub,
                        star_vars=star_vars,
                        binary_vars=binary_vars,
                        routine=st.routine,
                        file=st.file,
                        line=st.line,
                        accesses=accesses,
                    )
                norm_target = re.sub(r"\s+", "", rhs.lower())
                norm_lhs = f"{root}% " + "% ".join(
                    seg.lower() for seg in segments
                )
                bindings.append(
                    RawPointerBinding(
                        root=root,
                        segments=segments,
                        target=norm_target,
                        lhs_expression=norm_lhs,
                        routine=st.routine,
                        file=st.file,
                        line=st.line,
                    )
                )
                continue
            _scan_expr_reads(
                lhs,
                star_vars=star_vars,
                binary_vars=binary_vars,
                routine=st.routine,
                file=st.file,
                line=st.line,
                accesses=accesses,
            )
            _scan_expr_reads(
                rhs,
                star_vars=star_vars,
                binary_vars=binary_vars,
                routine=st.routine,
                file=st.file,
                line=st.line,
                accesses=accesses,
            )
            continue

        if re.match(r"^do\b", lhs, re.IGNORECASE):
            _scan_expr_reads(
                rhs,
                star_vars=star_vars,
                binary_vars=binary_vars,
                routine=st.routine,
                file=st.file,
                line=st.line,
                accesses=accesses,
            )
            continue

        _process_lhs_target(
            lhs,
            star_vars=star_vars,
            binary_vars=binary_vars,
            routine=st.routine,
            file=st.file,
            line=st.line,
            accesses=accesses,
        )
        _scan_expr_reads(
            rhs,
            star_vars=star_vars,
            binary_vars=binary_vars,
            routine=st.routine,
            file=st.file,
            line=st.line,
            accesses=accesses,
        )

    return bindings, accesses
