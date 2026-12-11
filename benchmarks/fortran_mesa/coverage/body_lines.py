# SPDX-License-Identifier: GPL-3.0-or-later
"""Executable body-statement lines of a MESA source file (`#174`, `#1520`).

gfortran's gcov records counts on lines that are not statements of the
routine it attributes them to: the ``subroutine``/``function`` header and
its continuation lines, the closing ``end subroutine``, ``use`` lines and
declarations. Such a count does not show that the routine ran (a private
function absent from the compiled object still gets one on its header). A
census hit is therefore kept only when it falls on a *body statement*: an
executable line of a procedure, or a continuation line of one.

Not body statements:

* procedure, program and module headers (``subroutine``, ``function``,
  ``module procedure``, ``entry``, ``program``, ``module``, ``submodule``,
  ``block data``) and their continuation lines;
* the closing ``end`` of a procedure or program unit (``end``,
  ``end subroutine``, ``end function``, ...); block ends such as
  ``end do`` and ``end if`` stay statements;
* ``use``, ``import``, ``implicit``, ``include``, ``contains``, access
  statements (``private``, ``public``), ``save``, ``external``,
  ``intrinsic``, ``parameter``, ``dimension``, ``data``, ``common``,
  ``equivalence``, ``namelist`` and ``format`` statements;
* type declarations (``integer``, ``real``, ``type(...)``, ``class(...)``,
  ``procedure(...)``, ... with ``::``, or the old form without it), and
  everything inside ``interface`` blocks and derived-type definitions;
* comments, blank lines, OpenMP and other ``!$`` directives, and
  preprocessor or fypp control lines (starting with ``#``). fypp macro
  lines (``@:``, ``$:``) expand to code and stay statements.

An assignment (a statement without ``::`` whose left side is a variable,
array element or component followed by ``=``) is always a statement, so a
variable named like a keyword (``value = ...``, ``data(i) = ...``) is not
mistaken for a declaration.

Fixed-form sources (``.f`` and ``.d.f``, used by ADIPLS) mark comments in
column 1 and continuation lines in column 6; every other suffix is read as
free form, where a statement continues while its line ends with ``&``.
"""

from __future__ import annotations

import pathlib
import re

_TYPE = (
    r"(integer|real|logical|complex|character|double\s*precision|"
    r"double\s*complex|byte)"
)
_HEADER = re.compile(
    r"^\s*(?:(?:recursive|pure|elemental|impure|non_recursive|module)\s+|"
    + _TYPE
    + r"(?:\s*\*\s*\d+|\s*\([^)]*\))?\s+|"
    r"(?:type|class)\s*\([^)]*\)\s+)*"
    r"(?:(?:subroutine|function|entry|program|submodule)\s+\w|"
    r"block\s*data\b)"
    r"|^\s*module\s+(?!procedure\b)\w+\s*$"
    r"|^\s*module\s+procedure\s+\w+\s*$",
    re.I,
)
_UNIT_END = re.compile(
    r"^\s*end\s*(subroutine|function|program|module|submodule|procedure|"
    r"block\s*data)?\b(?!\s*(do|if|select|where|forall|associate|block|"
    r"critical|interface|type|enum|team)\b)",
    re.I,
)
_NON_EXEC = re.compile(
    r"^\s*(use\b|import\b|implicit\b|include\b|contains\b|private\b|"
    r"public\b|protected\b|save\b|external\b|intrinsic\b|parameter\b|"
    r"dimension\b|data\b|common\b|equivalence\b|namelist\b|optional\b|"
    r"intent\b|target\b|pointer\b|allocatable\b|volatile\b|asynchronous\b|"
    r"value\b|sequence\b|format\b|\d+\s+format\b)",
    re.I,
)
_DECL = re.compile(
    r"^\s*(?:" + _TYPE + r"(?:\s*\*\s*\d+|\s*\([^)]*\))?"
    r"|(?:type|class|procedure)\s*\([^)]*\))"
    r"\s*(?:,.*?)?::",
    re.I,
)
_OLD_DECL = re.compile(
    r"^\s*" + _TYPE + r"(?:\s*\*\s*\d+|\s*\([^)]*\))?\s+[a-z_]\w*"
    r"(?:\s*\([^=]*\))?(?:\s*,\s*[a-z_]\w*(?:\s*\([^=]*\))?)*\s*$",
    re.I,
)
_ASSIGN = re.compile(
    r"^\s*[a-z_]\w*\s*(?:\(.*?\))?"
    r"(?:\s*%\s*[a-z_]\w*\s*(?:\(.*?\))?)*\s*=(?!=)",
    re.I,
)
_IFACE_BEGIN = re.compile(r"^\s*(abstract\s+)?interface\b", re.I)
_IFACE_END = re.compile(r"^\s*end\s*interface\b", re.I)
_TYPEDEF_BEGIN = re.compile(
    r"^\s*type\s*(?:,[^:]*)?(?:::)?\s*[a-z_]\w*\s*(?:\([^)]*\))?\s*$", re.I
)
_TYPEDEF_END = re.compile(r"^\s*end\s*type\b", re.I)


def is_fixed_form(path: str) -> bool:
    """Return whether ``path`` is fixed-form Fortran (by its suffix)."""
    return pathlib.PurePosixPath(path).suffix.lower() == ".f"


def _strip_comment(line: str) -> str:
    """Drop a trailing ``!`` comment outside string literals."""
    quote = ""
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "!":
            return line[:i]
    return line


def _logical_statements(
    lines: list[str], fixed: bool
) -> list[tuple[str, list[int]]]:
    """Group source lines into statements of ``(text, 1-based lines)``."""
    out: list[tuple[str, list[int]]] = []
    cur: tuple[str, list[int]] | None = None
    for n, raw in enumerate(lines, start=1):
        if fixed:
            if raw[:1] in ("c", "C", "*", "!", "d", "D") or not raw.strip():
                continue
            cont = len(raw) > 5 and raw[5] not in (" ", "0", "\t")
            body = _strip_comment(raw[6:] if len(raw) > 6 else "")
            if cont and cur is not None:
                cur = (cur[0] + " " + body.strip(), cur[1] + [n])
                out[-1] = cur
                continue
            cur = (body, [n])
            out.append(cur)
            continue
        stripped = raw.strip()
        if cur is not None and out and out[-1] is cur and cur[0].endswith("&"):
            text = stripped[1:] if stripped.startswith("&") else stripped
            joined = cur[0][:-1] + " " + _strip_comment(text).rstrip()
            cur = (joined, cur[1] + [n])
            out[-1] = cur
            continue
        if not stripped or stripped.startswith(("!", "#")):
            cur = None
            continue
        cur = (_strip_comment(raw).rstrip(), [n])
        out.append(cur)
    return out


def body_statement_lines(text: str, path: str) -> set[int]:
    """Return the 1-based body-statement lines of a source file.

    Args:
        text: Decoded source text.
        path: Upstream path; its suffix selects fixed or free form.

    Returns:
        Line numbers of executable statements of procedures, including
        the continuation lines of those statements.
    """
    fixed = is_fixed_form(path)
    keep: set[int] = set()
    iface = 0
    typedef = 0
    for stmt, nums in _logical_statements(text.splitlines(), fixed):
        s = stmt.strip()
        if _IFACE_END.match(s):
            iface = max(0, iface - 1)
            continue
        if _IFACE_BEGIN.match(s):
            iface += 1
            continue
        if iface:
            continue
        if _TYPEDEF_END.match(s):
            typedef = max(0, typedef - 1)
            continue
        if _TYPEDEF_BEGIN.match(s) and not re.match(
            r"^\s*type\s+is\b", s, re.I
        ):
            typedef += 1
            continue
        if typedef:
            continue
        if "::" not in s and _ASSIGN.match(s):
            keep.update(nums)
            continue
        if (
            _HEADER.match(s)
            or _UNIT_END.match(s)
            or _NON_EXEC.match(s)
            or _DECL.match(s)
            or _OLD_DECL.match(s)
        ):
            continue
        keep.update(nums)
    return keep
