#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Static star-state touched sets of MESA 26.4.1 routines (state replay).

For a routine of ``star/private`` that takes the star pointer ``s``, this
script lists every ``s% <field>`` it reads and writes, including through
its callees inside the star module, and resolves each field's type and rank
from the ``star_info`` declaration (``star_data/public/star_data_def.f90``
and the files it includes). The result drives the generated state capture
of ``state_patch.py`` and the Rust field map of ``crates/spyres-replay-state``.

The analysis is flow-insensitive and conservative:

* an ``s% f`` on the left of an assignment is a write; every other
  occurrence is a read;
* an ``s% f`` passed as an actual argument takes the callee's dummy
  ``intent`` (``in`` read, ``out`` write, ``inout`` or none both); a callee
  not found in the indexed sources is treated as reading and writing it;
* an ``s`` passed to a callee in the star module is followed into the
  callee (recursively), so the sets are transitive;
* ``write``/``print`` statements and calls of the diagnostic-only routines
  in ``DIAGNOSTIC_ONLY`` are skipped: they read state only to report it on
  an error path and write none.

Reads of a field that the routine writes first are still reported as reads
(no flow analysis); the run-time snapshot check of ``state_patch.py`` then
confirms the write set against what MESA actually changed.

Usage::

    python state_sets.py --mesa-dir <MESA 26.4.1 tree> \\
        --routine micro.f90:do_eos_for_cell [--json out.json]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import sys
from typing import Any

# Routines that only report state on an error path (no state writes).
DIAGNOSTIC_ONLY = frozenset(
    {"write_eos_call_info", "mesa_error", "show_stuff", "write_kap_call_info"}
)

# Sources indexed for routine signatures (dummy intents) and bodies.
INDEX_GLOBS = (
    "star/private/*.f90",
    "star/public/*.f90",
    "*/public/*.f90",
)

_ID = r"[A-Za-z_]\w*"


# ---------------------------------------------------------------------------
# Free-form Fortran statements
# ---------------------------------------------------------------------------


def _strip_comment(line: str) -> str:
    """Drops a trailing ``!`` comment that is outside quotes."""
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


def statements(text: str) -> list[tuple[int, str]]:
    """Joins continuation lines; returns ``(first line number, statement)``."""
    out: list[tuple[int, str]] = []
    buf = ""
    start = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw).rstrip()
        if not buf:
            start = lineno
        stripped = line.strip()
        if buf and stripped.startswith("&"):
            stripped = stripped[1:]
        if stripped.endswith("&"):
            buf += stripped[:-1] + " "
            continue
        buf += stripped
        if buf.strip():
            out.append((start, buf.strip()))
        buf = ""
    return out


def split_top(text: str, sep: str = ",") -> list[str]:
    """Splits ``text`` at ``sep`` outside parentheses, brackets and quotes."""
    parts: list[str] = []
    depth = 0
    quote = ""
    cur = ""
    for ch in text:
        if quote:
            cur += ch
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def balanced(text: str, open_idx: int) -> int:
    """Index just past the parenthesis matching ``text[open_idx] == '('``."""
    depth = 0
    quote = ""
    for i in range(open_idx, len(text)):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError(f"unbalanced parentheses: {text}")


# ---------------------------------------------------------------------------
# Routines
# ---------------------------------------------------------------------------

_HEAD = re.compile(
    r"^(?:(?:recursive|pure|elemental|impure|module|integer|logical|"
    r"real\s*\(\s*\w+\s*\)|type\s*\(\s*\w+\s*\))\s+)*"
    r"(subroutine|function)\s+(" + _ID + r")\s*(\(([^)]*)\))?"
    r"(?:\s*result\s*\(\s*(" + _ID + r")\s*\))?",
    re.IGNORECASE,
)
_END = re.compile(r"^end\s*(subroutine|function)\b", re.IGNORECASE)
_DECL = re.compile(
    r"^(real|integer|logical|character|type|class|procedure)\b(.*?)::(.*)$",
    re.IGNORECASE,
)


@dataclasses.dataclass
class Routine:
    """One subroutine or function and its statements."""

    name: str
    kind: str
    file: str
    line: int
    dummies: list[str]
    result: str | None
    parent: str | None
    body: list[tuple[int, str]] = dataclasses.field(default_factory=list)
    intents: dict[str, str] = dataclasses.field(default_factory=dict)
    decls: list[tuple[int, str]] = dataclasses.field(default_factory=list)
    uses: list[str] = dataclasses.field(default_factory=list)
    end_line: int = 0


def parse_routines(path: pathlib.Path, rel: str) -> list[Routine]:
    """Parses the routines of one free-form source file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    stack: list[Routine] = []
    out: list[Routine] = []
    in_interface = 0
    for lineno, stmt in statements(text):
        low = stmt.lower()
        if re.match(r"^(abstract\s+)?interface\b", low):
            in_interface += 1
            continue
        if re.match(r"^end\s*interface\b", low):
            in_interface -= 1
            continue
        if in_interface:
            continue
        if _END.match(stmt):
            if stack:
                stack[-1].end_line = lineno
                out.append(stack.pop())
            continue
        m = _HEAD.match(stmt)
        if m and not low.startswith("end"):
            dummies = [
                d.strip().lower()
                for d in (m.group(4) or "").split(",")
                if d.strip()
            ]
            stack.append(
                Routine(
                    name=m.group(2).lower(),
                    kind=m.group(1).lower(),
                    file=rel,
                    line=lineno,
                    dummies=dummies,
                    result=(m.group(5) or "").lower() or None,
                    parent=stack[-1].name if stack else None,
                )
            )
            continue
        if not stack:
            continue
        r = stack[-1]
        if low.startswith("contains"):
            continue
        if re.match(r"^use\b", low):
            r.uses.append(stmt)
            continue
        d = _DECL.match(stmt)
        if d and not re.match(r"^(real|integer|logical)\s*\(?[^:]*=", low):
            r.decls.append((lineno, stmt))
            attrs = d.group(2).lower()
            im = re.search(r"intent\s*\(\s*(in\s*out|inout|in|out)\s*\)", attrs)
            for item in split_top(d.group(3)):
                nm = re.match(_ID, item.strip())
                if nm and im:
                    r.intents[nm.group(0).lower()] = im.group(1).replace(
                        " ", ""
                    )
            continue
        r.body.append((lineno, stmt))
    return out


class Index:
    """Routines of the indexed MESA sources, by lower-case name."""

    def __init__(self, mesa_dir: pathlib.Path) -> None:
        self.by_name: dict[str, list[Routine]] = {}
        for pattern in INDEX_GLOBS:
            for path in sorted(mesa_dir.glob(pattern)):
                rel = str(path.relative_to(mesa_dir))
                for r in parse_routines(path, rel):
                    self.by_name.setdefault(r.name, []).append(r)

    def find(self, name: str, near: Routine | None = None) -> Routine | None:
        """Routine ``name``, preferring a contained one or the same file."""
        cands = self.by_name.get(name.lower(), [])
        if not cands:
            return None
        if near is not None:
            for c in cands:
                if c.parent == near.name and c.file == near.file:
                    return c
            for c in cands:
                if c.file == near.file and c.parent is None:
                    return c
            star = [c for c in cands if c.file.startswith("star/")]
            if star:
                return star[0]
        return cands[0]

    def get(self, file: str, name: str) -> Routine:
        """Routine ``name`` defined in ``file`` (e.g. ``micro.f90``)."""
        for c in self.by_name.get(name.lower(), []):
            if c.file.endswith("/" + file) or c.file == file:
                return c
        raise SystemExit(f"{file}: no routine {name}")


# ---------------------------------------------------------------------------
# star_info fields
# ---------------------------------------------------------------------------

STAR_INFO_FILES = (
    "star_data/public/star_data_step_input.inc",
    "star_data/public/star_data_step_work.inc",
    "star_data/public/star_data_procedures.inc",
    "star_data/private/star_controls.inc",
    "star_data/private/star_controls_dev.inc",
)


@dataclasses.dataclass(frozen=True)
class Field:
    """One component of ``type(star_info)``."""

    name: str
    base: str  # real, integer, logical, character, ad, other
    rank: int  # 0 scalar
    pointer: bool  # pointer or allocatable (association must be checked)
    dims: str  # declared extents of a fixed-size array, else ""
    allocatable: bool = False


def _base_of(typespec: str) -> str:
    t = typespec.lower().replace(" ", "")
    if t.startswith("real(dp)"):
        return "real"
    if t.startswith("integer(") or t.startswith("integer*"):
        return "other"
    if t.startswith("integer"):
        return "integer"
    if t.startswith("logical"):
        return "logical"
    if t.startswith("character"):
        return "character"
    if t.startswith("type(auto_diff_real_star_order1)"):
        return "ad"
    return "other"


def parse_star_info(mesa_dir: pathlib.Path) -> dict[str, Field]:
    """Components of ``type(star_info)`` by lower-case name."""
    texts = [
        (mesa_dir / f).read_text(encoding="utf-8", errors="replace")
        for f in STAR_INFO_FILES
    ]
    deff = (mesa_dir / "star_data/public/star_data_def.f90").read_text(
        encoding="utf-8", errors="replace"
    )
    m = re.search(
        r"^\s*type star_info\s*$(.*?)^\s*end type star_info",
        deff,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    if m is None:
        raise SystemExit("star_data_def.f90: no type star_info")
    texts.append(m.group(1))
    fields: dict[str, Field] = {}
    for text in texts:
        for _, stmt in statements(text):
            d = _DECL.match(stmt)
            if d is None:
                continue
            head = d.group(1) + d.group(2)
            parts = split_top(head)
            typespec = parts[0]
            attrs = [a.strip().lower() for a in parts[1:]]
            if any(a.startswith("procedure") for a in attrs) or (
                typespec.lower().startswith("procedure")
            ):
                continue
            base = _base_of(typespec)
            pointer = any(a in ("pointer", "allocatable") for a in attrs)
            dim_attr = ""
            for a in attrs:
                dm = re.match(r"dimension\s*\((.*)\)$", a)
                if dm:
                    dim_attr = dm.group(1)
            for item in split_top(d.group(3)):
                item = item.split("=")[0].strip()
                nm = re.match(r"(" + _ID + r")\s*(\((.*)\))?", item)
                if nm is None:
                    continue
                dims = nm.group(3) if nm.group(2) else dim_attr
                rank = len(split_top(dims)) if dims else 0
                fixed = "" if (pointer or ":" in dims) else dims
                fields[nm.group(1).lower()] = Field(
                    name=nm.group(1),
                    base=base,
                    rank=rank,
                    pointer=pointer,
                    dims=fixed,
                    allocatable="allocatable" in attrs,
                )
    return fields


# ---------------------------------------------------------------------------
# Touched sets
# ---------------------------------------------------------------------------

_SREF = re.compile(r"(?<![\w%])(" + _ID + r")\s*%\s*(" + _ID + r")")


@dataclasses.dataclass
class Use:
    """How one ``s%`` field is used: subscripts read and written."""

    read: set[str] = dataclasses.field(default_factory=set)
    write: set[str] = dataclasses.field(default_factory=set)
    sites: set[str] = dataclasses.field(default_factory=set)


@dataclasses.dataclass
class Touched:
    """Touched set of one routine (transitive over star callees)."""

    routine: str
    fields: dict[str, Use] = dataclasses.field(default_factory=dict)
    callees: set[str] = dataclasses.field(default_factory=set)
    unknown_callees: set[str] = dataclasses.field(default_factory=set)
    skipped: set[str] = dataclasses.field(default_factory=set)
    subfields: set[str] = dataclasses.field(default_factory=set)

    def use(self, name: str) -> Use:
        return self.fields.setdefault(name.lower(), Use())


def _subst(sub: str, cellmap: dict[str, str]) -> str:
    """Rewrites callee dummy names in a subscript into caller terms."""
    for dummy, actual in cellmap.items():
        sub = re.sub(rf"\b{dummy}\b", f"({actual})", sub)
    sub = re.sub(r"\((\w+)\)", r"\1", sub)
    return sub.replace(" ", "")


def _refs(stmt: str, sname: str) -> list[tuple[int, int, str, str]]:
    """``(start, end, field, subscript)`` of each ``<sname>% field``.

    The subscript is the text inside the parentheses that follow the field
    (``""`` when none). A further component (``s% eos_rq% x``) is folded into
    the field name as ``eos_rq%x``.
    """
    out = []
    for m in _SREF.finditer(stmt):
        if m.group(1).lower() != sname:
            continue
        name = m.group(2)
        end = m.end()
        rest = stmt[end:]
        sub = ""
        ws = len(rest) - len(rest.lstrip())
        if rest.lstrip().startswith("("):
            close = balanced(stmt, end + ws)
            sub = stmt[end + ws + 1 : close - 1]
            end = close
            rest = stmt[end:]
        sm = re.match(r"\s*%\s*(" + _ID + r")", rest)
        if sm:
            name = f"{name}%{sm.group(1)}"
            end += sm.end()
        out.append((m.start(), end, name, sub.replace(" ", "")))
    return out


def _calls(
    stmt: str, index: Index, here: Routine
) -> list[tuple[Routine | None, str, list[str], int, int]]:
    """Calls in ``stmt``: ``(callee, name, actual args, start, end)``."""
    found = []
    cm = re.match(r"^(?:if\s*\(.*\)\s*)?call\s+(" + _ID + r")\s*\(", stmt, re.I)
    if cm:
        name = cm.group(1)
        open_idx = cm.end() - 1
        close = balanced(stmt, open_idx)
        found.append(
            (
                index.find(name, here),
                name.lower(),
                split_top(stmt[open_idx + 1 : close - 1]),
                cm.start(1),
                close,
            )
        )
        return found
    # ``call name`` without an argument list (a contained routine that
    # works on the host's variables).
    bare = re.match(
        r"^(?:if\s*\(.*\)\s*)?call\s+(" + _ID + r")\s*$", stmt, re.I
    )
    if bare:
        name = bare.group(1)
        end = bare.end(1)
        found.append((index.find(name, here), name.lower(), [], 0, end))
        return found
    for fm in re.finditer(r"(?<![\w%])(" + _ID + r")\s*\(", stmt):
        name = fm.group(1).lower()
        cands = index.by_name.get(name, [])
        if not any(c.kind == "function" for c in cands):
            continue
        callee = index.find(name, here)
        if callee is None or callee.kind != "function":
            continue
        open_idx = fm.end() - 1
        close = balanced(stmt, open_idx)
        found.append(
            (
                callee,
                name,
                split_top(stmt[open_idx + 1 : close - 1]),
                fm.start(),
                close,
            )
        )
    return found


def _assign_lhs(stmt: str) -> tuple[str, str] | None:
    """``(lhs, rhs)`` of an assignment statement (also a one-line ``if``)."""
    body = stmt
    im = re.match(r"^if\s*\(", body, re.I)
    if im:
        close = balanced(body, im.end() - 1)
        body = body[close:].strip()
    am = re.match(
        r"^([A-Za-z_][\w%\s]*(?:\([^=]*\))?(?:\s*%\s*\w+)?)\s*(=>|=)(?!=)(.*)$",
        body,
    )
    if am is None:
        return None
    lhs = am.group(1).strip()
    if lhs.lower() in ("if", "do", "where", "forall"):
        return None
    return lhs, am.group(3)


def analyse(
    index: Index,
    routine: Routine,
    sname: str = "s",
    cellmap: dict[str, str] | None = None,
    touched: Touched | None = None,
    seen: set[str] | None = None,
) -> Touched:
    """Touched set of ``routine`` whose star pointer dummy is ``sname``."""
    cellmap = cellmap or {}
    touched = touched or Touched(routine=routine.name)
    seen = seen if seen is not None else set()
    key = f"{routine.file}:{routine.name}:{sname}:{sorted(cellmap.items())}"
    if key in seen:
        return touched
    seen.add(key)
    site = f"{routine.file}:{routine.name}"
    # Contained routines see the host's s; their statements are reached
    # through their calls.
    for _lineno, stmt in routine.body:
        low = stmt.lower()
        if re.match(r"^(write|print|format)\b", low) or re.match(
            r"^\d+\s+format", low
        ):
            continue
        if re.match(r"^if\s*\(.*\)\s*(write|print)\b", low):
            continue
        handled: list[tuple[int, int]] = []
        for callee, name, args, c0, c1 in _calls(stmt, index, routine):
            if name in DIAGNOSTIC_ONLY:
                touched.skipped.add(name)
                handled.append((c0, c1))
                continue
            if callee is None:
                if any(_refs(a, sname) for a in args):
                    touched.unknown_callees.add(name)
                continue
            handled.append((c0, c1))
            touched.callees.add(f"{callee.file}:{callee.name}")
            # Map actual arguments to dummies (positional, then keyword).
            pairs: list[tuple[str | None, str]] = []
            for pos, a in enumerate(args):
                km = re.match(r"^(" + _ID + r")\s*=(?!=)\s*(.*)$", a)
                if km:
                    pairs.append((km.group(1).lower(), km.group(2)))
                else:
                    dummy = (
                        callee.dummies[pos]
                        if pos < len(callee.dummies)
                        else None
                    )
                    pairs.append((dummy, a))
            sub_cell: dict[str, str] = {}
            follow_s: str | None = None
            for dummy, a in pairs:
                if a.strip().lower() == sname:
                    follow_s = dummy
                elif dummy is not None and re.fullmatch(r"[\w\s+\-*]+", a):
                    sub_cell[dummy] = (
                        _subst(a, cellmap) if cellmap else a.replace(" ", "")
                    )
            for dummy, a in pairs:
                refs = _refs(a, sname)
                if not refs:
                    continue
                whole = (
                    len(refs) == 1
                    and refs[0][0] == 0
                    and refs[0][1] == len(a.strip())
                )
                intent = callee.intents.get(dummy or "", "")
                for _, _, fname, sub in refs:
                    use = touched.use(fname)
                    use.sites.add(site)
                    sub_c = _subst(sub, cellmap)
                    if whole and intent == "out":
                        use.write.add(sub_c)
                    elif whole and intent == "in":
                        use.read.add(sub_c)
                    else:
                        use.read.add(sub_c)
                        if whole:
                            use.write.add(sub_c)
            if follow_s is not None and callee.file.startswith("star/"):
                analyse(index, callee, follow_s, sub_cell, touched, seen)
            elif callee.parent == routine.name and callee.file == routine.file:
                # A contained routine sees the host's s and k.
                analyse(index, callee, sname, cellmap, touched, seen)
        # Assignment target.
        lhs_rhs = _assign_lhs(stmt)
        lhs_refs = []
        if lhs_rhs is not None:
            lhs_refs = _refs(lhs_rhs[0], sname)
            if lhs_refs and lhs_refs[0][0] == 0:
                _, _, fname, sub = lhs_refs[0]
                use = touched.use(fname)
                use.write.add(_subst(sub, cellmap))
                use.sites.add(site)
                # subscripts on the lhs are reads of other fields
                for _, _, f2, s2 in _refs(sub, sname):
                    u2 = touched.use(f2)
                    u2.read.add(_subst(s2, cellmap))
                    u2.sites.add(site)
                stmt_rest = lhs_rhs[1]
            else:
                stmt_rest = stmt
        else:
            stmt_rest = stmt
        offset = len(stmt) - len(stmt_rest)
        for r0, _r1, fname, sub in _refs(stmt_rest, sname):
            a0 = r0 + offset
            if any(c0 <= a0 < c1 for c0, c1 in handled):
                continue
            use = touched.use(fname)
            use.read.add(_subst(sub, cellmap))
            use.sites.add(site)
    return touched


# ---------------------------------------------------------------------------
# Classification and report
# ---------------------------------------------------------------------------


def cell_offset(expr: str, cell: str = "k") -> int | None:
    """Offset ``n`` when ``expr`` is ``cell + n`` (parentheses allowed).

    Substituting callee dummies leaves nested parentheses such as
    ``(((k+1)))-1``; any expression of ``cell``, integer literals, ``+``,
    ``-`` and parentheses that is linear in ``cell`` with unit coefficient
    counts.
    """
    toks = re.findall(rf"{cell}\b|\d+|[-+()]|\S", expr.replace(" ", ""))
    pos = 0

    def atom() -> tuple[int, int]:
        nonlocal pos
        if pos >= len(toks):
            raise ValueError
        tok = toks[pos]
        pos += 1
        if tok == "(":
            val = linear()
            if pos >= len(toks) or toks[pos] != ")":
                raise ValueError
            pos += 1
            return val
        if tok in "+-":
            c, n = atom()
            return (c, n) if tok == "+" else (-c, -n)
        if tok == cell:
            return 1, 0
        if tok.isdigit():
            return 0, int(tok)
        raise ValueError

    def linear() -> tuple[int, int]:
        nonlocal pos
        c, n = atom()
        while pos < len(toks) and toks[pos] in "+-":
            sign = 1 if toks[pos] == "+" else -1
            pos += 1
            c2, n2 = atom()
            c, n = c + sign * c2, n + sign * n2
        return c, n

    try:
        coef, off = linear()
    except ValueError:
        return None
    if pos != len(toks) or coef != 1:
        return None
    return off


def classify_sub(sub: str, rank: int, cell: str = "k") -> str:
    """Classifies a subscript: ``scalar``, ``cell±n``, ``whole``, ``other``.

    Only the last subscript (the cell index in ``star_info``) decides:
    ``s% xa(j, k-1)`` is ``cell-1`` (the whole column ``(:, k-1)`` is
    captured), ``s% r(k)`` is ``cell``.
    """
    if rank == 0:
        return "scalar"
    if not sub:
        return "whole"
    parts = split_top(sub)
    last = parts[-1].replace(" ", "")
    off = cell_offset(last, cell)
    if off is not None:
        return "cell" if off == 0 else f"cell{off:+d}"
    if last == ":" or re.fullmatch(r"1:\w+(%\w+)?", last):
        return "whole"
    return "other"


def report(touched: Touched, fields: dict[str, Field]) -> dict[str, Any]:
    """JSON-ready touched set with resolved types and access classes."""
    reads: dict[str, Any] = {}
    writes: dict[str, Any] = {}
    unresolved: list[str] = []
    for name in sorted(touched.fields):
        use = touched.fields[name]
        base_name = name.split("%")[0]
        f = fields.get(base_name)
        if f is None or "%" in name:
            unresolved.append(name)
            continue
        entry_base = {
            "name": f.name,
            "base": f.base,
            "rank": f.rank,
            "pointer": f.pointer,
            "dims": f.dims,
        }
        if use.read:
            reads[f.name] = {
                **entry_base,
                "access": sorted({classify_sub(s, f.rank) for s in use.read}),
                "subscripts": sorted(use.read),
            }
        if use.write:
            writes[f.name] = {
                **entry_base,
                "access": sorted({classify_sub(s, f.rank) for s in use.write}),
                "subscripts": sorted(use.write),
            }
    return {
        "routine": touched.routine,
        "reads": reads,
        "writes": writes,
        "callees": sorted(touched.callees),
        "unknown_callees": sorted(touched.unknown_callees),
        "skipped_diagnostics": sorted(touched.skipped),
        "unresolved": unresolved,
    }


def touched_set(
    mesa_dir: pathlib.Path,
    spec: str,
    index: Index | None = None,
    fields: dict[str, Field] | None = None,
) -> dict[str, Any]:
    """Touched set of ``<file>:<routine>`` as a JSON-ready dict."""
    index = index or Index(mesa_dir)
    fields = fields or parse_star_info(mesa_dir)
    file, name = spec.split(":")
    routine = index.get(file, name)
    t = analyse(index, routine)
    out = report(t, fields)
    out["file"] = routine.file
    out["line"] = routine.line
    out["end_line"] = routine.end_line
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    p.add_argument("--routine", action="append", required=True)
    p.add_argument("--json", type=pathlib.Path, default=None)
    args = p.parse_args(argv)
    index = Index(args.mesa_dir)
    fields = parse_star_info(args.mesa_dir)
    result = {
        spec: touched_set(args.mesa_dir, spec, index, fields)
        for spec in args.routine
    }
    for spec, r in result.items():
        print(
            f"{spec}: {len(r['reads'])} read, {len(r['writes'])} written; "
            f"callees {r['callees']}; unknown {r['unknown_callees']}; "
            f"skipped {r['skipped_diagnostics']}; unresolved {r['unresolved']}"
        )
    if args.json:
        args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
