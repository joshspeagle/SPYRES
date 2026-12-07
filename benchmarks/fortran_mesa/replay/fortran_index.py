# SPDX-License-Identifier: GPL-3.0-or-later
"""Small free-form Fortran reader for the replay probe generator.

Indexes the routines of a MESA source tree well enough to (a) recover each
routine's dummy arguments with their declared type, kind, intent, rank and
attributes, and (b) locate every call site of a routine with the caller's
scope, the actual-argument texts and the exact source lines of the call
statement. It is not a Fortran compiler: anything it cannot classify is
reported, never guessed.

Only ``.f90`` files under the requested package directories are read; test,
test-suite, development-case, offline table-builder (``*_builder``),
plotter, preprocessor and hook-stub (``other``) directories are
excluded because they are not on the run path of a star, binary or astero
case.
"""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass, field

EXCLUDED_DIR_NAMES = frozenset(
    {
        "test",
        "test_suite",
        "plotter",
        "preprocessor",
        "other",
        "make",
        "build",
        "docs",
        "work",
        "dev_cases",
    }
)

_TYPE_START = re.compile(
    r"^(real|integer|logical|character|complex|double\s+precision|"
    r"type\s*\(|class\s*\(|procedure\s*\()",
    re.IGNORECASE,
)
_UNIT_START = re.compile(
    r"^(?P<prefix>(?:(?:recursive|pure|elemental|impure|module|"
    r"real\s*\([^)]*\)|integer|logical|real|"
    r"type\s*\([^)]*\)|character\s*\([^)]*\))\s+)*)"
    r"(?P<kind>subroutine|function)\s+(?P<name>\w+)\s*"
    r"(?:\((?P<args>[^)]*)\))?\s*(?:result\s*\(\s*(?P<result>\w+)\s*\))?"
    r"\s*(?:bind\s*\(.*\))?\s*$",
    re.IGNORECASE,
)
_MODULE_START = re.compile(r"^module\s+(\w+)\s*$", re.IGNORECASE)
_END = re.compile(
    r"^end(?:\s*(?P<what>subroutine|function|module|interface|program)"
    r"(?:\s+\w+)?)?\s*$",
    re.IGNORECASE,
)
_USE = re.compile(
    r"^use\s*(?:,\s*\w+\s*::)?\s*(?P<mod>\w+)\s*(?P<rest>,.*)?$", re.IGNORECASE
)
_CALL = re.compile(r"\bcall\s+(?P<name>[\w%\s]+?)\s*(?:\(|$)", re.IGNORECASE)


@dataclass
class Statement:
    """One logical Fortran statement with its physical line span."""

    code: str  # comment-free, continuation-joined text
    first: int  # 0-based index of the first physical line
    last: int  # 0-based index of the last physical line


@dataclass
class Entity:
    """One declared entity (variable or dummy argument)."""

    name: str
    base: str  # real / integer / logical / character / type / class / ...
    kind: str  # text inside the type parentheses, lower-cased, or ""
    attrs: tuple[str, ...]  # lower-cased attribute words (intent(in), ...)
    dims: str | None  # dimension spec text without parentheses, or None
    line: int  # 0-based physical line of the declaration
    line_last: int = -1  # 0-based last physical line of the declaration

    @property
    def intent(self) -> str | None:
        for a in self.attrs:
            m = re.match(r"intent\s*\(\s*(in\s*out|inout|in|out)\s*\)", a)
            if m:
                return m.group(1).replace(" ", "")
        return None

    @property
    def rank(self) -> int:
        if not self.dims:
            return 0
        return len(split_top(self.dims))

    def has(self, attr: str) -> bool:
        return any(a == attr or a.startswith(attr + "(") for a in self.attrs)


@dataclass
class Routine:
    """A subroutine or function with its dummies, declarations and uses."""

    name: str
    kind: str  # "subroutine" or "function"
    path: pathlib.Path
    rel: str  # path relative to the MESA root
    module: str | None
    host: Routine | None
    args: list[str]
    result: str | None
    prefix: str
    header_first: int
    header_last: int
    end_line: int = -1
    decls: dict[str, Entity] = field(default_factory=dict)
    uses: list[tuple[str, dict[str, str] | None]] = field(default_factory=list)
    body: list[Statement] = field(default_factory=list)
    last_decl_line: int = -1
    has_interface_block: bool = False

    @property
    def qualname(self) -> str:
        return f"{self.rel}::{self.name}"

    def lookup(self, name: str) -> Entity | None:
        """Finds a declaration of ``name`` in this unit or its hosts."""
        unit: Routine | None = self
        low = name.lower()
        while unit is not None:
            if low in unit.decls:
                return unit.decls[low]
            unit = unit.host
        return None


@dataclass
class ModuleInfo:
    name: str
    rel: str
    uses: list[tuple[str, dict[str, str] | None]] = field(default_factory=list)
    decls: dict[str, Entity] = field(default_factory=dict)
    end_line: int = -1
    end_text: str = ""


@dataclass
class SourceFile:
    path: pathlib.Path
    rel: str
    lines: list[str]
    statements: list[Statement]
    routines: list[Routine]
    modules: list[ModuleInfo]
    stmt_unit: list[Routine | None]  # innermost routine of each statement
    stmt_module: list[ModuleInfo | None]


def strip_comment(line: str) -> str:
    """Removes a trailing ``!`` comment that is outside string literals."""
    quote = ""
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "!":
            return line[:i]
    return line


def split_top(text: str, sep: str = ",") -> list[str]:
    """Splits ``text`` on ``sep`` outside parentheses, brackets and quotes."""
    out: list[str] = []
    depth = 0
    quote = ""
    cur: list[str] = []
    for ch in text:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == sep and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail or out:
        out.append(tail)
    return out


def matching_paren(text: str, open_idx: int) -> int:
    """Index of the parenthesis closing the one at ``open_idx``."""
    depth = 0
    quote = ""
    for i in range(open_idx, len(text)):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = ""
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"unbalanced parentheses in: {text}")


def logical_statements(lines: list[str]) -> list[Statement]:
    """Joins free-form continuation lines into logical statements."""
    stmts: list[Statement] = []
    buf = ""
    first = -1
    for i, raw in enumerate(lines):
        stripped = raw.strip()
        if stripped.startswith("#"):
            continue
        code = strip_comment(raw).rstrip()
        if not code.strip():
            if buf:
                # Blank or comment line inside a continuation.
                continue
            continue
        part = code.strip()
        if buf and part.startswith("&"):
            part = part[1:].lstrip()
        cont = part.endswith("&")
        if cont:
            part = part[:-1].rstrip()
        if not buf:
            first = i
        buf = f"{buf} {part}" if buf else part
        if not cont:
            for piece in split_top(buf, ";") if ";" in buf else [buf]:
                if piece.strip():
                    stmts.append(Statement(piece.strip(), first, i))
            buf = ""
    return stmts


def _parse_type_decl(code: str) -> tuple[str, str, list[str], str] | None:
    """Splits a type declaration into (base, kind, attrs, entity list)."""
    m = _TYPE_START.match(code)
    if not m:
        return None
    head = m.group(1).lower()
    base = re.sub(r"\s*\($", "", head).replace("double precision", "double")
    pos = m.end()
    kind = ""
    if head.endswith("("):
        close = matching_paren(code, pos - 1)
        kind = code[pos:close].strip().lower()
        pos = close + 1
    else:
        rest = code[pos:].lstrip()
        if rest.startswith("("):
            open_idx = code.index("(", pos)
            close = matching_paren(code, open_idx)
            kind = code[open_idx + 1 : close].strip().lower()
            pos = close + 1
        elif rest.startswith("*"):
            m2 = re.match(r"\s*\*\s*(\d+|\(\*\))", code[pos:])
            if m2:
                kind = m2.group(1)
                pos += m2.end()
    rest = code[pos:]
    if base == "procedure":
        return None
    if "::" in rest:
        attr_text, ents = rest.split("::", 1)
        attrs = [a.strip().lower() for a in split_top(attr_text) if a.strip()]
    else:
        # Old style ``real(dp) x, y`` without ``::``.
        if rest and not rest[0].isspace() and rest[0] != ",":
            return None
        attrs = []
        ents = rest
    if base in ("type", "class") and not kind:
        return None
    return base, kind, attrs, ents


def _entities(
    base: str,
    kind: str,
    attrs: list[str],
    ents: str,
    line: int,
    line_last: int,
) -> list[Entity]:
    dim_attr = None
    for a in attrs:
        m = re.match(r"dimension\s*\((.*)\)$", a)
        if m:
            dim_attr = m.group(1).strip()
    out: list[Entity] = []
    for ent in split_top(ents):
        ent = (
            ent.split("=", 1)[0].strip()
            if "=>" not in ent
            else (ent.split("=>", 1)[0].strip())
        )
        m = re.match(r"^(\w+)\s*(\((.*)\))?\s*(\*\s*\S+)?$", ent)
        if not m:
            continue
        dims = m.group(3).strip() if m.group(2) else dim_attr
        out.append(
            Entity(
                name=m.group(1),
                base=base,
                kind=kind,
                attrs=tuple(attrs),
                dims=dims,
                line=line,
                line_last=line_last,
            )
        )
    return out


def _parse_use(code: str) -> tuple[str, dict[str, str] | None] | None:
    m = _USE.match(code)
    if not m:
        return None
    mod = m.group("mod").lower()
    rest = m.group("rest") or ""
    only: dict[str, str] | None = None
    mo = re.match(r",\s*only\s*:(.*)$", rest, re.IGNORECASE)
    if mo:
        only = {}
        for item in split_top(mo.group(1)):
            if not item:
                continue
            if "=>" in item:
                local, remote = (x.strip().lower() for x in item.split("=>"))
                only[local] = remote
            else:
                nm = item.strip().lower()
                if nm.startswith(("operator", "assignment")):
                    continue
                only[nm] = nm
    return mod, only


def parse_file(path: pathlib.Path, root: pathlib.Path) -> SourceFile:
    """Parses one free-form source file into routines and statements."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n")
    stmts = logical_statements(lines)
    rel = str(path.relative_to(root))
    routines: list[Routine] = []
    modules: list[ModuleInfo] = []
    stack: list[Routine] = []
    module: ModuleInfo | None = None
    interface_depth = 0
    in_spec: dict[int, bool] = {}
    stmt_unit: list[Routine | None] = []
    stmt_module: list[ModuleInfo | None] = []
    for st in stmts:
        code = st.code
        low = code.lower()
        stmt_unit.append(stack[-1] if stack else None)
        stmt_module.append(module)
        if interface_depth:
            if re.match(r"^end\s*interface\b", low):
                interface_depth -= 1
            elif re.match(r"^(abstract\s+)?interface\b", low):
                interface_depth += 1
            continue
        if re.match(r"^(abstract\s+)?interface\b", low):
            interface_depth = 1
            if stack:
                stack[-1].has_interface_block = True
            continue
        m = _MODULE_START.match(code)
        if m and not low.startswith("module procedure"):
            module = ModuleInfo(name=m.group(1).lower(), rel=rel)
            modules.append(module)
            continue
        mu = _UNIT_START.match(code)
        if mu and not low.startswith(("end", "call")):
            args = [a.strip() for a in (mu.group("args") or "").split(",")]
            r = Routine(
                name=mu.group("name"),
                kind=mu.group("kind").lower(),
                path=path,
                rel=rel,
                module=module.name if module else None,
                host=stack[-1] if stack else None,
                args=[a for a in args if a],
                result=mu.group("result"),
                prefix=(mu.group("prefix") or "").strip().lower(),
                header_first=st.first,
                header_last=st.last,
            )
            r.last_decl_line = st.last
            routines.append(r)
            stack.append(r)
            in_spec[id(r)] = True
            stmt_unit[-1] = r
            continue
        me = _END.match(code)
        if me:
            what = (me.group("what") or "").lower()
            if what == "module" or (not what and not stack and module):
                if module is not None:
                    module.end_line = st.first
                    module.end_text = lines[st.first]
                module = None
                continue
            if what in ("subroutine", "function") or (not what and stack):
                if stack:
                    stack[-1].end_line = st.last
                    stack.pop()
                continue
            continue
        if low == "contains":
            if stack:
                in_spec[id(stack[-1])] = False
            continue
        target = stack[-1] if stack else None
        use = _parse_use(code)
        if use is not None:
            if target is not None:
                target.uses.append(use)
            elif module is not None:
                module.uses.append(use)
            continue
        if re.match(r"^(implicit|include|save|private|public|import)\b", low):
            continue
        decl = _parse_type_decl(code)
        if decl is not None:
            base, kind, attrs, ents = decl
            for e in _entities(base, kind, attrs, ents, st.first, st.last):
                if target is not None and in_spec.get(id(target)):
                    target.decls[e.name.lower()] = e
                    target.last_decl_line = st.last
                elif target is None and module is not None:
                    module.decls[e.name.lower()] = e
            continue
        if target is not None:
            if in_spec.get(id(target)):
                # First executable statement ends the specification part.
                in_spec[id(target)] = False
            target.body.append(st)
    return SourceFile(
        path=path,
        rel=rel,
        lines=lines,
        statements=stmts,
        routines=routines,
        modules=modules,
        stmt_unit=stmt_unit,
        stmt_module=stmt_module,
    )


def iter_sources(root: pathlib.Path, packages: list[str]) -> list[pathlib.Path]:
    """Lists ``.f90`` files of ``packages`` outside excluded directories."""
    out: list[pathlib.Path] = []
    for pkg in packages:
        base = root / pkg
        if not base.is_dir():
            raise FileNotFoundError(f"MESA package directory missing: {base}")
        for p in sorted(base.rglob("*.f90")):
            parts = set(p.relative_to(root).parts[1:-1])
            if parts & EXCLUDED_DIR_NAMES or any(
                d.startswith("dev_cases") or d.endswith("_builder")
                for d in parts
            ):
                continue
            out.append(p)
    return out


@dataclass
class CallSite:
    """One reference to a routine (``call`` or function reference)."""

    file: SourceFile
    stmt: Statement
    caller: Routine | None
    module: ModuleInfo | None
    form: str  # "call" or "function"
    actuals: list[str]
    head_text: str  # exact source text of ``call name(`` / ``name(``
    resolved: bool
    local: str = ""  # name as referenced at the site (may be a rename)
    note: str = ""

    @property
    def raw(self) -> str:
        return "\n".join(self.file.lines[self.stmt.first : self.stmt.last + 1])


class TreeIndex:
    """All routines and statements of the indexed MESA packages."""

    def __init__(self, root: pathlib.Path, packages: list[str]) -> None:
        self.root = root
        self.files: list[SourceFile] = [
            parse_file(p, root) for p in iter_sources(root, packages)
        ]
        self.by_name: dict[str, list[Routine]] = {}
        self.modules: dict[str, ModuleInfo] = {}
        for f in self.files:
            for r in f.routines:
                self.by_name.setdefault(r.name.lower(), []).append(r)
            for m in f.modules:
                self.modules[m.name] = m
        # remote routine name -> local names it is imported under
        self.renames: dict[str, set[str]] = {}
        # lower-case name -> statements containing ``name(``
        self.refs: dict[str, list[tuple[SourceFile, int]]] = {}
        tok = re.compile(r"(?<![\w%])([A-Za-z_]\w*)\s*\(")
        for f in self.files:
            for uses in [r.uses for r in f.routines] + [
                m.uses for m in f.modules
            ]:
                for _mod, only in uses:
                    for local, remote in (only or {}).items():
                        self.renames.setdefault(remote, set()).add(local)
            for idx, st in enumerate(f.statements):
                for name in {m.group(1).lower() for m in tok.finditer(st.code)}:
                    self.refs.setdefault(name, []).append((f, idx))

    def find(self, name: str, rel: str | None = None) -> Routine:
        """Returns the unique definition of ``name`` (optionally in ``rel``)."""
        cands = self.by_name.get(name.lower(), [])
        if rel is not None:
            cands = [r for r in cands if r.rel == rel]
        # Prefer module-level (non-contained) definitions.
        top = [r for r in cands if r.host is None]
        if len(top) == 1:
            return top[0]
        if len(cands) == 1:
            return cands[0]
        where = ", ".join(r.qualname for r in cands) or "nowhere"
        raise LookupError(f"`{name}` is defined {len(cands)} times: {where}")

    # -- name resolution -------------------------------------------------

    def _module_exports(self, mod: str, name: str, depth: int = 0) -> bool:
        """True if module ``mod`` defines or re-exports routine ``name``."""
        info = self.modules.get(mod)
        if info is None or depth > 2:
            return False
        for r in self.by_name.get(name, []):
            if r.module == mod and r.host is None:
                return True
        for used, only in info.uses:
            if only is None or name in only.values():
                if self._module_exports(used, name, depth + 1):
                    return True
        return False

    def visible(
        self,
        target: Routine,
        caller: Routine | None,
        module: ModuleInfo | None,
        local: str,
    ) -> bool:
        """True if ``local`` in the caller's scope names ``target``."""
        tname = target.name.lower()
        if module is not None and target.module == module.name:
            if target.host is None:
                return True
        unit = caller
        while unit is not None:
            if target.host is unit:
                return True
            unit = unit.host
        scopes: list[list[tuple[str, dict[str, str] | None]]] = []
        unit = caller
        while unit is not None:
            scopes.append(unit.uses)
            unit = unit.host
        if module is not None:
            scopes.append(module.uses)
        if target.module is None or target.host is not None:
            return False
        for uses in scopes:
            for mod, only in uses:
                if only is None:
                    if local == tname and self._module_exports(mod, tname):
                        return True
                elif only.get(local) == tname and self._module_exports(
                    mod, tname
                ):
                    return True
        return False

    def call_sites(self, target: Routine) -> list[CallSite]:
        """Every call statement or function reference naming ``target``."""
        tname = target.name.lower()
        out: list[CallSite] = []
        # Names under which the routine may be visible (renames).
        locals_: set[str] = {tname} | self.renames.get(tname, set())
        pat = re.compile(
            r"(?<![\w%])("
            + "|".join(map(re.escape, sorted(locals_)))
            + r")\s*\(",
            re.IGNORECASE,
        )
        cand: list[tuple[SourceFile, int]] = sorted(
            {
                (id(f), idx): (f, idx)
                for nm in locals_
                for f, idx in self.refs.get(nm, [])
            }.values(),
            key=lambda t: (t[0].rel, t[1]),
        )
        for f, idx in cand:
            st = f.statements[idx]
            caller = f.stmt_unit[idx]
            if (
                caller is not None
                and st.first <= caller.header_last
                and (st.first >= caller.header_first)
            ):
                continue  # the definition header itself
            low = st.code.lower()
            if low.startswith(("use ", "public", "private")):
                continue
            if _TYPE_START.match(st.code) and "::" in st.code:
                continue
            for m in pat.finditer(st.code):
                local = m.group(1).lower()
                pre = st.code[: m.start()].rstrip().lower()
                is_call = pre.endswith("call")
                if target.kind == "subroutine" and not is_call:
                    continue
                if target.kind == "function" and is_call:
                    continue
                if target.kind == "function" and caller is not None:
                    ent = caller.lookup(local)
                    if (
                        ent is not None
                        and ent.name.lower()
                        != (caller.result or caller.name).lower()
                    ):
                        continue  # a local variable of the same name
                open_idx = m.end() - 1
                close = matching_paren(st.code, open_idx)
                actuals = split_top(st.code[open_idx + 1 : close])
                module = f.stmt_module[idx]
                resolved = self.visible(target, caller, module, local)
                raw = "\n".join(f.lines[st.first : st.last + 1])
                head = _head_text(raw, m.group(1), is_call)
                out.append(
                    CallSite(
                        file=f,
                        stmt=st,
                        caller=caller,
                        module=module,
                        form="call" if is_call else "function",
                        actuals=[a for a in actuals if a != ""],
                        head_text=head,
                        resolved=resolved,
                        local=m.group(1),
                    )
                )
        return out


def _head_text(first_line: str, local: str, is_call: bool) -> str:
    """Exact ``call name(`` text as written in the statement's source."""
    if is_call:
        m = re.search(
            r"call\s+" + re.escape(local) + r"\s*\(", first_line, re.IGNORECASE
        )
    else:
        m = re.search(re.escape(local) + r"\s*\(", first_line, re.IGNORECASE)
    return m.group(0) if m else ""
