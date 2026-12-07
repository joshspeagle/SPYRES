# SPDX-License-Identifier: GPL-3.0-or-later
"""Generates ``probes.toml`` entries and Rust adapter scaffolds from MESA.

Declaring a replay family used to mean copying a routine's dummy-argument
list, types and call-site text into ``probes.toml`` by hand. This tool reads
the MESA ``26.4.1`` source tree instead:

* ``emit``: for one routine, writes the ``[[probes]]`` entry (schema, wrapper
  signature, declarations, emit overrides, call head and the call-site
  anchors of every instrumentable call of the routine in the indexed
  packages). Each argument kind the capture format cannot hold, and each call
  site that cannot be instrumented, is reported with its reason; nothing is
  dropped silently. A request file (``probe_requests.toml``) may add the few
  hand-written quirks a family needs (for example the pre-call value of an
  ``intent(out)`` argument that upstream leaves unassigned).
* ``census``: classifies every routine named in the port manifest's
  ``routine_map`` tables and counts the unsupported argument kinds.
* ``rust``: checks the Rust counterpart named in ``routine_map`` against the
  generated schema and, where every input and output maps by name and type,
  prints a declarative adapter scaffold for ``spyres-replay``.

Usage::

    python probe_gen.py emit --mesa-root $MESA_DIR --routine set_MLT
    python probe_gen.py emit --mesa-root $MESA_DIR --request TDC
    python probe_gen.py census --mesa-root $MESA_DIR --json census.json
    python probe_gen.py rust --mesa-root $MESA_DIR --routine kap_get

The generated entry is validated by ``replay_patch.py --check`` against an
overlay tree before use.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import pathlib
import re
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import replay_patch
from fortran_index import (
    CallSite,
    Entity,
    Routine,
    TreeIndex,
    matching_paren,
    split_top,
)

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_REQUESTS = HERE / "probe_requests.toml"
PORT_MANIFEST_DIR = REPO_ROOT / "benchmarks" / "dashboard" / "port_manifest"

DEFAULT_PACKAGES = [
    "star",
    "star_data",
    "turb",
    "kap",
    "neu",
    "net",
    "rates",
    "eos",
    "chem",
    "atm",
    "ionization",
    "auto_diff",
    "math",
    "num",
    "mtx",
    "interp_1d",
    "interp_2d",
    "utils",
    "const",
    "binary",
    "astero",
    "colors",
]
CONTEXT_FIELDS = ("site", "id", "model", "solver_iter", "k")
# Names used by the generated writer subroutine; dummies with these names are
# renamed in the writer (``fm_<name>``).
WRITER_RESERVED = frozenset(
    {
        "s",
        "k",
        "site",
        "buf",
        "n",
        "u",
        "tmp",
        "j",
        "ierr_rq",
        "rq",
        "config_written",
        "id",
        "model",
        "solver_iter",
    }
)
AD_STAR = "auto_diff_real_star_order1"
HANDLE_NAMES = re.compile(r"(^|_)handle$", re.IGNORECASE)
STATE_PTR_CALLS = re.compile(
    r"\b(star_ptr|get_star_ptr|eos_ptr|kap_ptr|get_kap_ptr|get_net_ptr|"
    r"get_net_rate_ptrs|get_binary_ptr|binary_ptr|get_colors_ptr)\s*\(",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Argument classification
# ---------------------------------------------------------------------------


@dataclass
class ArgSpec:
    """Capture classification of one dummy argument."""

    name: str
    intent: str | None
    field_type: str | None  # schema type (i l s r a v iv) or None
    decl_type: str | None  # writer declaration type (adds m2)
    dims: str | None = None  # explicit writer dims when exact
    unsupported: str | None = None  # reason when not capturable
    notes: list[str] = field(default_factory=list)

    @property
    def is_output(self) -> bool:
        return self.intent in ("out", "inout")


def _dims_names(dims: str) -> set[str]:
    return {
        t.lower()
        for t in re.findall(r"[A-Za-z_]\w*", dims)
        if t.lower() not in {"size", "len", "kind"}
    }


def classify_arg(r: Routine, name: str) -> ArgSpec:
    """Maps one dummy argument to a capture field type or a reason."""
    ent: Entity | None = r.decls.get(name.lower())
    if ent is None:
        return ArgSpec(
            name,
            None,
            None,
            None,
            unsupported="undeclared (implicit type or procedure)",
        )
    intent = ent.intent
    spec = ArgSpec(name, intent, None, None)
    if ent.base == "procedure":
        spec.unsupported = "procedure dummy"
        return spec
    if ent.base == "type" and ent.kind.replace(" ", "") == "star_info":
        spec.unsupported = "star_info (s): reads star state"
        return spec
    if ent.base == "type" and ent.kind.replace(" ", "").endswith("_info"):
        spec.unsupported = f"handle/info derived type `{ent.kind}`"
        return spec
    if ent.has("pointer"):
        if ent.rank == 0 or intent not in (None, "in"):
            spec.unsupported = "pointer dummy"
            return spec
        # A pointer array the callee only reads is captured by value.
        intent = spec.intent = "in"
        spec.notes.append(
            "pointer array taken as input: check the callee neither writes "
            "through it nor re-associates it"
        )
    if ent.has("allocatable"):
        spec.unsupported = "allocatable dummy"
        return spec
    if ent.has("optional"):
        spec.unsupported = "optional dummy"
        return spec
    if intent is None:
        spec.unsupported = "no intent (unknown direction)"
        return spec
    if intent == "inout":
        spec.unsupported = "intent(inout): wrapper records post-call value only"
        return spec
    rank = ent.rank
    if rank and ent.dims and "*" in ent.dims:
        spec.unsupported = "assumed-size array (*)"
        return spec
    base, kind = ent.base, ent.kind.replace(" ", "")
    if base in ("type", "class"):
        if kind == "star_info":
            spec.unsupported = "star_info (s): reads star state"
        elif kind == AD_STAR and rank == 0:
            spec.field_type = spec.decl_type = "a"
        elif kind.startswith("auto_diff"):
            spec.unsupported = f"auto_diff type `{kind}`" + (
                f" rank {rank}" if rank else ""
            )
        else:
            spec.unsupported = f"derived type `{kind}`"
        return spec
    if base == "real" and kind in ("dp", "8", "kind=dp", "real64"):
        if rank == 0:
            spec.field_type = spec.decl_type = "r"
        elif rank == 1:
            spec.field_type = spec.decl_type = "v"
        elif rank == 2:
            spec.field_type, spec.decl_type = "v", "m2"
            spec.notes.append("rank-2 real flattened column-major")
        else:
            spec.unsupported = f"real(dp) rank {rank}"
    elif base == "real" or base == "double":
        spec.unsupported = f"real kind `{kind or 'default'}`"
    elif base == "integer" and kind in ("", "4", "kind=4"):
        if rank == 0:
            spec.field_type = spec.decl_type = "i"
            if HANDLE_NAMES.search(name):
                spec.notes.append("handle: replay needs a CONFIG block")
            elif name.lower() == "id":
                spec.notes.append("star id: may read star state")
        elif rank == 1:
            spec.field_type = spec.decl_type = "iv"
        else:
            spec.unsupported = f"integer rank {rank}"
    elif base == "integer":
        spec.unsupported = f"integer kind `{kind}`"
    elif base == "logical":
        if rank == 0:
            spec.field_type = spec.decl_type = "l"
        else:
            spec.unsupported = f"logical rank {rank}"
    elif base == "character":
        if rank == 0:
            spec.field_type = spec.decl_type = "s"
            spec.notes.append("string must be non-empty and space-free")
        else:
            spec.unsupported = f"character rank {rank}"
    else:
        spec.unsupported = f"type `{base}({kind})`"
    if spec.unsupported is None and rank and ent.dims:
        dims = ent.dims.replace(" ", "")
        if set(dims.split(",")) == {":"}:
            spec.dims = None
        else:
            dummies = {a.lower() for a in r.args}
            if _dims_names(dims) <= dummies:
                spec.dims = dims
            else:
                spec.notes.append(
                    f"explicit shape ({dims}) uses non-argument names; "
                    "writer declares assumed shape"
                )
    return spec


def function_result(r: Routine) -> ArgSpec | None:
    """Classification of a function's result as an ``out_`` field."""
    if r.kind != "function":
        return None
    rname = r.result or r.name
    ent = r.decls.get(rname.lower())
    if ent is None:
        m = re.match(
            r"(real\s*\(\s*dp\s*\)|integer|logical|"
            r"type\s*\(\s*(\w+)\s*\))",
            r.prefix,
            re.IGNORECASE,
        )
        if not m:
            return ArgSpec(
                rname,
                "out",
                None,
                None,
                unsupported="function result type not found",
            )
        pre = m.group(1).lower().replace(" ", "")
        mapping = {"real(dp)": "r", "integer": "i", "logical": "l"}
        ty = mapping.get(pre)
        if ty is None and m.group(2) and m.group(2).lower() == AD_STAR:
            ty = "a"
        if ty is None:
            return ArgSpec(
                rname, "out", None, None, unsupported=f"function result `{pre}`"
            )
        return ArgSpec(rname, "out", ty, ty)
    fake = Entity(
        ent.name,
        ent.base,
        ent.kind,
        tuple([*ent.attrs, "intent(out)"]),
        ent.dims,
        ent.line,
    )
    tmp = Routine(
        r.name, r.kind, r.path, r.rel, r.module, r.host, [rname], None, "", 0, 0
    )
    tmp.decls[rname.lower()] = fake
    return classify_arg(tmp, rname)


_TOKEN = re.compile(r"(?<![\w%])([A-Za-z_]\w*)")


def hidden_state_notes(r: Routine, index: TreeIndex | None = None) -> list[str]:
    """Static hints that a routine reads state beyond its arguments.

    A superset check only for the cases a source scan can see: handle or
    star pointer lookups, host-associated variables of a contained routine,
    non-parameter variables of the routine's own module, and file I/O.
    Variables imported from other modules are not traced.
    """
    notes: set[str] = set()
    if not r.args:
        notes.add("no arguments")
    own = set(r.decls)
    host_vars: set[str] = set()
    unit = r.host
    while unit is not None:
        host_vars |= set(unit.decls)
        unit = unit.host
    mod_vars: set[str] = set()
    if index is not None and r.module in index.modules:
        mod_vars = {
            n
            for n, e in index.modules[r.module].decls.items()
            if not e.has("parameter")
        }
    for st in r.body:
        m = STATE_PTR_CALLS.search(st.code)
        if m:
            notes.add(f"looks up handle/star state via {m.group(1)}")
        if re.match(r"^(open|read)\s*\(", st.code, re.IGNORECASE):
            notes.add("file I/O")
        toks = {t.lower() for t in _TOKEN.findall(st.code)} - own
        hv = sorted(toks & host_vars)
        if hv:
            notes.add("host-associated: " + ", ".join(hv[:4]))
        mv = sorted(toks & mod_vars)
        if mv:
            notes.add("module variables: " + ", ".join(mv[:4]))
    return sorted(notes)


# ---------------------------------------------------------------------------
# Family construction
# ---------------------------------------------------------------------------


@dataclass
class SiteReport:
    """One call site with its instrumentation status."""

    where: str
    status: str  # "instrumented" or reason
    notes: list[str] = field(default_factory=list)


@dataclass
class Family:
    """Everything needed to emit one ``[[probes]]`` entry."""

    family: str
    routine: Routine
    args: list[ArgSpec]
    result: ArgSpec | None
    omitted: list[str]
    request: dict[str, Any]
    sites: list[tuple[int, CallSite]] = field(default_factory=list)
    site_reports: list[SiteReport] = field(default_factory=list)
    file_spec: str = ""
    end_anchor: str = ""
    # further caller files: file spec -> ``end module`` line
    extra_end_anchors: dict[str, str] = field(default_factory=dict)
    call_head: str = ""
    k_expr: str = "k"
    site_k: dict[int, str] = field(default_factory=dict)
    # function sites: id(CallSite) -> "after" (record ``lhs``) or "before"
    # (re-evaluate the pure function ahead of the statement)
    site_modes: dict[int, str] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def param(self, name: str) -> str:
        """Writer parameter name for dummy ``name``."""
        return f"fm_{name}" if name.lower() in WRITER_RESERVED else name

    def field_name(self, a: ArgSpec) -> str:
        base = (
            a.name
            if a.name.lower() not in CONTEXT_FIELDS
            else (f"{a.name}_arg")
        )
        return f"out_{base}" if a.is_output else base

    @property
    def unsupported(self) -> list[ArgSpec]:
        bad = [
            a for a in self.args if a.unsupported and a.name not in self.omitted
        ]
        if self.result is not None and self.result.unsupported:
            bad.append(self.result)
        return bad


def _file_spec(rel: str) -> str:
    return rel.split("/")[-1] if rel.startswith("star/private/") else rel


def _star_scope(cs: CallSite) -> tuple[bool, bool]:
    """(has ``s`` of type star_info, has integer ``k``) in the caller."""
    if cs.caller is None:
        return False, False
    s_ent = cs.caller.lookup("s")
    k_ent = cs.caller.lookup("k")
    # The writers take ``type (star_info), pointer :: s``.
    has_s = bool(
        s_ent
        and s_ent.base == "type"
        and s_ent.kind.replace(" ", "") == "star_info"
        and s_ent.has("pointer")
    )
    has_k = bool(k_ent and k_ent.base == "integer" and k_ent.rank == 0)
    return has_s, has_k


def _norm(expr: str) -> str:
    return re.sub(r"\s+", "", expr).lower()


def _alias_hazards(fam: Family, cs: CallSite) -> list[str]:
    """Inputs whose actual text mentions an output actual (post-call read)."""
    actual_for: dict[str, str] = {}
    positional = True
    for i, act in enumerate(cs.actuals):
        m = re.match(r"^(\w+)\s*=(?!=)\s*(.*)$", act)
        if m and m.group(1).lower() in {a.lower() for a in fam.routine.args}:
            positional = False
            actual_for[m.group(1).lower()] = m.group(2)
        elif positional and i < len(fam.routine.args):
            actual_for[fam.routine.args[i].lower()] = act
    outs = [
        _norm(actual_for.get(a.name.lower(), ""))
        for a in fam.args
        if a.is_output
    ]
    outs = [o for o in outs if o]
    hazards: list[str] = []
    for a in fam.args:
        if a.is_output or a.name in fam.omitted:
            continue
        txt = _norm(actual_for.get(a.name.lower(), ""))
        for o in outs:
            base = re.split(r"[(%]", o)[0] if "%" not in o else o.split("(")[0]
            if txt and (
                txt == o
                or re.search(r"(?<![\w%])" + re.escape(base) + r"(?![\w])", txt)
            ):
                hazards.append(
                    f"input `{a.name}` actual `{txt}` reads output `{o}` "
                    "after the call"
                )
    return hazards


def _is_simple_assignment(cs: CallSite) -> bool:
    """True for ``lhs = f(args)`` with nothing else on the right-hand side."""
    code = cs.stmt.code
    m = re.match(r"^([^=]+?)\s*=(?![=>])\s*(.*)$", code)
    if not m or _BLOCK_STMT.match(code):
        return False
    rhs = m.group(2)
    head = re.match(r"(\w+)\s*\(", rhs)
    if not head or head.group(1).lower() != cs.local.lower():
        return False
    return matching_paren(rhs, head.end() - 1) == len(rhs) - 1


def _anchor_start(text: str, lines: list[str], first: int, last: int) -> str:
    """Shortest ``\\n``-prefixed run of statement lines unique in ``text``."""
    for upto in range(first, last + 1):
        cand = "\n" + "\n".join(lines[first : upto + 1])
        if upto < last:
            cand += "\n"
        if text.count(cand) == 1:
            return cand
    raise ValueError(f"no unique start anchor for lines {first + 1}-{last + 1}")


def _anchor_end(text: str, lines: list[str], start: str, last: int) -> str:
    """End text whose first match after ``start`` closes line ``last``."""
    stop = len("\n".join(lines[: last + 1])) + 1
    begin = text.index(start) + 1
    for cand in (lines[last].strip() + "\n", lines[last] + "\n"):
        if text.index(cand, begin) + len(cand) == stop:
            return cand
    raise ValueError(f"no end anchor closing line {last + 1}")


def build_family(
    index: TreeIndex,
    routine: Routine,
    family: str,
    request: dict[str, Any] | None = None,
) -> Family:
    """Classifies arguments and call sites of ``routine`` for ``family``."""
    req = dict(request or {})
    omitted = [str(x) for x in req.get("omit", ())]
    args = [classify_arg(routine, a) for a in routine.args]
    fam = Family(
        family=family,
        routine=routine,
        args=args,
        result=function_result(routine),
        omitted=omitted,
        request=req,
    )
    for a in args:
        if a.name in omitted and a.unsupported:
            fam.problems.append(f"omitted `{a.name}` has no writer type")
    if routine.has_interface_block:
        fam.problems.append("routine declares an interface block")
    fam.problems.extend(
        f"hidden state? {n}" for n in hidden_state_notes(routine, index)
    )

    allowed_files = req.get("files")
    sites = index.call_sites(routine)
    usable: list[CallSite] = []
    for cs in sites:
        where = f"{cs.file.rel}:{cs.stmt.first + 1}"
        caller = cs.caller.name if cs.caller else "<module>"
        where += f" ({caller})"
        if not cs.resolved:
            fam.site_reports.append(SiteReport(where, "name not resolved"))
            continue
        has_s, has_k = _star_scope(cs)
        if not has_s:
            fam.site_reports.append(
                SiteReport(where, "no star_info pointer `s` in caller scope")
            )
            continue
        if cs.module is not None and cs.module.name in _star_utils_deps(index):
            fam.site_reports.append(
                SiteReport(
                    where,
                    f"module {cs.module.name} is star_utils or one of its "
                    "dependencies (a writer there would be circular)",
                )
            )
            continue
        if allowed_files and cs.file.rel not in allowed_files:
            fam.site_reports.append(SiteReport(where, "excluded by request"))
            continue
        if cs.form == "function":
            mode = _function_site_mode(fam, cs, index)
            if mode.startswith("!"):
                fam.site_reports.append(SiteReport(where, mode[1:]))
                continue
            fam.site_modes[id(cs)] = mode
        bad_kw = [kw for kw in _keywords(cs) if kw.lower() in WRITER_RESERVED]
        if bad_kw:
            fam.site_reports.append(
                SiteReport(
                    where,
                    f"keyword actual `{bad_kw[0]}` clashes with the writer",
                )
            )
            continue
        usable.append(cs)
        rep = SiteReport(where, "instrumented")
        if not has_k:
            rep.notes.append("no integer `k` in caller: context k = 0")
        if fam.site_modes.get(id(cs)) == "before":
            rep.notes.append("function re-evaluated ahead of the statement")
        if cs.form == "call":
            rep.notes.extend(_alias_hazards(fam, cs))
        fam.site_reports.append(rep)
    if not usable:
        fam.problems.append("no instrumentable call site")
        return fam
    if usable[0].form == "call":
        # ``call_head`` is one literal per family.
        common = max(
            {cs.head_text for cs in usable},
            key=lambda h: sum(cs.head_text == h for cs in usable),
        )
        reps = [r for r in fam.site_reports if r.status == "instrumented"]
        for rep, cs in zip(reps, usable, strict=True):
            if cs.head_text != common:
                rep.status = f"call head `{cs.head_text}` differs"
        usable = [cs for cs in usable if cs.head_text == common]
        fam.call_head = common
    # Primary file: the one with most sites; others get writer copies.
    by_file: dict[str, list[CallSite]] = {}
    for cs in usable:
        by_file.setdefault(cs.file.rel, []).append(cs)
    chosen = max(by_file, key=lambda f: len(by_file[f]))
    if any(k in req for k in ("pre_call", "decl_anchor")) and len(by_file) > 1:
        fam.problems.append("pre_call/decl_anchor quirks need a single file")
    for rel, group in by_file.items():
        mod = group[0].module
        if mod is None or mod.end_line < 0:
            fam.problems.append(f"{rel}: caller is not inside a module")
            return fam
        end = group[0].file.lines[mod.end_line] + "\n"
        if rel == chosen:
            fam.file_spec = _file_spec(rel)
            fam.end_anchor = end
        else:
            fam.extra_end_anchors[_file_spec(rel)] = end
    site_k = [_star_scope(cs)[1] for cs in usable]
    fam.k_expr = "k" if all(site_k) else ("0" if not any(site_k) else "{k}")
    fam.site_k = {
        id(cs): "k" if hk else "0"
        for cs, hk in zip(usable, site_k, strict=True)
    }
    first_id = int(req.get("first_site_id", 1))
    ordered = by_file[chosen] + [
        cs for rel, g in by_file.items() if rel != chosen for cs in g
    ]
    fam.sites = [(first_id + i, cs) for i, cs in enumerate(ordered)]
    return fam


_DEPS_CACHE: dict[int, set[str]] = {}


def _star_utils_deps(index: TreeIndex) -> set[str]:
    """``star_utils`` and every indexed module it uses, transitively."""
    key = id(index)
    if key not in _DEPS_CACHE:
        seen: set[str] = set()
        todo = ["star_utils"]
        by_module: dict[str, list[str]] = {}
        for f in index.files:
            for r in f.routines:
                if r.module:
                    by_module.setdefault(r.module, []).extend(
                        m for m, _ in r.uses
                    )
        while todo:
            mod = todo.pop()
            if mod in seen or mod not in index.modules:
                continue
            seen.add(mod)
            todo.extend(m for m, _ in index.modules[mod].uses)
            todo.extend(by_module.get(mod, ()))
        _DEPS_CACHE[key] = seen
    return _DEPS_CACHE[key]


def _keywords(cs: CallSite) -> list[str]:
    out = []
    for act in cs.actuals:
        m = re.match(r"^(\w+)\s*=(?![=>])", act)
        if m:
            out.append(m.group(1))
    return out


_BLOCK_STMT = re.compile(
    r"^(if|else|elseif|end|do|select|case|where|elsewhere|forall|"
    r"return|cycle|exit|write|print|read|allocate|deallocate)\b",
    re.IGNORECASE,
)


def _function_site_mode(fam: Family, cs: CallSite, index: TreeIndex) -> str:
    """``after``, ``before`` or ``!reason`` for one function reference."""
    if _is_simple_assignment(cs):
        lhs = cs.stmt.code.split("=", 1)[0].strip()
        base = re.split(r"[(%\s]", lhs)[0].lower()
        if not any(
            re.search(r"(?<![\w%])" + re.escape(base) + r"(?!\w)", a.lower())
            for a in cs.actuals
        ):
            return "after"
    code = cs.stmt.code
    is_call = code.lower().startswith("call ")
    is_assign = bool(
        re.match(r"^[\w%() ,:+\-*]+=(?![=>])", code)
    ) and not _BLOCK_STMT.match(code)
    if not (is_call or is_assign):
        return "!function reference in a conditional or block statement"
    r = fam.routine
    if any(a.is_output for a in fam.args):
        return "!function with intent(out) arguments cannot be re-evaluated"
    pure = any(w in r.prefix for w in ("pure", "elemental"))
    if not pure and hidden_state_notes(r, index):
        return "!function may hold state: re-evaluation unsafe"
    return "before"


# ---------------------------------------------------------------------------
# TOML emission (hand-written style of probes.toml)
# ---------------------------------------------------------------------------


def _q(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def _wrap_tokens(tokens: list[str], first: str, width: int = 78) -> list[str]:
    lines: list[str] = []
    cur = first
    for tok in tokens:
        cand = f"{cur} {tok}" if cur else tok
        if cur and len(cand) + 2 > width:
            lines.append(cur)
            cur = tok
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _wrap_list(items: list[str], indent: str, width: int = 88) -> str:
    out: list[str] = []
    cur = indent
    for it in items:
        piece = _q(it) + ","
        if len(cur) + len(piece) + 1 > width and cur.strip():
            out.append(cur.rstrip())
            cur = indent
        cur += piece + " "
    if cur.strip():
        out.append(cur.rstrip())
    return "\n".join(out)


def schema_fields(fam: Family) -> list[tuple[str, str]]:
    """Ordered ``(name, type)`` schema fields after the context."""
    pre = [
        (str(e["name"]), str(e["type"]))
        for e in fam.request.get("prepend_inputs", ())
    ]
    ins = [
        (fam.field_name(a), str(a.field_type))
        for a in fam.args
        if not a.is_output and a.name not in fam.omitted and a.field_type
    ]
    outs = [
        (fam.field_name(a), str(a.field_type))
        for a in fam.args
        if a.is_output and a.name not in fam.omitted and a.field_type
    ]
    if fam.result is not None and fam.result.field_type:
        outs.append((f"out_{fam.routine.name}", fam.result.field_type))
    return pre + ins + outs


def doc_range(r: Routine) -> str:
    """``first-last`` source lines of the header and dummy declarations."""
    last = r.header_last
    for a in r.args:
        ent = r.decls.get(a.lower())
        if ent is not None:
            last = max(last, ent.line_last if ent.line_last >= 0 else ent.line)
    return f"{r.header_first + 1}-{last + 1}"


def render_entry(fam: Family) -> str:
    """Renders the ``[[probes]]`` TOML entry for a buildable family."""
    r = fam.routine
    req = fam.request
    sub = str(req.get("subroutine", f"fm_replay_{fam.family.lower()}"))
    fields = schema_fields(fam)
    ctx = "site:i id:i model:i solver_iter:i k:i"
    toks = [f"{n}:{t}" for n, t in fields]
    body = _wrap_tokens(toks, "")
    schema_lines = [ctx, *body]
    schema = " \\\n".join(schema_lines)
    kind = str(req.get("kind", "kernel"))
    rank = int(req.get("rank", 1 if kind == "kernel" else 0))
    what = "Argument list" if r.kind == "subroutine" else "Arguments and result"
    readonly = (
        "every argument is read only."
        if all(not a.is_output or a.field_type for a in fam.args)
        else "read only."
    )
    doc = str(
        req.get(
            "doc",
            f"{what} of {r.name} ({r.rel}:{doc_range(r)}) after the context; "
            + readonly,
        )
    )
    sig: list[str] = [str(x) for x in req.get("wrapper_prefix", ())]
    sig += [fam.param(a) for a in r.args]
    if r.kind == "function":
        sig.append(f"fm_{r.name}_result")
    extra: list[tuple[list[str], str, str | None]] = []
    for e in req.get("extra_decls", ()):
        extra.append(([str(n) for n in e["names"]], str(e["type"]), None))
    for a in fam.args:
        if a.name in fam.omitted:
            extra.append(([fam.param(a.name)], str(a.decl_type), None))
        elif a.decl_type == "m2" or a.dims:
            dims = a.dims and re.sub(
                r"[A-Za-z_]\w*", lambda m: fam.param(m.group(0)), a.dims
            )
            extra.append(([fam.param(a.name)], str(a.decl_type), dims))
    overrides: dict[str, str] = {
        "site": "site",
        "id": "s% id",
        "model": "s% model_number",
        "solver_iter": "s% solver_iter",
        "k": "k",
    }
    for e in req.get("prepend_inputs", ()):
        overrides[str(e["name"])] = str(e["param"])
    for a in fam.args:
        if a.name in fam.omitted or not a.field_type:
            continue
        fname = fam.field_name(a)
        expr = fam.param(a.name)
        if a.decl_type == "m2":
            expr = f"reshape({expr}, [size({expr})])"
        if a.is_output or expr != fname:
            overrides[fname] = expr
    if fam.result is not None and fam.result.field_type:
        overrides[f"out_{r.name}"] = f"fm_{r.name}_result"
    overrides.update(
        {str(k): str(v) for k, v in req.get("emit_overrides", {}).items()}
    )

    banner = "# " + "=" * 77
    out = [
        banner,
        f"# {fam.family}: {r.rel}::{r.name}",
        banner,
        "[[probes]]",
        f"family = {_q(fam.family)}",
        f"kind = {_q(kind)}",
        f"rank = {rank}",
        'key_fields = ["site", "model", "solver_iter", "k"]',
        'schema = """\\',
        schema + '"""',
        *_render_element_labels(req),
        *_render_config_section(req),
        "",
        "  [probes.fortran]",
        f"  file = {_q(fam.file_spec)}",
        f"  subroutine = {_q(sub)}",
        f"  doc = {_q(doc)}",
        f"  end_anchor = {_q(fam.end_anchor)}",
    ]
    call_mode = "wrapper" if r.kind == "subroutine" else "explicit"
    out.append(f"  call_mode = {_q(call_mode)}")
    if call_mode == "wrapper":
        repl = str(
            req.get("call_repl", f"call {sub}(s, {fam.k_expr}, {{site}}, ")
        )
        out.append(f"  call_head = {_q(fam.call_head)}")
        out.append(f"  call_repl = {_q(repl)}")
    for key in ("pre_call", "decl_anchor", "decl_insert"):
        if key in req:
            out.append(f"  {key} = {_q(str(req[key]))}")
    out.append("  wrapper_signature = [")
    out.append(_wrap_list(sig, "    "))
    out.append("  ]")
    if extra:
        out.append("  extra_decls = [")
        for names, ty, dims in extra:
            names_s = ", ".join(_q(n) for n in names)
            dims_s = f", dims = {_q(dims)}" if dims else ""
            out.append(
                f"    {{ names = [{names_s}], type = {_q(ty)}{dims_s} }},"
            )
        out.append("  ]")
    if fam.extra_end_anchors:
        out.append("  extra_files = [")
        for f, end in fam.extra_end_anchors.items():
            out.append(f"    {{ file = {_q(f)}, end_anchor = {_q(end)} }},")
        out.append("  ]")
    ov = ", ".join(f"{k} = {_q(v)}" for k, v in overrides.items())
    out.append(f"  emit_overrides = {{ {ov} }}")
    out.append("")
    if call_mode == "wrapper":
        out.append("  sites = [")
        for sid, cs in fam.sites:
            text = "\n".join(cs.file.lines)
            start = _anchor_start(
                text, cs.file.lines, cs.stmt.first, cs.stmt.last
            )
            end = _anchor_end(text, cs.file.lines, start, cs.stmt.last)
            fspec = _file_spec(cs.file.rel)
            fkey = f", file = {_q(fspec)}" if fspec != fam.file_spec else ""
            if fam.k_expr == "{k}" and fam.site_k[id(cs)] != "k":
                fkey += f", k = {_q(fam.site_k[id(cs)])}"
            out.append(
                f"    {{ id = {sid}{fkey}, start = {_q(start)}, "
                f"end = {_q(end)} }},"
            )
        out.append("  ]")
    else:
        for sid, cs in fam.sites:
            out.extend(_explicit_site(fam, sub, sid, cs))
    out.extend(_render_fortran_config(req))
    return "\n".join(out) + "\n"


def _render_element_labels(req: dict[str, Any]) -> list[str]:
    raw = req.get("element_labels")
    if not isinstance(raw, dict):
        return []
    out: list[str] = []
    for field_name, spec in raw.items():
        out.append("")
        out.append(f"  [probes.element_labels.{field_name}]")
        out.append(f"  kind = {_q(str(spec['kind']))}")
        if "names" in spec:
            names = [str(n) for n in spec["names"]]
            out.append("  names = [")
            out.append(_wrap_list(names, "    "))
            out.append("  ]")
        if "groups" in spec:
            groups = ", ".join(_q(str(g)) for g in spec["groups"])
            out.append(f"  groups = [{groups}]")
        if "group_label" in spec:
            out.append(f"  group_label = {_q(str(spec['group_label']))}")
    return out


def _render_config_section(req: dict[str, Any]) -> list[str]:
    fields = req.get("config_fields")
    if not isinstance(fields, list):
        return []
    out = ["", "  [probes.config]", "  fields = ["]
    for cf in fields:
        parts = [
            f"name = {_q(str(cf['name']))}",
            f"type = {_q(str(cf['type']))}",
        ]
        if "count" in cf:
            parts.append(f"count = {int(cf['count'])}")
        out.append("    { " + ", ".join(parts) + " },")
    out.append("  ]")
    return out


def _render_fortran_config(req: dict[str, Any]) -> list[str]:
    cfg = req.get("fortran_config")
    if not isinstance(cfg, dict):
        return []
    out = ["", "    [probes.fortran.config]"]
    uses = cfg.get("uses")
    if isinstance(uses, list):
        out.append("    uses = [")
        for u in uses:
            out.append(f"      {_q(str(u))},")
        out.append("    ]")
    for key in ("handle_decl", "lookup", "status_var", "handle_var"):
        if key in cfg:
            out.append(f"    {key} = {_q(str(cfg[key]))}")
    overrides = cfg.get("emit_overrides")
    if isinstance(overrides, dict) and overrides:
        out.append("    [probes.fortran.config.emit_overrides]")
        for k, v in overrides.items():
            out.append(f"    {k} = {_q(str(v))}")
    return out


def _explicit_site(fam: Family, sub: str, sid: int, cs: CallSite) -> list[str]:
    """Anchor/insert pair for one function reference.

    ``after``: ``lhs = f(args)`` is followed by a record of the arguments and
    ``lhs``. ``before``: the statement is preceded by a record whose result
    argument re-evaluates ``f(args)`` (pure functions only).
    """
    lines = cs.file.lines
    text = "\n".join(lines)
    mode = fam.site_modes[id(cs)]
    lo, hi = cs.stmt.first, cs.stmt.last
    anchor = "\n" + "\n".join(lines[lo : hi + 1]) + "\n"
    while text.count(anchor) != 1:
        if mode == "after" and lo > 0:
            lo -= 1
        elif mode == "before" and hi + 1 < len(lines):
            hi += 1
        else:
            raise ValueError(f"no unique anchor for {cs.file.rel}:{lo + 1}")
        anchor = "\n" + "\n".join(lines[lo : hi + 1]) + "\n"
    first = lines[cs.stmt.first]
    indent = first[: len(first) - len(first.lstrip())]
    local = cs.local
    if mode == "after":
        result = cs.stmt.code.split("=", 1)[0].strip()
    else:
        result = f"{local}({', '.join(cs.actuals)})"
    if _keywords(cs):
        result = f"fm_{fam.routine.name}_result={result}"
    args = ", ".join([*cs.actuals, result])
    call = f"{indent}call {sub}(s, {fam.site_k[id(cs)]}, {{site}}, {args})"
    out = ["", "  [[probes.fortran.sites]]", f"  id = {sid}"]
    fspec = _file_spec(cs.file.rel)
    if fspec != fam.file_spec:
        out.append(f"  file = {_q(fspec)}")
    if mode == "before":
        out.append('  position = "before"')
    out += [f"  anchor = {_q(anchor)}", f"  insert = {_q(call + chr(10))}"]
    return out


def render_report(fam: Family) -> str:
    """Human-readable classification and site report."""
    r = fam.routine
    out = [f"## {fam.family}: {r.qualname} ({r.kind}, {len(r.args)} args)"]
    for a in fam.args:
        tag = a.field_type or "--"
        line = f"  {a.name:<32} intent={a.intent or '-':<5} type={tag:<3}"
        if a.name in fam.omitted:
            line += " [omitted by request]"
        if a.unsupported:
            line += f" UNSUPPORTED: {a.unsupported}"
        if a.notes:
            line += " (" + "; ".join(a.notes) + ")"
        out.append(line)
    if fam.result is not None:
        out.append(
            f"  result {fam.result.name}: "
            + (
                fam.result.field_type
                or f"UNSUPPORTED: {fam.result.unsupported}"
            )
        )
    for p in fam.problems:
        out.append(f"  PROBLEM: {p}")
    for s in fam.site_reports:
        line = f"  site {s.where}: {s.status}"
        if s.notes:
            line += " [" + "; ".join(s.notes) + "]"
        out.append(line)
    return "\n".join(out)


def buildable(fam: Family) -> bool:
    return (
        not fam.unsupported
        and bool(fam.sites)
        and not any(
            p.startswith(("no instrumentable", "omitted")) or "not inside" in p
            for p in fam.problems
        )
    )


# ---------------------------------------------------------------------------
# Port manifest and Rust counterparts
# ---------------------------------------------------------------------------


def load_routine_map() -> dict[str, list[tuple[str, str]]]:
    """``upstream_path`` -> [(routine, rust target)] from the port manifest."""
    out: dict[str, list[tuple[str, str]]] = {}
    for p in sorted(PORT_MANIFEST_DIR.glob("*.toml")):
        data = tomllib.loads(p.read_text(encoding="utf-8"))
        for f in data.get("files", ()):
            rm = f.get("routine_map") or {}
            for routine, target in rm.items():
                out.setdefault(f["upstream_path"], []).append(
                    (routine, str(target))
                )
    return out


@dataclass
class RustParam:
    name: str
    ty: str


@dataclass
class RustFn:
    path: str
    name: str
    params: list[RustParam]
    ret: str


_RUST_SCALARS = {
    "f64": "r",
    "bool": "l",
    "i32": "i",
    "i64": "i",
    "usize": "i",
    "u32": "i",
    "u8": "i",
    "isize": "i",
    "&str": "s",
    "&[f64]": "v",
    "&Vec<f64>": "v",
    "&[i32]": "iv",
    "&[usize]": "iv",
    "MesaAd": "a",
    "DualOrder1<33>": "a",
    "DualOrder1<STAR_AD_LANES>": "a",
    "&MesaAd": "a",
}


def _rust_norm(name: str) -> str:
    return name.lower().replace("_", "")


def find_rust_fn(target: str) -> RustFn | str:
    """Parses the first function named in a ``routine_map`` target."""
    path, _, rest = target.partition("::")
    fn_name = re.split(r"[+\s(]", rest.split("::")[-1])[0]
    src_path = REPO_ROOT / path
    if not src_path.is_file():
        return f"Rust file {path} not found"
    src = src_path.read_text(encoding="utf-8")
    m = re.search(
        r"pub(?:\([^)]*\))?\s+(?:const\s+)?fn\s+"
        + re.escape(fn_name)
        + r"\s*(<[^>]*>)?\s*\(",
        src,
    )
    if not m:
        return f"fn {fn_name} not found in {path}"
    open_idx = m.end() - 1
    depth = 0
    for i in range(open_idx, len(src)):
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                close = i
                break
    params_txt = src[open_idx + 1 : close]
    ret_m = re.match(
        r"\s*->\s*([^{;]+?)\s*(?:where|\{)", src[close + 1 :], re.DOTALL
    )
    ret = re.sub(r"\s+", " ", ret_m.group(1)).strip() if ret_m else ""
    params: list[RustParam] = []
    for p in split_top(params_txt.replace("<", "(").replace(">", ")")):
        if not p or ":" not in p:
            continue
        nm, ty = p.split(":", 1)
        ty = ty.strip().replace("(", "<").replace(")", ">")
        nm = re.sub(r"^\s*mut\s+", "", nm).strip()
        params.append(RustParam(nm, ty))
    return RustFn(path, fn_name, params, ret)


def rust_compat(fam: Family, target: str) -> tuple[str, str, list[str]]:
    """(status, scaffold or "", reasons) for the Rust counterpart."""
    rf = find_rust_fn(target)
    if isinstance(rf, str):
        return "no counterpart", "", [rf]
    reasons: list[str] = []
    fields = schema_fields(fam)
    ins = [(n, t) for n, t in fields if not n.startswith("out_")]
    outs = [(n, t) for n, t in fields if n.startswith("out_")]
    by_norm = {_rust_norm(n): (n, t) for n, t in ins}
    mapped: list[tuple[RustParam, str, str]] = []
    out_params: list[RustParam] = []
    for p in rf.params:
        if p.name == "self" or p.ty.startswith("&mut"):
            out_params.append(p)
            continue
        hit = by_norm.get(_rust_norm(p.name))
        rty = _RUST_SCALARS.get(p.ty.replace(" ", ""))
        if hit is None:
            reasons.append(
                f"Rust param `{p.name}: {p.ty}` has no Fortran input"
            )
            continue
        if rty is None:
            reasons.append(f"Rust param `{p.name}: {p.ty}` type not mapped")
            continue
        if rty != hit[1]:
            reasons.append(
                f"`{p.name}`: Rust {p.ty} vs Fortran field type {hit[1]}"
            )
            continue
        mapped.append((p, hit[0], hit[1]))
    used = {f for _, f, _ in mapped}
    for n, _t in ins:
        if n not in used:
            reasons.append(f"Fortran input `{n}` has no Rust parameter")
    ret = rf.ret
    ok_ret = re.sub(r"^Result<\s*(.*?)\s*,.*>$", r"\1", ret)
    ret_kind = _RUST_SCALARS.get(ok_ret.replace(" ", ""))
    non_ierr = [o for o in outs if o[0] != "out_ierr"]
    if out_params:
        reasons.append(
            "outputs through &mut parameters: "
            + ", ".join(p.name for p in out_params)
        )
    elif len(non_ierr) == 1 and ret_kind == non_ierr[0][1]:
        pass
    elif not ret:
        reasons.append("Rust fn returns nothing")
    else:
        reasons.append(
            f"return type `{ret}` not mapped to {len(non_ierr)} outputs"
        )
    if reasons:
        return "incompatible", "", reasons
    getter = {
        "r": "real",
        "i": "int",
        "l": "logical",
        "s": "str",
        "a": "ad",
        "v": "vec",
        "iv": "int_vec",
    }
    valwrap = {
        "r": "Value::Real({})",
        "i": "Value::Int({} as i64)",
        "l": "Value::Logical({})",
        "a": "Value::Ad(Box::new({}))",
    }
    crate = rf.path.split("/")[1].replace("-", "_")
    module_path = (
        rf.path.split("/src/")[1]
        .removesuffix(".rs")
        .replace("/", "::")
        .removesuffix("::lib")
        .removesuffix("::mod")
    )
    call_args = []
    for p, fname, ty in mapped:
        expr = f'rec.{getter[ty]}("{fname}")?'
        if ty in ("i",):
            expr = (
                f"{p.ty}::try_from({expr})"
                ".map_err(|e| FormatError(e.to_string()))?"
            )
        call_args.append(expr)
    res_name = non_ierr[0][0]
    ierr = any(n == "out_ierr" for n, _ in outs)
    is_result = ret.startswith("Result<")
    lines = [
        f"/// Replays one `{fam.family}` record through `{rf.name}`",
        f"/// (`{fam.routine.rel}` `{fam.routine.name}`). Generated by",
        "/// `probe_gen.py rust`; review before registering.",
        "///",
        "/// # Errors",
        "/// Returns [`FormatError`] for a record missing a field.",
        f"pub fn replay_{fam.family.lower()}(",
        "    rec: &Record,",
        ") -> Result<BTreeMap<String, Value>, FormatError> {",
        f"    let got = {crate}::{module_path}::{rf.name}(",
    ]
    lines += [f"        {a}," for a in call_args]
    lines.append("    );")
    lines.append("    let mut outs = BTreeMap::new();")
    wrap = valwrap[non_ierr[0][1]]
    if is_result:
        lines += [
            "    match got {",
            "        Ok(v) => {",
            f'            outs.insert("{res_name}".into(), '
            f"{wrap.format('v')});",
        ]
        if ierr:
            lines.append(
                '            outs.insert("out_ierr".into(), Value::Int(0));'
            )
        lines += [
            "        }",
            "        Err(_) => {",
            "            // Outputs of a failed call are undefined upstream;",
            "            // echo MESA's so only ierr is compared.",
            f'            let mesa = rec.value("{res_name}").cloned();',
            "            outs.insert(",
            f'                "{res_name}".into(),',
            "                mesa.ok_or_else(|| {",
            f'                    FormatError("missing {res_name}".into())',
            "                })?,",
            "            );",
        ]
        if ierr:
            lines.append(
                '            outs.insert("out_ierr".into(), Value::Int(-1));'
            )
        lines += ["        }", "    }"]
    else:
        lines.append(
            f'    outs.insert("{res_name}".into(), {wrap.format("got")});'
        )
        if ierr:
            lines.append('    outs.insert("out_ierr".into(), Value::Int(0));')
    lines += ["    Ok(outs)", "}"]
    return "scaffold", "\n".join(lines) + "\n", []


# ---------------------------------------------------------------------------
# Census
# ---------------------------------------------------------------------------


def census(index: TreeIndex, modules: set[str] | None) -> dict[str, Any]:
    """Classifies every ``routine_map`` routine of the indexed packages."""
    rmap = load_routine_map()
    rows: list[dict[str, Any]] = []
    for upath, entries in sorted(rmap.items()):
        pkg = upath.split("/")[0]
        if modules and pkg not in modules:
            continue
        for routine_name, target in entries:
            base = routine_name.split("::")[-1]
            cands = [
                r for r in index.by_name.get(base.lower(), []) if r.rel == upath
            ]
            row: dict[str, Any] = {
                "file": upath,
                "routine": routine_name,
                "rust": target,
            }
            if len(cands) != 1:
                row["status"] = (
                    "not found" if not cands else "ambiguous in file"
                )
                rows.append(row)
                continue
            r = cands[0]
            args = [classify_arg(r, a) for a in r.args]
            res = function_result(r)
            bad = [a.unsupported for a in args if a.unsupported]
            if res is not None and res.unsupported:
                bad.append("result: " + str(res.unsupported))
            row["kind"] = r.kind
            row["nargs"] = len(r.args)
            row["unsupported"] = bad
            row["handle"] = any(
                "handle" in n or "star id" in n for a in args for n in a.notes
            )
            row["hidden_state"] = hidden_state_notes(r, index)
            n_sites = n_star = 0
            if not bad:
                for cs in index.call_sites(r):
                    n_sites += 1
                    if cs.resolved and _star_scope(cs)[0]:
                        n_star += 1
            row["sites"] = n_sites
            row["star_sites"] = n_star
            if bad:
                row["status"] = "unsupported"
            elif row["handle"] or row["hidden_state"]:
                row["status"] = "handle-or-state"
            else:
                row["status"] = "explicit-argument"
            rows.append(row)
    return {"rows": rows}


# ---------------------------------------------------------------------------
# Verification against a declared entry and against an overlay
# ---------------------------------------------------------------------------


def manifest_from_entry(entry: str, base: pathlib.Path) -> Any:
    """Loads ``entry`` with the global header of the manifest at ``base``."""
    head = base.read_text(encoding="utf-8").split("[[probes]]", 1)[0]
    head = "\n".join(ln for ln in head.splitlines() if not ln.startswith("# ="))
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = pathlib.Path(tmp_dir) / "probe.toml"
        tmp.write_text(head + "\n" + entry, encoding="utf-8")
        return replay_patch.load_manifest(tmp)


def verify_against_declared(
    fam: Family, entry: str, probes_path: pathlib.Path, mesa_root: pathlib.Path
) -> list[str]:
    """Differences between a generated entry and the declared one.

    Compares every parsed field of the two probe specifications except the
    literal anchor text, then patches the pristine caller file with each and
    requires byte-identical Fortran: the anchors are equivalent when they
    select the same call statements.
    """
    declared = replay_patch.load_manifest(probes_path)
    generated = manifest_from_entry(entry, probes_path)
    hand = declared.by_family(fam.family)
    gen = generated.by_family(fam.family)
    diffs: list[str] = []
    for attr in (
        "kind",
        "rank",
        "key_fields",
        "schema",
        "fields",
        "config_fields",
    ):
        if getattr(hand, attr) != getattr(gen, attr):
            diffs.append(
                f"{attr}: declared {getattr(hand, attr)!r} != "
                f"generated {getattr(gen, attr)!r}"
            )
    hf, gf = hand.fortran, gen.fortran
    assert hf is not None and gf is not None
    for attr in (
        "file",
        "subroutine",
        "end_anchor",
        "call_mode",
        "doc",
        "call_head",
        "call_repl",
        "pre_call",
        "decl_anchor",
        "decl_insert",
        "wrapper_signature",
        "extra_decls",
        "extra_dims",
        "emit_overrides",
        "chem_id_field",
    ):
        if getattr(hf, attr) != getattr(gf, attr):
            diffs.append(
                f"fortran.{attr}: declared {getattr(hf, attr)!r} "
                f"!= generated {getattr(gf, attr)!r}"
            )
    if [s.site_id for s in hf.sites] != [s.site_id for s in gf.sites]:
        diffs.append("site ids differ")
    target = replay_patch.resolve_probe_file(mesa_root, hf.file)
    text = target.read_text(encoding="utf-8")
    out_h = replay_patch.patch_file_for_probes(hf.file, text, [hand], declared)
    out_g = replay_patch.patch_file_for_probes(gf.file, text, [gen], declared)
    if out_h != out_g:
        diffs.append(
            "patched Fortran differs:\n"
            + "".join(
                difflib.unified_diff(
                    out_h.splitlines(True),
                    out_g.splitlines(True),
                    "declared",
                    "generated",
                    n=1,
                )
            )
        )
    return diffs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _mesa_root(arg: str | None) -> pathlib.Path:
    root = arg or os.environ.get("MESA_DIR")
    if not root:
        raise SystemExit("pass --mesa-root or set MESA_DIR")
    p = pathlib.Path(root).expanduser()
    if not (p / "star" / "private").is_dir():
        raise SystemExit(f"{p} is not a MESA source tree")
    return p


def load_requests(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return {str(r["family"]): dict(r) for r in data.get("requests", ())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument(
        "command", choices=("emit", "census", "rust", "report", "verify")
    )
    ap.add_argument(
        "--probes",
        type=pathlib.Path,
        default=HERE / "probes.toml",
        help="verify: declared manifest to compare with",
    )
    ap.add_argument("--mesa-root", default=None)
    ap.add_argument("--packages", default=",".join(DEFAULT_PACKAGES))
    ap.add_argument("--routine", default=None)
    ap.add_argument(
        "--file", default=None, help="defining file (relative to the MESA root)"
    )
    ap.add_argument("--family", default=None)
    ap.add_argument(
        "--request", default=None, help="family name in --requests to generate"
    )
    ap.add_argument("--requests", type=pathlib.Path, default=DEFAULT_REQUESTS)
    ap.add_argument(
        "--modules", default=None, help="census: comma-separated MESA packages"
    )
    ap.add_argument("--json", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ns = ap.parse_args(argv)
    root = _mesa_root(ns.mesa_root)
    index = TreeIndex(root, [p for p in ns.packages.split(",") if p])

    if ns.command == "census":
        mods = set(ns.modules.split(",")) if ns.modules else None
        res = census(index, mods)
        if ns.json:
            ns.json.write_text(json.dumps(res, indent=1), encoding="utf-8")
        rows = res["rows"]
        ok = sum(r["status"] == "explicit-argument" for r in rows)
        print(f"{ok}/{len(rows)} routine_map routines are explicit-argument")
        return 0

    req: dict[str, Any] = {}
    if ns.request:
        req = load_requests(ns.requests).get(ns.request) or {}
        if not req:
            raise SystemExit(f"no request `{ns.request}` in {ns.requests}")
    routine_name = ns.routine or req.get("routine")
    if not routine_name:
        raise SystemExit("--routine or --request required")
    family = ns.family or req.get("family") or routine_name.upper()
    routine = index.find(routine_name, ns.file or req.get("file"))
    fam = build_family(index, routine, family, req)
    report = render_report(fam)
    if ns.command == "report":
        print(report)
        return 0
    if ns.command == "rust":
        print(report)
        rmap = load_routine_map()
        targets = [
            t
            for n, t in rmap.get(routine.rel, ())
            if n.split("::")[-1].lower() == routine.name.lower()
        ]
        if not targets:
            print("rust: no routine_map entry")
            return 1
        status, code, reasons = rust_compat(fam, targets[0])
        print(f"rust: {status} ({targets[0]})")
        for r in reasons:
            print(f"  - {r}")
        if code:
            print(code)
        return 0
    print(report, file=sys.stderr)
    if not buildable(fam):
        print(f"{family}: not buildable (see report)", file=sys.stderr)
        return 1
    entry = render_entry(fam)
    if ns.command == "verify":
        diffs = verify_against_declared(fam, entry, ns.probes, root)
        if diffs:
            print(f"{family}: generated entry differs from {ns.probes.name}")
            for d in diffs:
                print(f"  - {d}")
            return 1
        print(
            f"{family}: generated entry is equivalent to {ns.probes.name} "
            "(all parsed fields equal; patched Fortran byte-identical)"
        )
        return 0
    if ns.out:
        ns.out.write_text(entry, encoding="utf-8")
    else:
        print(entry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
