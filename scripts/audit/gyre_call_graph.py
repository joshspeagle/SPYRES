# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic call-graph reachability report for MESA 26.4.1 GYRE (#2101).

Parses all `.fypp`/`.f90` sources under `gyre/gyre/src/` (excluding
`frontend/` and `test/`), extracts modules, direct `use` imports, derived
types (and `extends(...)` bases), generic interfaces, type-bound procedure
bindings, and procedure bodies, and performs a BFS rooted at `gyre_mesa_m`'s
public entry points (`init`, `final`, `get_par`, `set_par`, `set_constant`,
`read_model`, `set_model`, `get_modes`).

Dynamic dispatch is modeled conservatively by tracking reachable derived types
(allocated/constructed via `<type>_t(` or `select type` guards on reachable
base types when the concrete type itself is constructed somewhere reachable).
`use gyre_m` (the umbrella re-export module) is NOT expanded blindly; references
inside a module using `gyre_m` resolve only to the owning module of the named
procedure, interface, or derived-type constructor.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import subprocess
import sys
import tomllib
from typing import Any

DEFAULT_BASELINE_REV = "cb2d2c4c56d968279ac33d44404ce02dad20c710"
DEFAULT_JSON_RELPATH = pathlib.Path("notes/audit/gyre_call_graph_2101.json")
GYRE_NA_RELPATH = pathlib.Path("benchmarks/dashboard/port_status_na/gyre.toml")

GYRE_MESA_ENTRY_POINTS: tuple[str, ...] = (
    "init",
    "final",
    "get_par",
    "set_par",
    "set_constant",
    "read_model",
    "set_model",
    "get_modes",
)

MOD_START_RE = re.compile(
    r"^\s*module\s+(?!procedure\b|subroutine\b|function\b)"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*$",
    re.I,
)
MOD_END_RE = re.compile(r"^\s*end\s+module\b", re.I)
USE_RE = re.compile(r"^\s*use\s+(?:,\s*intrinsic\s*::\s*)?([A-Za-z_]\w*)", re.I)
TYPE_START_RE = re.compile(
    r"^\s*type(?:\s*,\s*(?:extends\s*\(\s*([A-Za-z_]\w*)\s*\)|"
    r"[A-Za-z_]\w*)(?:\s*,\s*(?:extends\s*\(\s*([A-Za-z_]\w*)\s*\)|"
    r"[A-Za-z_]\w*))*)?\s*::\s*([A-Za-z_]\w*)\s*$",
    re.I,
)
TYPE_END_RE = re.compile(r"^\s*end\s+type\b", re.I)
TB_PROC_RE = re.compile(
    r"^\s*(?:procedure|generic)\b[^!]*?::\s*(.+)$",
    re.I,
)
IFACE_START_RE = re.compile(r"^\s*interface\s+([A-Za-z_]\w*)\b", re.I)
IFACE_END_RE = re.compile(r"^\s*end\s+interface\b", re.I)
MOD_PROC_RE = re.compile(r"^\s*module\s+procedure\s+(.+)$", re.I)
PROC_START_RE = re.compile(
    r"^\s*(?:(?:pure|elemental|impure|recursive|module)\s+)*"
    r"(?:subroutine|function)\s+([A-Za-z_][A-Za-z0-9_${}]*)",
    re.I,
)
PROC_END_RE = re.compile(r"^\s*end\s+(?:subroutine|function)\b", re.I)
SELECT_TYPE_GUARD_RE = re.compile(
    r"^\s*(?:class|type)\s+is\s*\(\s*([A-Za-z_]\w*)\s*\)", re.I
)
END_SELECT_RE = re.compile(r"^\s*end\s+select\b", re.I)
SELECT_TYPE_START_RE = re.compile(r"^\s*select\s+type\b", re.I)
STR_RE = re.compile(r"'[^']*'|\"[^\"]*\"")
IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
CALL_RE = re.compile(r"\bcall\s+([A-Za-z_]\w*)", re.I)
METHOD_CALL_RE = re.compile(r"%\s*([A-Za-z_]\w*)\s*\(", re.I)
CONSTR_RE = re.compile(r"\b([A-Za-z_]\w*_t)\s*\(", re.I)
ALLOC_TYPE_RE = re.compile(r"\b([A-Za-z_]\w*_[tr]t)\b", re.I)
FYPP_VAR_RE = re.compile(r"\$\{[^}]+\}\$")
CONTAINS_RE = re.compile(r"^\s*contains\s*$", re.I)

KEYWORDS: frozenset[str] = frozenset(
    {
        "if",
        "then",
        "else",
        "elseif",
        "endif",
        "do",
        "enddo",
        "select",
        "case",
        "where",
        "forall",
        "return",
        "stop",
        "call",
        "use",
        "only",
        "implicit",
        "none",
        "integer",
        "real",
        "complex",
        "logical",
        "character",
        "type",
        "class",
        "intent",
        "in",
        "out",
        "inout",
        "optional",
        "allocatable",
        "pointer",
        "target",
        "save",
        "parameter",
        "dimension",
        "public",
        "private",
        "contains",
        "module",
        "end",
        "subroutine",
        "function",
        "result",
        "pure",
        "elemental",
        "impure",
        "recursive",
        "allocate",
        "deallocate",
        "present",
        "associated",
        "allocated",
        "size",
        "shape",
        "len",
        "trim",
        "adjustl",
        "min",
        "max",
        "abs",
        "sqrt",
        "exp",
        "log",
        "log10",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "aimag",
        "conjg",
        "cmplx",
        "int",
        "nint",
        "floor",
        "ceiling",
        "mod",
        "modulo",
        "sign",
        "merge",
        "all",
        "any",
        "count",
        "sum",
        "product",
        "minval",
        "maxval",
        "minloc",
        "maxloc",
        "huge",
        "tiny",
        "epsilon",
        "kind",
        "open",
        "close",
        "read",
        "write",
        "print",
        "format",
        "rewind",
        "inquire",
        "null",
        "true",
        "false",
        "and",
        "or",
        "not",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "source",
        "mold",
        "default",
        "is",
        "cycle",
        "exit",
    }
)


def _strip_code(line: str) -> str:
    """Strip quoted strings and Fortran comments from one source line."""
    return STR_RE.sub(" ", line).split("!", 1)[0]


def _normalize_proc_name(name: str) -> str:
    """Lowercase a procedure name, keeping fypp placeholders intact."""
    return name.strip().lower()


def _parse_gyre_sources(
    mesa_dir: pathlib.Path,
) -> dict[str, Any]:
    """Parse non-frontend, non-test GYRE sources into a call-graph index."""
    gyre_src = mesa_dir / "gyre" / "gyre" / "src"
    files = sorted(
        p
        for p in gyre_src.rglob("*")
        if p.suffix in (".fypp", ".f90")
        and "frontend" not in p.parts
        and "test" not in p.parts
    )

    mod_uses: dict[str, set[str]] = collections.defaultdict(set)
    file_mod: dict[str, str] = {}
    mod_file: dict[str, str] = {}
    # (mod, proc_lower) -> dict(relpath, first, tokens, calls, methods, constrs)
    procs: dict[tuple[str, str], dict[str, Any]] = {}
    # (mod, iface_lower) -> set of concrete proc names (in same mod)
    ifaces: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    # type_lower -> (mod, base_type_lower | None)
    types: dict[str, tuple[str, str | None]] = {}
    # (type_lower, binding_lower) -> set of concrete proc names in owning mod
    tb_bindings: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    # generic name -> owning modules
    sym_owners: dict[str, set[str]] = collections.defaultdict(set)

    for path in files:
        rel = path.relative_to(mesa_dir).as_posix()
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        cur_mod: str | None = None
        cur_type: str | None = None
        cur_iface: str | None = None
        in_contains = False
        stack: list[dict[str, Any]] = []
        # Stack of (is_select_type, guard_type_lower_or_none)
        select_stack: list[tuple[bool, str | None]] = []

        for lineno, raw in enumerate(lines, 1):
            stripped = raw.lstrip()
            if stripped.startswith("#:"):
                continue
            code = _strip_code(raw)
            if not code.strip():
                continue

            if cur_mod is None:
                m_mod = MOD_START_RE.match(code)
                if m_mod:
                    cur_mod = m_mod.group(1).lower()
                    file_mod[rel] = cur_mod
                    mod_file[cur_mod] = rel
                    in_contains = False
                continue

            if MOD_END_RE.match(code) and not stack:
                cur_mod = None
                cur_type = None
                cur_iface = None
                in_contains = False
                continue

            if not stack and cur_type is None and cur_iface is None:
                m_use = USE_RE.match(code)
                if m_use:
                    mod_uses[cur_mod].add(m_use.group(1).lower())
                    continue
                if CONTAINS_RE.match(code):
                    in_contains = True
                    continue

            if not stack and not in_contains:
                m_if = IFACE_START_RE.match(code)
                if m_if:
                    cur_iface = m_if.group(1).lower()
                    sym_owners[cur_iface].add(cur_mod)
                    continue
                if IFACE_END_RE.match(code):
                    cur_iface = None
                    continue
                if cur_iface is not None:
                    m_mp = MOD_PROC_RE.match(code)
                    if m_mp:
                        for tok in m_mp.group(1).split(","):
                            t = _normalize_proc_name(tok)
                            if t:
                                ifaces[(cur_mod, cur_iface)].add(t)
                    continue

                if cur_type is not None:
                    if TYPE_END_RE.match(code):
                        cur_type = None
                        continue
                    m_tb = TB_PROC_RE.match(code)
                    if m_tb:
                        for part in m_tb.group(1).split(","):
                            pclean = part.strip()
                            if "=>" in pclean:
                                lhs, _, rhs = pclean.partition("=>")
                                bname = lhs.strip().lower()
                                target = rhs.strip().lower()
                                if bname and target:
                                    tb_bindings[(cur_type, bname)].add(target)
                            else:
                                # Handle `procedure :: foo` / `generic :: g`.
                                bname = pclean.split("::")[-1].strip().lower()
                                if bname:
                                    tb_bindings[(cur_type, bname)].add(bname)
                    continue

                m_ty = TYPE_START_RE.match(code)
                if m_ty:
                    base_raw = m_ty.group(1) or m_ty.group(2)
                    base = base_raw.lower() if base_raw else None
                    tname = m_ty.group(3).lower()
                    types[tname] = (cur_mod, base)
                    sym_owners[tname].add(cur_mod)
                    cur_type = tname
                    continue

            if in_contains or stack:
                m_ps = PROC_START_RE.match(code)
                if m_ps:
                    pname = _normalize_proc_name(m_ps.group(1))
                    if stack:
                        stack[-1]["tokens"].add(pname)
                        stack[-1]["calls"].add(pname)
                    stack.append(
                        {
                            "mod": cur_mod,
                            "name": pname,
                            "rel": rel,
                            "first": lineno,
                            "tokens": set(),
                            "calls": set(),
                            "methods": set(),
                            "constrs": set(),
                            "guarded_calls": [],
                        }
                    )
                    sym_owners[pname].add(cur_mod)
                    continue
                if PROC_END_RE.match(code) and stack:
                    rec = stack.pop()
                    procs[(rec["mod"], rec["name"])] = rec
                    select_stack.clear()
                    continue
                if stack:
                    top = stack[-1]
                    m_use = USE_RE.match(code)
                    if m_use:
                        mod_uses[cur_mod].add(m_use.group(1).lower())
                        continue
                    if SELECT_TYPE_START_RE.match(code):
                        select_stack.append((True, None))
                        continue
                    if re.match(r"^\s*select\s+case\b", code, re.I):
                        select_stack.append((False, None))
                        continue
                    if END_SELECT_RE.match(code):
                        if select_stack:
                            select_stack.pop()
                        continue
                    if select_stack and select_stack[-1][0]:
                        m_g = SELECT_TYPE_GUARD_RE.match(code)
                        if m_g:
                            select_stack[-1] = (True, m_g.group(1).lower())
                            continue
                        if re.match(r"^\s*class\s+default\b", code, re.I):
                            select_stack[-1] = (True, None)
                            continue
                    active_guard = next(
                        (
                            g
                            for is_st, g in reversed(select_stack)
                            if is_st and g is not None
                        ),
                        None,
                    )
                    c_hits = [c.lower() for c in CALL_RE.findall(code)]
                    m_hits = [m.lower() for m in METHOD_CALL_RE.findall(code)]
                    k_hits = [k.lower() for k in CONSTR_RE.findall(code)]
                    t_hits = [
                        t.lower()
                        for t in IDENT_RE.findall(code)
                        if t.lower() not in KEYWORDS
                    ]
                    if active_guard is not None:
                        top["guarded_calls"].append(
                            (active_guard, c_hits, m_hits, k_hits, t_hits)
                        )
                    else:
                        top["calls"].update(c_hits)
                        top["methods"].update(m_hits)
                        top["constrs"].update(k_hits)
                        top["tokens"].update(t_hits)

    return {
        "files_scanned": len(files),
        "mod_uses": mod_uses,
        "file_mod": file_mod,
        "mod_file": mod_file,
        "procs": procs,
        "ifaces": ifaces,
        "types": types,
        "tb_bindings": tb_bindings,
        "sym_owners": sym_owners,
    }


def _find_frontend_callers(
    mesa_dir: pathlib.Path, names: list[str]
) -> dict[str, list[str]]:
    """Find callers in `gyre/gyre/src/frontend/` for audit notes."""
    fe_dir = mesa_dir / "gyre" / "gyre" / "src" / "frontend"
    files = sorted(
        p for p in fe_dir.rglob("*") if p.suffix in (".fypp", ".f90")
    )
    out: dict[str, list[str]] = {n: [] for n in names}
    pats = {n: re.compile(rf"\b{re.escape(n)}\b", re.I) for n in names}
    for path in files:
        rel = path.relative_to(mesa_dir).as_posix()
        txt = path.read_text(encoding="utf-8", errors="ignore")
        for n, pat in pats.items():
            if pat.search(txt):
                out[n].append(rel)
    return out


def _find_mesa_entry_files(mesa_dir: pathlib.Path) -> list[str]:
    """List MESA files outside `gyre/` that `use gyre_mesa_m`."""
    hits: list[str] = []
    pat = re.compile(r"^\s*use\s+gyre_mesa_m\b", re.I)
    for sub in ("star", "binary", "astero"):
        base = mesa_dir / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.suffix not in (".f90", ".f", ".inc"):
                continue
            if "dev_cases_" in path.as_posix():
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            if any(pat.match(line) for line in txt.splitlines()):
                hits.append(path.relative_to(mesa_dir).as_posix())
    return hits


def build_gyre_call_graph(
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
    baseline_rev: str = DEFAULT_BASELINE_REV,
) -> dict[str, Any]:
    """Compute reachability from `gyre_mesa_m` across all 201 dead_code rows."""
    idx = _parse_gyre_sources(mesa_dir)
    mod_uses: dict[str, set[str]] = idx["mod_uses"]
    file_mod: dict[str, str] = idx["file_mod"]
    procs: dict[tuple[str, str], dict[str, Any]] = idx["procs"]
    ifaces: dict[tuple[str, str], set[str]] = idx["ifaces"]
    types: dict[str, tuple[str, str | None]] = idx["types"]
    tb_bindings: dict[tuple[str, str], set[str]] = idx["tb_bindings"]
    sym_owners: dict[str, set[str]] = idx["sym_owners"]

    # Map umbrella re-exports from `gyre_m` without traversing unrelated mods.
    gyre_m_mods = set(mod_uses.get("gyre_m", ()))

    def candidate_mods(cur_mod: str) -> set[str]:
        mods = {cur_mod}
        direct = mod_uses.get(cur_mod, set())
        mods.update(direct)
        if "gyre_m" in direct:
            mods.update(gyre_m_mods)
        return mods

    def resolve_proc_in_mod(mod: str, name: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if (mod, name) in procs:
            out.append((mod, name))
        for tgt in ifaces.get((mod, name), ()):
            if (mod, tgt) in procs:
                out.append((mod, tgt))
        return out

    # Seed with gyre_mesa_m public procedures and evol_model_t (ml_m field).
    visited_procs: set[tuple[str, str]] = set()
    reachable_types: set[str] = {"evol_model_t"}
    queue: collections.deque[tuple[str, str]] = collections.deque()

    for ep in GYRE_MESA_ENTRY_POINTS:
        hits = resolve_proc_in_mod("gyre_mesa_m", ep)
        if not hits:
            for omod in sorted(sym_owners.get(ep, ())):
                if omod in gyre_m_mods:
                    hits.extend(resolve_proc_in_mod(omod, ep))
        if not hits:
            raise ValueError(f"missing expected gyre_mesa_m entry point: {ep}")
        for key in hits:
            visited_procs.add(key)
            queue.append(key)

    def enqueue(key: tuple[str, str]) -> None:
        if key not in visited_procs and key in procs:
            visited_procs.add(key)
            queue.append(key)

    def expand_type(tname: str) -> None:
        cur: str | None = tname
        while cur is not None:
            reachable_types.add(cur)
            if cur in types:
                mod, base = types[cur]
                for c in resolve_proc_in_mod(mod, cur):
                    enqueue(c)
                cur = base
            else:
                break

    expand_type("evol_model_t")

    # Wait until fixed point over reachable procedures and derived types.
    deferred_guards: list[
        tuple[str, str, str, list[str], list[str], list[str], list[str]]
    ] = []

    def process_refs(
        cur_mod: str,
        calls: set[str] | list[str],
        methods: set[str] | list[str],
        constrs: set[str] | list[str],
        tokens: set[str] | list[str],
    ) -> None:
        cmods = candidate_mods(cur_mod)
        direct_mods = {cur_mod} | (mod_uses.get(cur_mod, set()) - {"gyre_m"})
        uses_gyre_m = "gyre_m" in mod_uses.get(cur_mod, set())
        # 1. Explicit type constructors (e.g., rad_bvp_t(...)).
        for tname in constrs:
            if tname in types:
                tmod = types[tname][0]
                if tmod in cmods:
                    expand_type(tname)
        # 2. Explicit `call foo(...)` and bare tokens matching non-type procs.
        call_set = set(calls)
        for sym in call_set | set(tokens):
            if sym in types:
                # Derived-type constructors are handled solely via `constrs`.
                continue
            owners = sym_owners.get(sym, set())
            for omod in owners:
                if omod in direct_mods or (
                    uses_gyre_m and omod in gyre_m_mods and sym in call_set
                ):
                    for target in resolve_proc_in_mod(omod, sym):
                        enqueue(target)
        # 3. Type-bound method calls ONLY on currently reachable types.
        for mname in methods:
            for rt in list(reachable_types):
                if rt not in types:
                    continue
                tmod = types[rt][0]
                for bname in tb_bindings.get((rt, mname), ()):
                    for target in resolve_proc_in_mod(tmod, bname):
                        enqueue(target)

    while queue:
        cur_mod, cur_name = queue.popleft()
        rec = procs[(cur_mod, cur_name)]
        process_refs(
            cur_mod,
            rec["calls"],
            rec["methods"],
            rec["constrs"],
            rec["tokens"],
        )
        for guard_t, c_h, m_h, k_h, t_h in rec["guarded_calls"]:
            if guard_t in reachable_types:
                process_refs(cur_mod, c_h, m_h, k_h, t_h)
            else:
                deferred_guards.append(
                    (cur_mod, cur_name, guard_t, c_h, m_h, k_h, t_h)
                )
        # Re-check deferred select-type guards if a new type became reachable.
        if deferred_guards:
            still_deferred = []
            for item in deferred_guards:
                gmod, _gname, gt, c_h, m_h, k_h, t_h = item
                if gt in reachable_types:
                    process_refs(gmod, c_h, m_h, k_h, t_h)
                else:
                    still_deferred.append(item)
            deferred_guards = still_deferred

    # Check every baseline dead_code row in port_status_na/gyre.toml.
    na_text = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_root),
            "show",
            f"{baseline_rev}:{GYRE_NA_RELPATH.as_posix()}",
        ],
        text=True,
    )
    na_data = tomllib.loads(na_text)
    dc_rows = [r for r in na_data.get("na", []) if r["category"] == "dead_code"]

    # Find frontend callers per module for informative reasons.
    target_mods = sorted(
        {
            file_mod.get(
                r["upstream_path"],
                pathlib.Path(r["upstream_path"]).stem.lower(),
            )
            for r in dc_rows
        }
    )
    fe_callers_mod = _find_frontend_callers(mesa_dir, target_mods)
    fe_callers_parse = _find_frontend_callers(
        mesa_dir, ["parse_value", "parse_values"]
    )
    mesa_entry_files = _find_mesa_entry_files(mesa_dir)

    rows_out: list[dict[str, Any]] = []
    for row in dc_rows:
        up = str(row["upstream_path"])
        fn = str(row["routine"])
        parent = str(row.get("parent", ""))
        mod = file_mod.get(up, pathlib.Path(up).stem.lower())
        fn_l = fn.lower()
        key = (mod, fn_l)
        reachable = key in visited_procs
        if not reachable and parent:
            reachable = (mod, parent.lower()) in visited_procs
        rows_out.append(
            {
                "upstream_path": up,
                "module": mod,
                "routine": fn,
                "parent": parent,
                "first": int(row["first"]) if "first" in row else None,
                "last": int(row["last"]) if "last" in row else None,
                "reachable_from_gyre_mesa_m": reachable,
                "frontend_module_refs": fe_callers_mod.get(mod, []),
            }
        )
    rows_out.sort(
        key=lambda r: (
            r["upstream_path"],
            -1 if r["first"] is None else r["first"],
            r["routine"],
            r["parent"],
        )
    )

    return {
        "issue": "#2101",
        "baseline_revision": baseline_rev,
        "files_scanned": idx["files_scanned"],
        "procedures_parsed": len(procs),
        "mesa_entry_files": mesa_entry_files,
        "gyre_mesa_entry_points": list(GYRE_MESA_ENTRY_POINTS),
        "reachable_procedures_count": len(visited_procs),
        "reachable_types": sorted(reachable_types),
        "dead_code_rows_total": len(rows_out),
        "dead_code_rows_reachable": sum(
            1 for r in rows_out if r["reachable_from_gyre_mesa_m"]
        ),
        "dead_code_rows_unreachable": sum(
            1 for r in rows_out if not r["reachable_from_gyre_mesa_m"]
        ),
        "frontend_parse_value_callers": fe_callers_parse,
        "rows": rows_out,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint writing or checking the GYRE call-graph JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2],
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        required=True,
    )
    parser.add_argument(
        "--baseline-rev",
        type=str,
        default=DEFAULT_BASELINE_REV,
    )
    parser.add_argument(
        "--check",
        action="store_true",
    )
    args = parser.parse_args(argv)

    repo_root: pathlib.Path = args.repo_root.resolve()
    mesa_dir: pathlib.Path = args.mesa_dir.resolve()
    payload = build_gyre_call_graph(
        repo_root, mesa_dir, baseline_rev=args.baseline_rev
    )
    text = json.dumps(payload, indent=2) + "\n"
    out_path = repo_root / DEFAULT_JSON_RELPATH

    if args.check:
        if (
            not out_path.is_file()
            or out_path.read_text(encoding="utf-8") != text
        ):
            sys.stderr.write(
                f"Out-of-date GYRE call graph: {DEFAULT_JSON_RELPATH}\n"
            )
            return 1
        print(
            f"GYRE call graph up to date "
            f"({payload['files_scanned']} files, "
            f"{payload['procedures_parsed']} procs, "
            f"{payload['reachable_procedures_count']} reachable, "
            f"{payload['dead_code_rows_unreachable']}/"
            f"{payload['dead_code_rows_total']} dead_code unreachable)."
        )
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(
        f"Wrote {DEFAULT_JSON_RELPATH} "
        f"({payload['files_scanned']} files, "
        f"{payload['procedures_parsed']} procs, "
        f"{payload['reachable_procedures_count']} reachable, "
        f"{payload['dead_code_rows_unreachable']}/"
        f"{payload['dead_code_rows_total']} dead_code unreachable)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
