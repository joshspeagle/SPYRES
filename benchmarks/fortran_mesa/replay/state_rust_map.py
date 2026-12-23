#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generates the MESA-name to ``StarModel`` field map of state replay.

Reads the state-capture specification of ``state_patch.py`` (the fields
each wrapped routine reads and writes) and the Rust ``StarModel`` type tree
(``crates/spyres-star/src``, every ``pub struct`` reachable from
``StarModel`` through plain struct fields), and writes
``crates/spyres-replay-state/src/generated.rs`` with:

* ``FIELD_MAP``: for every captured MESA field that has a counterpart, a
  setter and a getter on ``StarModel`` for cell ``k``. A counterpart is
  found by name (case and underscores ignored, so ``lnPgas`` matches
  ``ln_pgas``) with a compatible type, or given in
  ``state_map_overrides.toml`` where the names differ (``X`` is
  ``xh_mass``) or the value lives in another representation (an
  auto-diff lane);
* ``UNMAPPED``: every captured MESA field without a counterpart, with the
  reason (no Rust field, ambiguous, incompatible type);
* ``poison_all``: fills every ``f64`` leaf, ``Vec<f64>``, ``Vec<[f64; N]>``
  and ``Vec<StarAdOrder1>`` reachable from ``StarModel`` with a NaN of a
  fixed payload, so that a read of a field the hydration did not set
  shows up in the outputs;
* ``visit_reals``: every such ``f64`` storage by path, for the check of
  fields the Rust routine writes that MESA does not.

Usage::

    python state_rust_map.py --spec <state_spec.json> --repo <repo root>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tomllib
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
OVERRIDES = HERE / "state_map_overrides.toml"
OUT_REL = "crates/spyres-replay-state/src/generated.rs"
MAX_DEPTH = 3

_INT = {"usize", "isize", "i32", "i64", "u32", "u64", "u8", "u16", "i8", "i16"}


def norm(name: str) -> str:
    """Name key: lower case without underscores."""
    return name.replace("_", "").lower()


def parse_structs(src: pathlib.Path) -> dict[str, list[tuple[str, str]]]:
    """``pub struct`` name -> ``[(field, type)]`` over a crate's sources."""
    structs: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(src.rglob("*.rs")):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"pub struct (\w+)\s*\{", text):
            depth, i = 1, m.end()
            while depth and i < len(text):
                depth += {"{": 1, "}": -1}.get(text[i], 0)
                i += 1
            body = text[m.end() : i - 1]
            body = re.sub(r"//[^\n]*", "", body)
            body = re.sub(r"#\[[^\]]*\]", "", body)
            fields = []
            for fm in re.finditer(
                r"pub\s+(\w+)\s*:\s*([^,]+?(?:<[^;]*?>)?)\s*,", body, re.S
            ):
                fields.append((fm.group(1), " ".join(fm.group(2).split())))
            structs.setdefault(m.group(1), fields)
    return structs


def leaves(structs: dict[str, list[tuple[str, str]]]) -> list[tuple[str, str]]:
    """``(path, type)`` of every leaf reachable from ``StarModel``."""
    out: list[tuple[str, str]] = []

    def walk(prefix: str, sname: str, depth: int) -> None:
        for fname, ftype in structs[sname]:
            path = f"{prefix}{fname}"
            t = ftype.split("::")[-1]
            m = re.fullmatch(r"FrozenControls<(\w+)>", t)
            if m:
                t = m.group(1)
            if t in structs and depth < MAX_DEPTH:
                walk(path + ".", t, depth + 1)
            else:
                out.append((path, ftype))

    walk("", "StarModel", 0)
    return out


def kind_of(rtype: str) -> str | None:
    """Storage kind of a Rust type, or ``None`` when not handled."""
    t = rtype.replace(" ", "")
    if t == "f64":
        return "f64"
    if t == "bool":
        return "bool"
    if t in _INT:
        return "int"
    if t == "Vec<f64>":
        return "vec"
    if t == "Vec<bool>":
        return "vecbool"
    if t == "Vec<i32>":
        return "vecint"
    if re.fullmatch(r"Vec<\[f64;\w+(::\w+)*\]>", t):
        return "vecarr"
    if t in ("Vec<StarAdOrder1>",):
        return "vecad"
    if t == "Option<f64>":
        return "optf64"
    return None


# Setters and getters of ``access.rs`` the generated rows may call.
ACCESS_HELPERS = (
    "get_ad",
    "get_ad_split",
    "get_ad_val",
    "get_arr",
    "get_cell",
    "get_cell_bool",
    "get_cell_int",
    "get_dv_dt_index",
    "get_index",
    "get_mixing_code",
    "get_stride",
    "get_stride_t",
    "real",
    "set_ad",
    "set_ad_split",
    "set_ad_val",
    "set_arr",
    "set_bool",
    "set_cell",
    "set_cell_bool",
    "set_cell_int",
    "set_dv_dt_index",
    "set_f64",
    "set_index",
    "set_int",
    "set_mixing_code",
    "set_stride",
    "set_stride_t",
)


def as_cell(e: dict[str, Any]) -> dict[str, Any]:
    """The per-cell entry of a field captured as a whole column."""
    if e.get("kind") != "column":
        return e
    ty = {"real": "r" if e["rank"] == 1 else "v", "integer": "i"}[e["base"]]
    return {**e, "kind": "cell", "type": ty}


def compatible(entry: dict[str, Any], kind: str) -> bool:
    """Whether a MESA record field can live in Rust storage ``kind``."""
    ty = entry["type"]
    if ty == "r":
        return (
            kind in ("vec", "f64")
            if entry.get("kind") == "cell"
            else kind in ("f64", "optf64")
        )
    if ty == "v":
        return kind in ("vec", "vecarr")
    if ty == "l":
        return kind == ("vecbool" if entry.get("kind") == "cell" else "bool")
    if ty == "i":
        return kind == ("vecint" if entry.get("kind") == "cell" else "int")
    if ty == "a":
        return kind in ("vecad", "vec") and entry.get("kind") == "cell"
    return False


def accessor(entry: dict[str, Any], path: str, kind: str) -> tuple[str, str]:
    """Rust ``(setter, getter)`` closure bodies for one mapping."""
    p = f"m.{path}"
    ty, cell = entry["type"], entry.get("kind") == "cell"
    if kind == "vec" and ty == "r" and cell:
        return f"set_cell(&mut {p}[..], k, v)", f"get_cell(&{p}[..], k)"
    if kind == "vec" and ty == "v":
        return (
            f"set_stride(&mut {p}, m.nz, k, v)",
            f"get_stride(&{p}[..], k, n)",
        )
    if kind == "vecarr" and ty == "v":
        return f"set_arr(&mut {p}[..], k, v)", f"get_arr(&{p}[..], k)"
    if kind == "vecad" and ty == "a":
        return f"set_ad(&mut {p}[..], k, v)", f"get_ad(&{p}[..], k)"
    if kind == "vec" and ty == "a":
        # SPYRES keeps the value only; lanes read back as zero.
        return f"set_ad_val(&mut {p}[..], k, v)", f"get_ad_val(&{p}[..], k)"
    if kind == "vecbool" and ty == "l" and cell:
        return (
            f"set_cell_bool(&mut {p}[..], k, v)",
            f"get_cell_bool(&{p}[..], k)",
        )
    if kind == "vecint" and ty == "i" and cell:
        return (
            f"set_cell_int(&mut {p}[..], k, v)",
            f"get_cell_int(&{p}[..], k)",
        )
    if kind == "f64":
        return f"set_f64(&mut {p}, v)", f"Value::Real({p})"
    if kind == "optf64":
        # ``None`` (left unset by poison_all) is SPYRES's "not yet recorded".
        return (
            f"{{ {p} = Some(real(v)?); Ok(()) }}",
            f"{p}.map_or(Value::Missing, Value::Real)",
        )
    if kind == "bool":
        return f"set_bool(&mut {p}, v)", f"Value::Logical({p})"
    if kind == "int" and path == "layout.i_dv_dt":
        # With ``u_flag`` MESA stores 0 in ``i_dv_dt`` and keeps the
        # momentum equation in ``i_du_dt`` (``alloc.f90:2372-2386``);
        # SPYRES keeps it in ``i_dv_dt`` either way.
        return (
            f"set_dv_dt_index(&mut {p}, v)",
            f"get_dv_dt_index({p}, m.layout.i_u)",
        )
    if kind == "int" and path.startswith("layout.i_"):
        # MESA's variable and equation indices are 1-based, the slots of
        # SPYRES's ``VarLayout`` 0-based.
        return f"set_index(&mut {p}, v)", f"get_index({p})"
    if kind == "int":
        return f"set_int(&mut {p}, v)", f"Value::Int(to_i64({p}))"
    raise ValueError(f"{entry['name']}: no accessor for {kind}")


def override_accessor(
    entry: dict[str, Any], target: str, kinds: dict[str, str]
) -> tuple[str, str, str]:
    """Accessor for an override target.

    Targets take the form ``path``, ``path[i]``, ``path.d1[i]``,
    ``val+d_dlnd+d_dlnT`` (an auto-diff field SPYRES keeps as a value and
    its two cell-``k`` partials in three ``Vec<f64>``) or ``path^T`` (a
    square per-cell block SPYRES keeps row-major, transposed from MESA's
    column-major ``(n, n, nz)`` slice) or ``path#code`` (a per-cell
    ``MixingType`` column holding MESA's integer mixing codes).
    """
    m = re.fullmatch(r"([\w.]+)#code", target)
    if m:  # Vec<MixingType> per cell, MESA's integer code
        p = f"m.{m.group(1)}"
        if entry["type"] != "i":
            raise SystemExit(
                f"override {entry['name']}: {target} needs an integer field"
            )
        return (
            f"set_mixing_code(&mut {p}[..], k, v)",
            f"get_mixing_code(&{p}[..], k)",
            "code",
        )
    m = re.fullmatch(r"([\w.]+)\^T", target)
    if m:
        p = f"m.{m.group(1)}"
        if entry["type"] != "v" or kinds.get(m.group(1)) != "vec":
            raise SystemExit(
                f"override {entry['name']}: {target} needs a real block "
                "and a Vec<f64>"
            )
        return (
            f"set_stride_t(&mut {p}, m.nz, k, v)",
            f"get_stride_t(&{p}[..], k, n)",
            "transposed",
        )
    m = re.fullmatch(r"([\w.]+)\+([\w.]+)\+([\w.]+)", target)
    if m:
        paths = m.groups()
        if entry["type"] != "a" or any(kinds.get(q) != "vec" for q in paths):
            raise SystemExit(
                f"override {entry['name']}: {target} needs an auto-diff "
                "field and three Vec<f64>"
            )
        a, b, c = (f"m.{q}" for q in paths)
        return (
            f"set_ad_split([&mut {a}[..], &mut {b}[..], &mut {c}[..]], k, v)",
            f"get_ad_split([&{a}[..], &{b}[..], &{c}[..]], k)",
            "split",
        )
    m = re.fullmatch(r"([\w.]+)\.(val|d1\[(\d+)\])", target)
    if m:  # auto-diff lane of a Vec<StarAdOrder1>, read only
        base, lane = m.group(1), m.group(2)
        if kinds.get(base) != "vecad":
            raise SystemExit(
                f"override {entry['name']}: {base} is not Vec<StarAdOrder1>"
            )
        get = f"Value::Real(m.{base}[k].{lane})"
        set_ = f"{{ let x = real(v)?; m.{base}[k].{lane} = x; Ok(()) }}"
        return set_, get, "derived"
    m = re.fullmatch(r"([\w.]+)\[(\d+)\]", target)
    if m:  # element of a Vec<[f64; N]> per cell
        base, idx = m.group(1), m.group(2)
        if kinds.get(base) != "vecarr":
            raise SystemExit(
                f"override {entry['name']}: {base} is not Vec<[f64; N]>"
            )
        return (
            f"{{ let x = real(v)?; m.{base}[k][{idx}] = x; Ok(()) }}",
            f"Value::Real(m.{base}[k][{idx}])",
            "element",
        )
    kind = kinds.get(target)
    if kind is None:
        raise SystemExit(f"override {entry['name']}: no Rust leaf {target}")
    if not compatible(entry, kind):
        raise SystemExit(
            f"override {entry['name']}: {target} ({kind}) incompatible"
        )
    s, g = accessor(entry, target, kind)
    return s, g, "renamed"


def build(
    spec: dict[str, Any], repo: pathlib.Path
) -> tuple[str, dict[str, Any]]:
    """Generated Rust source and a summary of the map."""
    structs = parse_structs(repo / "crates/spyres-star/src")
    lv = leaves(structs)
    kinds = {p: k for p, t in lv if (k := kind_of(t))}
    by_key: dict[str, list[str]] = {}
    for path in kinds:
        by_key.setdefault(norm(path.split(".")[-1]), []).append(path)
    ov = tomllib.loads(OVERRIDES.read_text(encoding="utf-8"))
    renames: dict[str, str] = ov.get("map", {})
    no_counterpart: dict[str, str] = ov.get("none", {})

    fields: dict[str, dict[str, Any]] = {}
    for r in spec["routines"].values():
        for e in r["in"] + r["out"]:
            if e["name"].startswith(("arg_", "ctx_")):
                continue
            # One map entry per MESA field, set and read per cell: record
            # entries for neighbours (``x@k-1``) and whole columns
            # (``x@col``) go through the same cell accessor.
            fields.setdefault(e.get("field", e["name"]), as_cell(e))
    mapped: list[tuple[str, str, str, str, str]] = []
    unmapped: list[tuple[str, str]] = []
    for name in sorted(fields, key=str.lower):
        e = fields[name]
        if name in renames:
            s, g, how = override_accessor(e, renames[name], kinds)
            mapped.append((name, renames[name], how, s, g))
            continue
        if name in no_counterpart:
            unmapped.append((name, no_counterpart[name]))
            continue
        cands = [
            p for p in by_key.get(norm(name), []) if compatible(e, kinds[p])
        ]
        if len(cands) > 1:
            top = [p for p in cands if "." not in p or p.startswith("aux.")]
            cands = top if len(top) == 1 else cands
        if len(cands) == 1:
            s, g = accessor(e, cands[0], kinds[cands[0]])
            mapped.append((name, cands[0], "name", s, g))
        elif not cands:
            others = by_key.get(norm(name), [])
            why = (
                f"type mismatch with {', '.join(others)}"
                if others
                else "no Rust field of this name"
            )
            unmapped.append((name, why))
        else:
            unmapped.append((name, f"ambiguous: {', '.join(cands)}"))

    poison: list[str] = []
    poison_paths: list[str] = []
    visit: list[str] = []
    visit_mut: list[str] = []
    visit_mut_paths: list[str] = []
    for path, k in sorted(kinds.items()):
        if k == "f64":
            poison.append(f"    m.{path} = POISON;")
            poison_paths.append(path)
            visit.append(f'    f("{path}", std::slice::from_ref(&m.{path}));')
            visit_mut.append(
                f'    f("{path}", std::slice::from_mut(&mut m.{path}));'
            )
            visit_mut_paths.append(path)
        elif k == "vec":
            poison.append(f"    m.{path}.fill(POISON);")
            poison_paths.append(path)
            visit.append(f'    f("{path}", &m.{path});')
            visit_mut.append(f'    f("{path}", &mut m.{path}[..]);')
            visit_mut_paths.append(path)
        elif k == "vecarr":
            poison.append(f"    for x in &mut m.{path} {{ x.fill(POISON); }}")
            poison_paths.append(path)
            visit.append(f'    f("{path}", m.{path}.as_flattened());')
            visit_mut.append(f'    f("{path}", m.{path}.as_flattened_mut());')
            visit_mut_paths.append(path)
        elif k == "vecad":
            poison.append(
                f"    for x in &mut m.{path} {{ "
                "x.val = POISON; x.d1.fill(POISON); }"
            )
            poison_paths.append(path)
            visit.append(
                f"    for (i, x) in m.{path}.iter().enumerate() {{ "
                f'f_ad("{path}", i, x.val, &x.d1); }}'
            )
            visit_mut.append(
                f'    for x in &mut m.{path} {{ f_ad("{path}", x); }}'
            )
            visit_mut_paths.append(path)

    poison_out = wrap_frozen_lines(poison, poison_paths)
    visit_mut_out = wrap_frozen_lines(visit_mut, visit_mut_paths)

    rows = []
    for name, path, how, s, g in mapped:
        s = wrap_frozen_setter(path, s)
        rows.append(
            f'    FieldMap {{\n        mesa: "{name}",\n'
            f'        rust: "{path}",\n        how: "{how}",\n'
            f"        set: |m, k, v| {{ let _ = k; {s} }},\n"
            f"        get: |m, k, n| {{ let _ = (k, n); {g} }},\n    }},"
        )
    unm = [f'    ("{n}", "{w}"),' for n, w in unmapped]
    body = "\n".join(rows)
    imports = ", ".join(
        sorted(
            {"AdVisitor", "to_i64"}
            | {h for h in ACCESS_HELPERS if re.search(rf"\b{h}\(", body)},
            key=str.lower,
        )
    )
    src = f"""// SPDX-License-Identifier: GPL-3.0-or-later
// @generated by benchmarks/fortran_mesa/replay/state_rust_map.py from the
// state-capture specification and the `StarModel` type tree; do not edit.
// Hand-given correspondences live in state_map_overrides.toml.
#![allow(clippy::too_many_lines, clippy::unreadable_literal)]

use crate::access::{{{imports}}};
use crate::{{FieldMap, POISON}};
use spyres_replay::record::Value;
use spyres_star::state::star_ad::StarAdOrder1;
use spyres_star::StarModel;

/// Captured MESA fields with a `StarModel` counterpart.
pub static FIELD_MAP: &[FieldMap] = &[
{chr(10).join(rows)}
];

/// Captured MESA fields without a counterpart, with the reason.
pub static UNMAPPED: &[(&str, &str)] = &[
{chr(10).join(unm)}
];

/// Fills every `f64` storage reachable from `StarModel` with [`POISON`].
pub fn poison_all(m: &mut StarModel) {{
{chr(10).join(poison_out)}
}}

/// Calls `f` on every real storage reachable from `StarModel`, and `f_ad`
/// on every auto-diff element.
pub fn visit_reals(
    m: &StarModel,
    f: &mut dyn FnMut(&'static str, &[f64]),
    f_ad: AdVisitor<'_>,
) {{
{chr(10).join(visit)}
}}

/// Calls `f` on every real storage reachable from `StarModel`, and `f_ad`
/// on every auto-diff element, mutably (the read probe).
pub fn visit_reals_mut(
    m: &mut StarModel,
    f: &mut dyn FnMut(&'static str, &mut [f64]),
    f_ad: &mut dyn FnMut(&'static str, &mut StarAdOrder1),
) {{
{chr(10).join(visit_mut_out)}
}}
"""
    summary = {
        "mapped_by_name": sum(1 for x in mapped if x[2] == "name"),
        "mapped_by_override": [
            f"{x[0]} -> {x[1]} ({x[2]})" for x in mapped if x[2] != "name"
        ],
        "unmapped": [f"{n}: {w}" for n, w in unmapped],
        "rust_leaves": len(kinds),
        "poisoned": len(poison),
    }
    return src, summary


def wrap_frozen_setter(path: str, setter: str) -> str:
    """Routes frozen ``StarModel`` control setters via snapshot restore."""
    for field, args_fmt in (
        ("controls", "Some(frozen_cfg), None, None, None"),
        ("job", "None, Some(frozen_cfg), None, None"),
        ("eos_config", "None, None, Some(frozen_cfg), None"),
        ("kap_config", "None, None, None, Some(frozen_cfg)"),
    ):
        prefix = f"{field}."
        if path.startswith(prefix):
            updated = setter.replace(f"m.{prefix}", "frozen_cfg.")
            return (
                f"{{ let mut frozen_cfg = (*m.{field}).clone(); "
                f"let res = {updated}; "
                f"if res.is_ok() {{ "
                f'm.restore_controls_snapshot("replay", '
                f'"spyres_replay_state:generated", {args_fmt}); '
                f"}} res }}"
            )
    return setter


def wrap_frozen_lines(lines: list[str], paths: list[str]) -> list[str]:
    """Batches frozen ``StarModel`` control writes via snapshot restore."""
    frozen_defs = (
        ("controls", "Some(frozen_cfg), None, None, None"),
        ("job", "None, Some(frozen_cfg), None, None"),
        ("eos_config", "None, None, Some(frozen_cfg), None"),
        ("kap_config", "None, None, None, Some(frozen_cfg)"),
    )
    plain: list[str] = []
    grouped: dict[str, list[str]] = {}
    for line, path in zip(lines, paths, strict=True):
        matched = None
        for field, _ in frozen_defs:
            if path.startswith(f"{field}."):
                matched = field
                break
        if matched is None:
            plain.append(line)
        else:
            grouped.setdefault(matched, []).append(
                line.replace(f"m.{matched}.", "frozen_cfg.")
            )
    out = list(plain)
    for field, args_fmt in frozen_defs:
        body = grouped.get(field)
        if not body:
            continue
        out.append(f"    let mut frozen_cfg = (*m.{field}).clone();")
        out.extend(body)
        out.append(
            f'    m.restore_controls_snapshot("replay", '
            f'"spyres_replay_state:generated", {args_fmt});'
        )
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=pathlib.Path, required=True)
    p.add_argument("--repo", type=pathlib.Path, default=HERE.parents[2])
    args = p.parse_args(argv)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    src, summary = build(spec, args.repo)
    out = args.repo / OUT_REL
    out.write_text(src, encoding="utf-8")
    # Keep the committed file equal to what `cargo fmt` would make of it.
    subprocess.run(["rustfmt", "--edition", "2021", str(out)], check=True)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
