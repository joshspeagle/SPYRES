#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Translate a generated MESA ``auto_diff`` module into Rust functions.

MESA generates each ``auto_diff/private/auto_diff_real_*_module.f90`` with one
straight-line block of assignments per operation: temporaries ``q0, q1, ...``
followed by one assignment per component of the result. This script reads such
a module from a MESA checkout and writes one Rust function per routine, keeping
every expression, its parentheses and the order of the assignments, so that
the Rust type rounds exactly as the Fortran one does (`#349`).

Comparison, assignment and ``integer``-operand routines are not translated
by ``translate_module``. ``--emit-overloads`` handles them instead: it checks
textually, in every module it is given, that

* each ``*_self_int``/``*_int_self`` routine has the same statements as the
  ``*_self_real``/``*_real_self`` routine once ``y_dp = <int argument>`` is
  removed and ``y_dp`` is replaced by the real argument, so that it may be
  written as "convert to ``f64``, call the real variant";
* each comparison is ``z = (this%val OP other)`` (or its mirror) and each
  assignment copies every component of the type (or sets them to ``0.0_dp``);

and fails if any routine does not match (such a routine must then be
translated separately). Passing modules are listed in the header of the
generated file.

Usage::

    python scripts/autodiff/translate_mesa_dual.py \
        --mesa-dir <MESA 26.4.1 checkout> \
        --module auto_diff_real_2var_order3 \
        --rust-type AutoDiffReal2VarOrder3 \
        --out crates/spyres-autodiff/src/order3_gen.rs

    python scripts/autodiff/translate_mesa_dual.py \
        --mesa-dir <MESA 26.4.1 checkout> --emit-overloads \
        --modules auto_diff_real_1var_order1 auto_diff_real_2var_order1 \
        auto_diff_real_4var_order1 auto_diff_real_15var_order1 \
        auto_diff_real_star_order1 auto_diff_real_2var_order2 \
        auto_diff_real_2var_order3 \
        --out crates/spyres-autodiff/src/overloads_gen.rs
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

SKIP_PREFIXES = (
    "assign_",
    "equal_",
    "neq_",
    "greater_",
    "less_",
    "leq_",
    "geq_",
    "differentiate_",
)

# Fortran name -> Rust name. Names absent here are emitted unchanged.
FUNCTION_MAP = {
    "Abs": "f_abs",
    "Max": "f_max",
    "Min": "f_min",
    "Heaviside": "heaviside",
    "sgn": "sgn",
    "sqrt": "f_sqrt",
}
CONSTANT_MAP = {"pi": "PI", "ln10": "LN10"}

FLOAT_RE = re.compile(r"(?<![\w.])(\d+\.\d*(?:[eEdD][+-]?\d+)?|\d+[eEdD][+-]?\d+)(?:_dp)?")
INT_RE = re.compile(r"(?<![\w.])(\d+)(?![\w.])")


def read_module(mesa_dir: Path, module: str, tag: str) -> str:
    """Return the module source at ``tag`` from a git checkout of MESA."""
    rel = f"auto_diff/private/{module}_module.f90"
    if not (mesa_dir / ".git").exists():
        # A release tarball or an unpacked tree: read the file as it is.
        return (mesa_dir / rel).read_text(encoding="utf-8")
    out = subprocess.run(
        ["git", "-C", str(mesa_dir), "show", f"{tag}:{rel}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout


def join_statements(body: str) -> list[str]:
    """Join Fortran continuation lines and drop declarations and comments."""
    stmts: list[str] = []
    buf = ""
    for raw in body.split("\n"):
        line = raw.split("!", 1)[0].rstrip()
        if not line.strip():
            continue
        text = line.strip()
        if text.startswith("&"):
            text = text[1:].strip()
        cont = text.endswith("&")
        if cont:
            text = text[:-1].rstrip()
        buf = f"{buf} {text}".strip()
        if cont:
            continue
        stmts.append(buf)
        buf = ""
    return [
        s
        for s in stmts
        if not re.match(r"^(type\(|real\(dp\)|integer|logical|include)", s)
    ]


def translate_expr(expr: str) -> str:
    """Translate one Fortran expression to Rust, keeping its structure."""
    out = expr.replace("%", ".")

    def float_sub(m: re.Match[str]) -> str:
        lit = m.group(1).replace("d", "e").replace("D", "e")
        if "." not in lit and "e" in lit:
            mant, exp = lit.split("e", 1)
            lit = f"{mant}.0e{exp}"
        if lit.endswith("."):
            lit += "0"
        return lit

    out = FLOAT_RE.sub(float_sub, out)
    out = INT_RE.sub(lambda m: f"{m.group(1)}.0", out)
    for fort, rust in FUNCTION_MAP.items():
        out = re.sub(rf"\b{fort}\s*\(", f"{rust}(", out)
    for fort, rust in CONSTANT_MAP.items():
        out = re.sub(rf"(?<![\w.]){fort}(?![\w(])", rust, out)
    return out


def translate_routine(name: str, args: list[str], result: str, body: str,
                     decls: dict[str, str], rust_type: str) -> str:
    params = []
    for a in args:
        kind = decls.get(a)
        if kind is None:
            raise ValueError(f"{name}: no declaration for argument {a}")
        params.append(f"{a}: {rust_type if kind == 'dual' else 'f64'}")
    lines = [
        f"/// `{name}` in the upstream module.",
        "#[inline]",
        "#[must_use]",
        f"pub(crate) fn {name}({', '.join(params)}) -> {rust_type} {{",
        f"    let mut {result} = {rust_type}::default();",
    ]
    for stmt in join_statements(body):
        m = re.match(r"^([\w%]+)\s*=\s*(.*)$", stmt)
        if not m:
            raise ValueError(f"{name}: cannot translate statement: {stmt}")
        lhs, rhs = m.group(1), m.group(2)
        rhs_rust = translate_expr(rhs)
        if "%" in lhs:
            lines.append(f"    {lhs.replace('%', '.')} = {rhs_rust};")
        else:
            lines.append(f"    let {lhs} = {rhs_rust};")
    lines.append(f"    {result}")
    lines.append("}")
    return "\n".join(lines)


def translate_module(
    src: str, module: str, rust_type: str, tag: str
) -> tuple[str, int]:
    # Join continued lines first, so that a routine header split over several
    # lines matches like any other.
    src = re.sub(r"&[ \t]*\n[ \t]*&?", " ", src)
    routines = re.findall(
        r"\n   function (\w+)\((.*?)\)\s*result\((\w+)\)(.*?)\n   end function \1",
        src,
        re.S,
    )
    parts = [
        "// SPDX-License-Identifier: GPL-3.0-or-later",
        f"//! Generated from MESA `{tag}` `auto_diff/private/{module}_module.f90`",
        "//! by `scripts/autodiff/translate_mesa_dual.py`. Do not edit by hand:",
        "//! rerun the script against a MESA checkout instead (`#349`).",
        "//!",
        "//! Each function keeps the upstream routine's name, its temporaries,",
        "//! their order and every parenthesis, so the result rounds as MESA's.",
        "",
        "#![allow(",
        "    clippy::many_single_char_names,",
        "    clippy::too_many_lines,",
        "    clippy::too_many_arguments,",
        "    clippy::neg_multiply,",
        "    clippy::field_reassign_with_default,",
        "    clippy::unreadable_literal,",
        "    clippy::suboptimal_flops,",
        "    clippy::similar_names,",
        "    clippy::manual_midpoint,",
        "    clippy::precedence,",
        "    clippy::unnecessary_cast,",
        "    unused_parens,",
        "    dead_code",
        ")]",
        "",
        "use spyres_const::{LN10, PI};",
        "use spyres_math::{",
        "    acos, acosh, asin, asinh, atan, atanh, cos, cosh, exp, expm1, log,",
        "    log1p, pow, pow2, pow3, pow4, pow5, pow6, pow7, pow8, powm1, safe_log,",
        "    sin, sinh, tan, tanh,",
        "};",
        "",
        f"use crate::support::{{f_abs, f_max, f_min, f_sqrt, heaviside, sgn}};",
        f"use crate::{rust_type};",
    ]
    n = 0
    for name, arglist, result, body in routines:
        if name.startswith(SKIP_PREFIXES) or name.endswith("_int") or "_int_" in name:
            continue
        args = [a.strip() for a in arglist.split(",") if a.strip()]
        decls: dict[str, str] = {}
        for d in re.findall(r"^\s*(type\(\w+\)|real\(dp\)), intent\(in\) :: (.*)$", body, re.M):
            kind = "dual" if d[0].startswith("type") else "real"
            for v in d[1].split(","):
                decls[v.strip()] = kind
        parts.append("")
        parts.append(translate_routine(name, args, result, body, decls, rust_type))
        n += 1
    parts.append("")
    return "\n".join(parts), n


ROUTINE_RE = r"\n   function (\w+)\((.*?)\)\s*result\((\w+)\)(.*?)\n   end function \1"
SUBROUTINE_RE = r"\n   subroutine (\w+)\((.*?)\)(.*?)\n   end subroutine \1"
INT_OPS = ("add", "sub", "mul", "div", "pow", "max", "min", "dim")
COMPARE_OPS = {
    "equal": "==",
    "neq": "/=",
    "greater": ">",
    "less": "<",
    "leq": "<=",
    "geq": ">=",
}


def _norm(stmt: str, args: list[str], res: str) -> str:
    for i, a in enumerate(args):
        stmt = re.sub(rf"\b{a}\b", f"@A{i}", stmt)
    return re.sub(rf"\b{res}\b", "@R", re.sub(r"\s+", "", stmt))


def check_int_variants(src: str) -> dict[str, str]:
    """Compare every integer-operand routine with its real-operand twin.

    Returns ``{routine: "same" | "DIFFERENT" | "NO REAL TWIN ..."}``.
    ``same`` means the statements are equal after dropping ``y_dp = <int
    argument>`` and replacing ``y_dp`` by the real argument of the twin,
    with arguments and result renamed positionally.
    """
    src = re.sub(r"&[ \t]*\n[ \t]*&?", " ", src)
    routines = {n: (a, r, b) for n, a, r, b in re.findall(ROUTINE_RE, src, re.S)}
    out: dict[str, str] = {}
    for name, (iargs, ires, ibody) in routines.items():
        m = re.fullmatch(r"(\w+?)_(self_int|int_self)", name)
        if not m or m.group(1) not in INT_OPS:
            continue
        op, kind = m.groups()
        twin = f"{op}_self_real" if kind == "self_int" else f"{op}_real_self"
        if twin not in routines:
            out[name] = f"NO REAL TWIN {twin}"
            continue
        rargs, rres, rbody = routines[twin]
        ia = [x.strip() for x in iargs.split(",")]
        ra = [x.strip() for x in rargs.split(",")]
        istm = join_statements(ibody)
        conv = [x for x in istm if re.match(r"y_dp\s*=", x)]
        if len(conv) != 1:
            out[name] = "DIFFERENT"
            continue
        intarg = conv[0].split("=", 1)[1].strip()
        if intarg not in ia:
            out[name] = "DIFFERENT"
            continue
        realarg = ra[ia.index(intarg)]
        body = [
            re.sub(r"\by_dp\b", realarg, x)
            for x in istm
            if not re.match(r"y_dp\s*=", x)
        ]
        a = [_norm(x, ia, ires) for x in body]
        b = [_norm(x, ra, rres) for x in join_statements(rbody)]
        out[name] = "same" if a == b else "DIFFERENT"
    return out


def type_components(src: str, module: str) -> list[str]:
    """Names of the ``real(dp)`` components declared by the module's type."""
    m = re.search(rf"type :: {module}\n(.*?)end type {module}", src, re.S)
    if not m:
        raise ValueError(f"{module}: type definition not found")
    return [
        n.strip()
        for d in re.findall(r"real\(dp\) :: (.*)", m.group(1))
        for n in d.split(",")
    ]


def _component(name: str) -> str:
    """``d1Array(15)`` is the component ``d1Array``."""
    return re.sub(r"\(.*\)", "", name).strip()


def check_compare_assign(src: str, module: str) -> None:
    """Raise unless every comparison and assignment has the expected form."""
    src = re.sub(r"&[ \t]*\n[ \t]*&?", " ", src)
    comps = [_component(c) for c in type_components(src, module)]
    for n, args, res, body in re.findall(ROUTINE_RE, src, re.S):
        m = re.match(r"(equal|neq|greater|less|leq|geq)_(.*)", n)
        if not m:
            continue
        op = COMPARE_OPS[m.group(1)]
        (stmt,) = join_statements(body)
        # The dual is on the left unless the name has the other type first.
        mirrored = m.group(2).startswith(("real_dp_", "int_"))
        want = (
            f"z = (this {op} other%val)" if mirrored else
            f"z = (this%val {op} other%val)" if m.group(2) == "self" else
            f"z = (this%val {op} other)"
        )
        if re.sub(r"\s+", "", stmt) != re.sub(r"\s+", "", want):
            raise ValueError(f"{module}.{n}: unexpected body: {stmt}")
    for n, args, body in re.findall(SUBROUTINE_RE, src, re.S):
        if not n.startswith("assign_from_"):
            continue
        stmts = join_statements(body)
        lhs = [re.match(r"this%(\w+)", x).group(1) for x in stmts]
        stmts = [re.sub(r"\(1:\d+\)", "", x) for x in stmts]
        if n == "assign_from_self":
            ok = all(
                re.sub(r"\s+", "", x) == f"this%{l}=other%{l}"
                for x, l in zip(stmts, lhs, strict=True)
            )
        else:
            ok = (
                re.sub(r"\s+", "", stmts[0]) == "this%val=other"
                and all(
                    re.sub(r"\s+", "", x).endswith("=0.0_dp") for x in stmts[1:]
                )
            )
        if not ok or set(lhs) != set(comps):
            raise ValueError(f"{module}.{n}: does not copy/zero all of {comps}")


INT_METHODS = {
    # routine suffix -> Rust body (x is the dual, y or z the integer)
    "add_self_int": ("self, y: i32", "self + f64::from(y)"),
    "add_int_self": ("z: i32, x: Self", "f64::from(z) + x"),
    "sub_self_int": ("self, y: i32", "self - f64::from(y)"),
    "sub_int_self": ("z: i32, x: Self", "f64::from(z) - x"),
    "mul_self_int": ("self, y: i32", "self * f64::from(y)"),
    "mul_int_self": ("z: i32, x: Self", "f64::from(z) * x"),
    "div_self_int": ("self, y: i32", "self / f64::from(y)"),
    "div_int_self": ("z: i32, x: Self", "f64::from(z) / x"),
    "pow_self_int": ("self, y: i32", "self.powf(f64::from(y))"),
    "pow_int_self": ("z: i32, x: Self", "x.rpow(f64::from(z))"),
    "max_self_int": ("self, y: i32", "self.max_scalar(f64::from(y))"),
    "max_int_self": ("z: i32, x: Self", "Self::max_real_self(f64::from(z), x)"),
    "min_self_int": ("self, y: i32", "self.min_scalar(f64::from(y))"),
    "min_int_self": ("z: i32, x: Self", "Self::min_real_self(f64::from(z), x)"),
    "dim_self_int": ("self, y: i32", "self.dim_scalar(f64::from(y))"),
    "dim_int_self": ("z: i32, x: Self", "Self::dim_real_self(f64::from(z), x)"),
}
INT_TWINS = {
    "add_self_int": "add_self_real", "add_int_self": "add_real_self",
    "sub_self_int": "sub_self_real", "sub_int_self": "sub_real_self",
    "mul_self_int": "mul_self_real", "mul_int_self": "mul_real_self",
    "div_self_int": "div_self_real", "div_int_self": "div_real_self",
    "pow_self_int": "pow_self_real", "pow_int_self": "pow_real_self",
    "max_self_int": "max_self_real", "max_int_self": "max_real_self",
    "min_self_int": "min_self_real", "min_int_self": "min_real_self",
    "dim_self_int": "dim_self_real", "dim_int_self": "dim_real_self",
}


def emit_overloads(mesa_dir: Path, tag: str, modules: list[str], cmd: str) -> str:
    """Check every module, then emit the ``impl_overloads!`` macro."""
    report: list[str] = []
    for module in modules:
        src = read_module(mesa_dir, module, tag)
        status = check_int_variants(src)
        bad = {k: v for k, v in status.items() if v != "same"}
        if bad or len(status) != len(INT_METHODS):
            raise ValueError(f"{module}: int variants not equal to real: {bad}")
        check_compare_assign(src, module)
        report.append(f"//! - `{module}`: 16 integer overloads, 19 comparisons, 3 assignments")
    lines = [
        "// SPDX-License-Identifier: GPL-3.0-or-later",
        f"//! Generated from MESA `{tag}` `auto_diff/private/*_module.f90` by",
        "//! `scripts/autodiff/translate_mesa_dual.py --emit-overloads`. Do not",
        "//! edit by hand; rerun the command below against a MESA checkout.",
        "//!",
        "//! The script checked, statement by statement, in each module listed",
        "//! here: every `*_int` routine equals its real-operand twin once",
        "//! `y_dp = <int argument>` is dropped and `y_dp` is replaced by the real",
        "//! argument (so each is written as convert-to-`f64`, call the real",
        "//! routine); every comparison is `z = (this%val OP other)` or its mirror;",
        "//! every `assign_from_*` copies, or zeroes, every component of the type.",
        *report,
        "//!",
        f"//! Command: `{cmd}`",
        "",
        "/// Integer-operand, comparison and assignment overloads of an `auto_diff`",
        "/// type, named as the upstream routines with the module suffix removed.",
        "macro_rules! impl_overloads {",
        "    ([$($gen:tt)*] $ty:ty) => {",
        "        #[allow(clippy::float_cmp, clippy::missing_const_for_fn)]",
        "        impl<$($gen)*> $ty {",
        "            /// `assign_from_self`.",
        "            pub fn assign_from_self(&mut self, other: Self) { *self = other; }",
        "            /// `assign_from_real_dp`.",
        "            pub fn assign_from_real_dp(&mut self, other: f64) { *self = Self::constant(other); }",
        "            /// `assign_from_int`.",
        "            pub fn assign_from_int(&mut self, other: i32) { *self = Self::constant(f64::from(other)); }",
    ]
    for up, f90 in COMPARE_OPS.items():
        sym = "!=" if f90 == "/=" else f90
        for tail, sig, expr in (
            ("self", "&self, b: &Self", f"self.val {sym} b.val"),
            ("real_dp_self", "a: f64, b: &Self", f"a {sym} b.val"),
            ("self_real_dp", "&self, b: f64", f"self.val {sym} b"),
            ("int_self", "a: i32, b: &Self", f"f64::from(a) {sym} b.val"),
            ("self_int", "&self, b: i32", f"self.val {sym} f64::from(b)"),
        ):
            lines += [
                f"            /// `{up}_{tail}`.",
                "            #[must_use]",
                f"            pub fn {up}_{tail}({sig}) -> bool {{ {expr} }}",
            ]
    for name, (sig, expr) in INT_METHODS.items():
        lines += [
            f"            /// `{name}`: the `{INT_TWINS[name]}` routine after `y_dp = int`.",
            "            #[must_use]",
            f"            pub fn {name}({sig}) -> Self {{ {expr} }}",
        ]
    lines += ["        }", "    };", "}", "pub(crate) use impl_overloads;", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesa-dir", type=Path, required=True)
    ap.add_argument("--tag", default="26.4.1")
    ap.add_argument("--module")
    ap.add_argument("--rust-type")
    ap.add_argument("--emit-overloads", action="store_true")
    ap.add_argument("--modules", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.emit_overloads:
        cmd = (
            "python scripts/autodiff/translate_mesa_dual.py --mesa-dir <MESA> "
            f"--emit-overloads --modules {' '.join(a.modules)} --out <out>"
        )
        text = emit_overloads(a.mesa_dir, a.tag, a.modules, cmd)
        a.out.write_text(text, encoding="utf-8")
        print(f"wrote overloads for {len(a.modules)} modules to {a.out}")
        return
    if not a.module or not a.rust_type:
        ap.error("--module and --rust-type are required without --emit-overloads")
    src = read_module(a.mesa_dir, a.module, a.tag)
    text, n = translate_module(src, a.module, a.rust_type, a.tag)
    a.out.write_text(text, encoding="utf-8")
    print(f"wrote {n} routines to {a.out}")


if __name__ == "__main__":
    main()
