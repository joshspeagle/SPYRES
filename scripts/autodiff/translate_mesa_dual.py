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


def _regroup_fortran_unary_minus(expr: str, use_neg_bits: bool = True) -> str:
    """Regroup Fortran unary minus over multiplication/division: ``-a*b`` -> ``-(a*b)``."""
    token_re = re.compile(
        r"\s*(?:"
        r"(\d+\.\d*(?:[eEdD][+-]?\d+)?(?:_dp)?|\d+[eEdD][+-]?\d+(?:_dp)?|\d+)"
        r"|([A-Za-z_][\w.]*(?:\[[^\]]*\])?)"
        r"|(\*\*|[+\-*/(),])"
        r")"
    )
    tokens: list[str] = []
    pos = 0
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        m = token_re.match(expr, pos)
        if not m:
            return expr
        tokens.append(m.group(1) or m.group(2) or m.group(3))
        pos = m.end()

    idx = 0

    def parse_expr() -> str:
        nonlocal idx
        lead = ""
        if idx < len(tokens) and tokens[idx] in ("+", "-"):
            lead = tokens[idx]
            idx += 1
        first, is_mul = parse_mul()
        if lead == "-":
            if idx < len(tokens) and tokens[idx] == "+":
                idx += 1
                rhs, _ = parse_mul()
                res = f"{rhs} - {first}"
            else:
                if use_neg_bits:
                    res = f"f_neg_bits({first})" if is_mul else f"-{first}"
                else:
                    res = f"-({first})" if is_mul else f"-{first}"
        else:
            res = first
        while idx < len(tokens) and tokens[idx] in ("+", "-"):
            op = tokens[idx]
            idx += 1
            rhs, _ = parse_mul()
            res = f"{res} {op} {rhs}"
        return res

    def parse_mul() -> tuple[str, bool]:
        nonlocal idx
        res = parse_primary()
        is_mul = False
        while idx < len(tokens) and tokens[idx] in ("*", "/"):
            op = tokens[idx]
            idx += 1
            rhs = parse_primary()
            res = f"{res} {op} {rhs}"
            is_mul = True
        return res, is_mul

    def parse_primary() -> str:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError(f"unexpected end in expr: {expr}")
        tok = tokens[idx]
        if tok == "(":
            idx += 1
            inner = parse_expr()
            if idx >= len(tokens) or tokens[idx] != ")":
                raise ValueError(f"unmatched '(' in expr: {expr}")
            idx += 1
            return f"({inner})"
        idx += 1
        if idx < len(tokens) and tokens[idx] == "(":
            idx += 1
            args: list[str] = []
            if idx < len(tokens) and tokens[idx] != ")":
                while True:
                    args.append(parse_expr())
                    if idx < len(tokens) and tokens[idx] == ",":
                        idx += 1
                        continue
                    break
            if idx >= len(tokens) or tokens[idx] != ")":
                raise ValueError(f"unmatched call '(' in expr: {expr}")
            idx += 1
            return f"{tok}({', '.join(args)})"
        return tok

    out = parse_expr()
    if idx != len(tokens):
        raise ValueError(f"trailing tokens {tokens[idx:]} in expr: {expr}")
    return out


def translate_expr(expr: str, use_neg_bits: bool = True) -> str:
    """Translate one Fortran expression to Rust, keeping its structure."""
    out = _regroup_fortran_unary_minus(
        expr.replace("%", "."), use_neg_bits=use_neg_bits
    )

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


def _wrap_strict_mesa_ops(expr_rust: str) -> str:
    """Wrap binary `+`, `-`, `*`, `/` in `f_{add,sub,mul,div}_mesa(lhs, rhs)`."""
    token_re = re.compile(
        r"\s*(?:"
        r"(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+|\d+)"
        r"|([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?:\[[^\]]*\])?)"
        r"|([+\-*/(),])"
        r")"
    )
    tokens: list[str] = []
    pos = 0
    while pos < len(expr_rust):
        if expr_rust[pos].isspace():
            pos += 1
            continue
        m = token_re.match(expr_rust, pos)
        if not m:
            raise ValueError(f"cannot tokenize Rust expr: {expr_rust[pos:]}")
        tokens.append(m.group(1) or m.group(2) or m.group(3))
        pos = m.end()

    idx = 0
    op_fn = {
        "+": "f_add_mesa",
        "-": "f_sub_mesa",
        "*": "f_mul_mesa",
        "/": "f_div_mesa",
    }

    def parse_expr() -> str:
        nonlocal idx
        res = parse_mul()
        while idx < len(tokens) and tokens[idx] in ("+", "-"):
            op = tokens[idx]
            idx += 1
            rhs = parse_mul()
            res = f"{op_fn[op]}({res}, {rhs})"
        return res

    def parse_mul() -> str:
        nonlocal idx
        res = parse_unary()
        while idx < len(tokens) and tokens[idx] in ("*", "/"):
            op = tokens[idx]
            idx += 1
            rhs = parse_unary()
            res = f"{op_fn[op]}({res}, {rhs})"
        return res

    def parse_unary() -> str:
        nonlocal idx
        if idx < len(tokens) and tokens[idx] == "+":
            idx += 1
            return parse_unary()
        if idx < len(tokens) and tokens[idx] == "-":
            idx += 1
            sub = parse_unary()
            return f"-({sub})" if sub.startswith("-") else f"-{sub}"
        return parse_primary()

    def parse_primary() -> str:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError(f"unexpected end in Rust expr: {expr_rust}")
        tok = tokens[idx]
        if tok == "(":
            idx += 1
            inner = parse_expr()
            if idx >= len(tokens) or tokens[idx] != ")":
                raise ValueError(f"unmatched '(' in Rust expr: {expr_rust}")
            idx += 1
            return f"({inner})" if inner.startswith("-") else inner
        idx += 1
        if idx < len(tokens) and tokens[idx] == "(":
            idx += 1
            args: list[str] = []
            if idx < len(tokens) and tokens[idx] != ")":
                while True:
                    args.append(parse_expr())
                    if idx < len(tokens) and tokens[idx] == ",":
                        idx += 1
                        continue
                    break
            if idx >= len(tokens) or tokens[idx] != ")":
                raise ValueError(f"unmatched call '(' in Rust expr: {expr_rust}")
            idx += 1
            return f"{tok}({', '.join(args)})"
        return tok

    out = parse_expr()
    if idx != len(tokens):
        raise ValueError(f"trailing tokens {tokens[idx:]} in Rust expr: {expr_rust}")
    return out


def _dim_val_expr(
    name: str, lhs: str, rhs_rust: str, result: str, abs_first: bool
) -> str:
    """Wrap `dim_*` primal sum in `f_add_mesa` matching gfortran `addsd` DST."""
    if (
        name in {"dim_self", "dim_self_real", "dim_real_self", "dim_self_int", "dim_int_self"}
        and lhs == f"{result}%val"
        and rhs_rust.endswith(" + 0.5 * f_abs(q0)")
    ):
        diff = rhs_rust.removesuffix(" + 0.5 * f_abs(q0)")
        if abs_first:
            return f"f_add_mesa(0.5 * f_abs(q0), {diff})"
        return f"f_add_mesa({diff}, 0.5 * f_abs(q0))"
    return rhs_rust


def _order3_nan_order_expr(
    rust_type: str, name: str, lhs: str, rhs_rust: str
) -> str:
    """Apply `auto_diff_real_2var_order3_module.o` `addsd`/`mulsd` DST order."""
    if rust_type != "AutoDiffReal2VarOrder3":
        return rhs_rust
    overrides = {
        ("atan_self", "unary%d1val1_d2val2"): (
            "f_mul_mesa("
            "f_add_mesa(f_neg_bits(4.0 * q10 * x.d1val2 * x.val)"
            " - q14 * (q1 * (q11 + q17) - q11 * q16), q3 * x.d1val1_d2val2), q12)"
        ),
        ("tanh_self", "unary%d3val1"): (
            "f_mul_mesa("
            "f_add_mesa("
            "f_add_mesa("
            "f_sub_mesa(f_neg_bits(2.0 * q9), 6.0 * q10 * x.d2val1),"
            " q11 * q9),"
            " x.d3val1),"
            " q3)"
        ),
        ("cospi_self", "unary%d2val1_d1val2"): (
            "PI * (f_add_mesa(f_neg_bits(q10 * q8) - q2 * x.d2val1_d1val2,"
            " q4 * q9 * x.d1val2) - q6 * x.d2val1)"
        ),
        ("cospi_self", "unary%d3val2"): (
            "PI * f_add_mesa(f_neg_bits(3.0 * PI * q11 * x.d1val2)"
            " - q2 * x.d3val2, q9 * pow3(x.d1val2))"
        ),
        ("cospi_self", "unary%d3val1"): (
            "PI * f_add_mesa(q9 * pow3(x.d1val1),"
            " f_neg_bits(3.0 * q8 * x.d2val1) - q2 * x.d3val1)"
        ),
        ("cos_self", "unary%d3val1"): (
            "f_add_mesa(q1 * pow3(x.d1val1),"
            " f_neg_bits(3.0 * q6 * x.d2val1) - q1 * x.d3val1)"
        ),
        ("cos_self", "unary%d1val1_d2val2"): (
            "f_add_mesa(x.d1val1 * (q1 * q5 - q8),"
            " f_neg_bits(q1 * x.d1val1_d2val2) - q4 * q7)"
        ),
        ("cos_self", "unary%d3val2"): (
            "f_add_mesa(q1 * pow3(x.d1val2),"
            " f_neg_bits(3.0 * q8 * x.d1val2) - q1 * x.d3val2)"
        ),
        ("make_binary_operator", "binary%d3val1"): (
            "f_add_mesa(z_d3y * pow3(y.d1val1),"
            " 3.0 * q16 * x.d1val1 + 3.0 * q17 * y.d1val1 + q11 * q12 + q12 * q14"
            " + q13 * q15 + q13 * q2 + x.d3val1 * z_d1x + y.d3val1 * z_d1y"
            " + z_d3x * pow3(x.d1val1))"
        ),
        ("make_binary_operator", "binary%d2val1_d1val2"): (
            "f_add_mesa(q6 * y.d2val1,"
            " q0 * x.d1val2 * z_d3x + q1 * y.d1val2 * z_d3y + q11 * q18 + q14 * q18"
            " + q15 * q19 + q16 * x.d1val2 + q17 * y.d1val2 + q20 * q21 + q20 * q22"
            " + q3 * y.d1val1_d1val2 + q4 * x.d2val1 + q5 * x.d2val1)"
            " + q7 * y.d2val1 + x.d2val1_d1val2 * z_d1x + y.d2val1_d1val2 * z_d1y"
        ),
        ("make_binary_operator", "binary%d1val1_d2val2"): (
            "f_add_mesa(q9 * y.d1val1 * z_d3y,"
            " 2.0 * q21 * x.d1val1 * y.d1val2 + 2.0 * q22 * x.d1val2 * y.d1val1"
            " + q10 * x.d1val1_d1val2 + q11 * x.d2val2 + q14 * x.d2val2 + q15 * y.d2val2"
            " + q18 * q4 + q19 * q6 + q19 * q7 + q2 * y.d2val2 + q23 * x.d1val1"
            " + q24 * y.d1val1 + q8 * x.d1val1 * z_d3x"
            " + x.d1val1_d2val2 * z_d1x + y.d1val1_d2val2 * z_d1y)"
        ),
        ("make_binary_operator", "binary%d3val2"): (
            "f_add_mesa(z_d3y * pow3(y.d1val2),"
            " 3.0 * q23 * x.d1val2 + 3.0 * q24 * y.d1val2 + q25 * q4 + q25 * q5"
            " + q26 * q6 + q26 * q7 + x.d3val2 * z_d1x + y.d3val2 * z_d1y"
            " + z_d3x * pow3(x.d1val2))"
        ),
    }
    return overrides.get((name, lhs), rhs_rust)


_NON_POW_SWALLOW_RE = re.compile(
    r"\b(f_max|f_min|f_max_mesa|f_min_mesa|heaviside|safe_log)\b"
)
_SGN_RE = re.compile(r"\bsgn\b")
_POW_RE = re.compile(r"\bpow\b")
_POW_SAFE_ROUTINES = {
    "exp10_self",
    "pow_self",
    "pow_self_real",
    "pow_real_self",
    "pow_self_int",
    "pow_int_self",
}
_INPUT_VAL_CHECK_ROUTINES = _POW_SAFE_ROUTINES | {"abs_self"}
_STRICT_OP_RE = re.compile(r"\bf_(?:add|sub|mul|div)_mesa\(")


def _has_nan_swallowing_call(name: str, exprs: list[str]) -> bool:
    """Return True if any expression calls an op that can swallow an input NaN."""
    if any(_NON_POW_SWALLOW_RE.search(e) for e in exprs):
        return True
    if name != "abs_self" and any(_SGN_RE.search(e) for e in exprs):
        return True
    if name not in _POW_SAFE_ROUTINES and any(_POW_RE.search(e) for e in exprs):
        return True
    return False


def _all_temps_used(stmts: list[tuple[str, str]], result: str) -> bool:
    """Return True if no result component is overwritten and every temp is read."""
    seen_fields: set[str] = set()
    for i, (lhs, _) in enumerate(stmts):
        if "%" in lhs:
            if not lhs.startswith(f"{result}%"):
                return False
            if lhs in seen_fields:
                return False
            seen_fields.add(lhs)
        else:
            pat = re.compile(rf"\b{re.escape(lhs)}\b")
            if not any(pat.search(rhs_j) for _, rhs_j in stmts[i + 1 :]):
                return False
    return True


def _order_field_sum(result: str, rust_type: str) -> str | None:
    if rust_type == "AutoDiffReal2VarOrder2":
        fields = ("val", "d1val1", "d1val2", "d2val1", "d1val1_d1val2", "d2val2")
        return " + ".join(f"{result}.{f}" for f in fields)
    if rust_type == "AutoDiffReal2VarOrder3":
        fields = (
            "val",
            "d1val1",
            "d1val2",
            "d2val1",
            "d1val1_d1val2",
            "d2val2",
            "d3val1",
            "d2val1_d1val2",
            "d1val1_d2val2",
            "d3val2",
        )
        return " + ".join(f"{result}.{f}" for f in fields)
    return None


def translate_routine(name: str, args: list[str], result: str, body: str,
                     decls: dict[str, str], rust_type: str) -> str:
    params = []
    for a in args:
        kind = decls.get(a)
        if kind is None:
            raise ValueError(f"{name}: no declaration for argument {a}")
        params.append(f"{a}: {rust_type if kind == 'dual' else 'f64'}")
    sig_params = ", ".join(params)
    abs_first = rust_type == "AutoDiffReal2VarOrder2" and name == "dim_self"

    raw_fast_stmts: list[tuple[str, str]] = []
    fast_lines: list[str] = []
    strict_lines: list[str] = []
    for stmt in join_statements(body):
        m = re.match(r"^([\w%]+)\s*=\s*(.*)$", stmt)
        if not m:
            raise ValueError(f"{name}: cannot translate statement: {stmt}")
        lhs, rhs = m.group(1), m.group(2)
        fast_rhs = translate_expr(rhs, use_neg_bits=False)
        strict_base = translate_expr(rhs, use_neg_bits=True)
        raw_fast_stmts.append((lhs, fast_rhs))
        strict_rhs = _dim_val_expr(name, lhs, strict_base, result, abs_first)
        strict_rhs = _order3_nan_order_expr(rust_type, name, lhs, strict_rhs)
        strict_rhs = _wrap_strict_mesa_ops(strict_rhs)
        if "%" in lhs:
            field = lhs.replace("%", ".")
            fast_lines.append(f"    {field} = {fast_rhs};")
            strict_lines.append(f"    {field} = {strict_rhs};")
        else:
            fast_lines.append(f"    let {lhs} = {fast_rhs};")
            strict_lines.append(f"    let {lhs} = {strict_rhs};")

    strict_op_count = sum(len(_STRICT_OP_RE.findall(l)) for l in strict_lines)
    nan_sum_expr = _order_field_sum(result, rust_type)
    if nan_sum_expr is not None and name in _INPUT_VAL_CHECK_ROUTINES:
        input_exprs = [f"{a}.val" if decls[a] == "dual" else a for a in args]
        nan_sum_expr = f"{nan_sum_expr} + {' + '.join(input_exprs)}"
    use_fast_path = (
        nan_sum_expr is not None
        and strict_op_count >= 2
        and not _has_nan_swallowing_call(name, [r for _, r in raw_fast_stmts])
        and _all_temps_used(raw_fast_stmts, result)
    )
    if not use_fast_path:
        lines = [
            f"/// `{name}` in the upstream module.",
            "#[inline]",
            "#[must_use]",
            f"pub fn {name}({sig_params}) -> {rust_type} {{",
            f"    let mut {result} = {rust_type}::default();",
            *strict_lines,
            f"    {result}",
            "}",
        ]
        return "\n".join(lines)

    arg_names = ", ".join(args)
    fast_fn = [
        f"/// `{name}` in the upstream module.",
        "#[inline]",
        "#[must_use]",
        f"pub fn {name}({sig_params}) -> {rust_type} {{",
        f"    let mut {result} = {rust_type}::default();",
        *fast_lines,
        f"    if ({nan_sum_expr}).is_nan() {{",
        f"        return {name}_nan({arg_names});",
        "    }",
        f"    {result}",
        "}",
    ]
    nan_fn = [
        f"/// Cold SSE2 NaN fallback for `{name}`.",
        "#[cold]",
        "#[inline(never)]",
        f"fn {name}_nan({sig_params}) -> {rust_type} {{",
        f"    let mut {result} = {rust_type}::default();",
        *strict_lines,
        f"    {result}",
        "}",
    ]
    return "\n".join(fast_fn + [""] + nan_fn)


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
    parts_body: list[str] = []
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
        parts_body.append("")
        parts_body.append(translate_routine(name, args, result, body, decls, rust_type))
        n += 1
    body_text = "\n".join(parts_body)
    support_syms = ["f_abs", "f_max", "f_min", "f_neg_bits", "f_sqrt", "heaviside", "sgn"]
    for sym in ("arrays_have_nan", "f_add_mesa", "f_div_mesa", "f_mul_mesa", "f_sub_mesa"):
        if re.search(rf"\b{sym}\(", body_text):
            support_syms.append(sym)
    support_syms.sort()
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
        f"use crate::support::{{{', '.join(support_syms)}}};",
        f"use crate::{rust_type};",
    ]
    parts.append(body_text)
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
    "max_self_int": (
        "self, y: i32",
        "let c = f64::from(y);\n"
        "                let mut r = self.max_scalar(c);\n"
        "                r.val = if $dst_first { f_max_mesa(c, self.val) } else { f_max_mesa(self.val, c) };\n"
        "                r",
    ),
    "max_int_self": (
        "z: i32, x: Self",
        "let c = f64::from(z);\n"
        "                let mut r = Self::max_real_self(c, x);\n"
        "                r.val = if $dst_first { f_max_mesa(c, x.val) } else { f_max_mesa(x.val, c) };\n"
        "                r",
    ),
    "min_self_int": (
        "self, y: i32",
        "let c = f64::from(y);\n"
        "                let mut r = self.min_scalar(c);\n"
        "                r.val = if $dst_first { f_min_mesa(c, self.val) } else { f_min_mesa(self.val, c) };\n"
        "                r",
    ),
    "min_int_self": (
        "z: i32, x: Self",
        "let c = f64::from(z);\n"
        "                let mut r = Self::min_real_self(c, x);\n"
        "                r.val = if $dst_first { f_min_mesa(c, x.val) } else { f_min_mesa(x.val, c) };\n"
        "                r",
    ),
    "dim_self_int": ("self, y: i32", "self.dim_scalar(f64::from(y))"),
    "dim_int_self": ("z: i32, x: Self", "Self::dim_real_self(f64::from(z), x)"),
}
# True where the object computes max/min of the *_int routines with the
# converted integer as the destination operand of maxsd/minsd, False where
# the dual's value is the destination (read from auto_diff/make/*.o with
# scripts/autodiff/minmax_operand_order.py, recorded in
# benchmarks/fortran_mesa/autodiff_support_int/int_minmax_operand_order.txt).
INT_MINMAX_DST_FIRST = {
    "auto_diff_real_1var_order1": True,
    "auto_diff_real_2var_order1": False,
    "auto_diff_real_4var_order1": False,
    "auto_diff_real_15var_order1": True,
    "auto_diff_real_star_order1": True,
    "auto_diff_real_2var_order2": False,
    "auto_diff_real_2var_order3": False,
    "auto_diff_real_tdc": False,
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


def _overload_methods(dst_first: str) -> list[str]:
    """Methods of one type: assignments, comparisons, integer operands."""
    ind = "    "
    lines = [
        f"{ind}/// `assign_from_self`.",
        f"{ind}pub fn assign_from_self(&mut self, other: Self) {{",
        f"{ind}    *self = other;",
        f"{ind}}}",
        f"{ind}/// `assign_from_real_dp`.",
        f"{ind}pub fn assign_from_real_dp(&mut self, other: f64) {{",
        f"{ind}    *self = Self::constant(other);",
        f"{ind}}}",
        f"{ind}/// `assign_from_int`.",
        f"{ind}pub fn assign_from_int(&mut self, other: i32) {{",
        f"{ind}    *self = Self::constant(f64::from(other));",
        f"{ind}}}",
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
                f"{ind}/// `{up}_{tail}`.",
                f"{ind}#[must_use]",
                f"{ind}pub fn {up}_{tail}({sig}) -> bool {{",
                f"{ind}    {expr}",
                f"{ind}}}",
            ]
    for name, (sig, expr) in INT_METHODS.items():
        lines += [
            f"{ind}/// `{name}`: the `{INT_TWINS[name]}` routine after `y_dp = int`.",
            f"{ind}#[must_use]",
            f"{ind}pub fn {name}({sig}) -> Self {{",
        ]
        for e in expr.replace("$dst_first", dst_first).split("\n"):
            lines.append(f"{ind}    {e.strip()}")
        lines.append(f"{ind}}}")
    return lines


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
        "//! routine). The four `max`/`min` integer routines differ from their real",
        "//! twins in the operand order of `maxsd`/`minsd` in the compiled",
        "//! objects, so they set `val` with the order read from the objects",
        "//! (`INT_MINMAX_DST_FIRST`, checked by `minmax_operand_order.py`, output in",
        "//! `benchmarks/fortran_mesa/autodiff_support_int/int_minmax_operand_order.txt`).",
        "//! Every comparison is `z = (this%val OP other)` or its mirror;",
        "//! every `assign_from_*` copies, or zeroes, every component of the type.",
        *report,
        "//!",
        f"//! Command: `{cmd}`",
        "",
        "#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]",
        "",
        "use crate::support::{f_max_mesa, f_min_mesa};",
        "use crate::{AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder3, DualOrder1};",
    ]
    for header, dst_first in (
        ("impl<const N: usize> DualOrder1<N>", "N != 2 && N != 4"),
        ("impl AutoDiffReal2VarOrder2", "false"),
        ("impl AutoDiffReal2VarOrder3", "false"),
    ):
        lines += ["", f"{header} {{"] + _overload_methods(dst_first) + ["}"]
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# auto_diff_real_tdc: the type carries an array of structure partials
# (``d1Array(1:33)``) and one of mixed partials (``d1val1_d1Array(1:33)``),
# so a statement on those components is one expression per element.
# ---------------------------------------------------------------------------

TDC_TYPE = "AutoDiffRealTdc<N>"
# Routines whose Max/Min operand order is not the source order: the object
# computes Min(x%val, y) as minsd with y as destination (read from
# auto_diff_real_tdc_module.o, see minmax_operand_order.py).
TDC_SWAPPED_MIN = {"min_self", "min_self_real", "min_real_self"}


def _tdc_expr(
    expr: str, arrays: set[str], elementwise: bool, use_neg_bits: bool = True
) -> str:
    out = expr
    idx = "[i]" if elementwise else ""
    out = re.sub(r"%d1val1_d1Array(?:\(1:33\))?", f".d1val1_d1_array{idx}", out)
    out = re.sub(r"%d1Array(?:\(1:33\))?", f".d1_array{idx}", out)
    for a in arrays:
        out = re.sub(rf"\b{a}\b(?:\(1:33\))?", f"{a}{idx}", out)
    out = translate_expr(out, use_neg_bits=use_neg_bits)
    out = re.sub(r"\bf_max\(", "f_max_mesa(", out)
    return re.sub(r"\bf_min\(", "f_min_mesa(", out)


def _tdc_nan_order_expr(name: str, lhs: str, rexpr: str) -> str:
    """Apply `auto_diff_real_tdc_module.o` `mulsd`/`mulpd` DST order."""
    overrides = {
        ("exp_self", "unary%d1val1"): "x.d1val1 * q0",
        ("exp_self", "unary%d1Array"): "x.d1_array[i] * q0",
        ("exp_self", "unary%d1val1_d1Array"): (
            "(x.d1_array[i] * x.d1val1 + x.d1val1_d1_array[i]) * q0"
        ),
        ("tanh_self", "unary%d1val1"): "f_neg_bits(x.d1val1 * q1)",
        ("tanh_self", "unary%d1Array"): "f_neg_bits(x.d1_array[i] * q1)",
        ("tanh_self", "unary%d1val1_d1Array"): (
            "f_neg_bits((x.d1_array[i] * (2.0 * q0) * x.d1val1"
            " - x.d1val1_d1_array[i]) * powm1(pow2(cosh(x.val))))"
        ),
    }
    return overrides.get((name, lhs), rexpr)


def translate_tdc_routine(
    name: str, args: list[str], result: str, body: str, minmax_swapped: bool
) -> str:
    decls: dict[str, str] = {}
    arrays: set[str] = set()
    for kind, names in re.findall(
        r"^\s*(type\(\w+\)|real\(dp\)|integer), intent\(in\) :: (.*)$", body, re.M
    ):
        k = "dual" if kind.startswith("type") else "int" if kind == "integer" else "real"
        for v in names.split(","):
            decls[v.strip()] = k
    for a in re.findall(r"^\s*real\(dp\) :: (\w+)\(1:33\)", body, re.M):
        arrays.add(a)
    rust_ty = {"dual": TDC_TYPE, "real": "f64", "int": "i32"}
    params = ", ".join(f"{a}: {rust_ty[decls[a]]}" for a in args)
    init_block = [
        f"    let mut {result} = AutoDiffRealTdc::<N> {{",
        "        val: 0.0,",
        "        d1val1: 0.0,",
        "        d1_array: [0.0; N],",
        "        d1val1_d1_array: [0.0; N],",
        "    };",
    ]
    raw_fast_stmts: list[tuple[str, str]] = []
    fast_lines: list[str] = []
    strict_lines: list[str] = []
    for stmt in join_statements(body):
        m = re.match(r"^([\w%]+(?:\(1:33\))?)\s*=\s*(.*)$", stmt)
        if not m:
            raise ValueError(f"{name}: cannot translate statement: {stmt}")
        lhs, rhs = m.group(1), m.group(2)
        if lhs.endswith("(1:33)") or lhs.endswith(("%d1Array", "%d1val1_d1Array")):
            base = lhs.removesuffix("(1:33)")
            fast_rexpr = _tdc_expr(rhs, arrays, True, use_neg_bits=False)
            strict_base = _tdc_expr(rhs, arrays, True, use_neg_bits=True)
            raw_fast_stmts.append((base, fast_rexpr))
            strict_rexpr = _tdc_nan_order_expr(name, base, strict_base)
            strict_rexpr = _wrap_strict_mesa_ops(strict_rexpr)
            if "%" in base:
                comp = {
                    f"{result}%d1Array": "d1_array",
                    f"{result}%d1val1_d1Array": "d1val1_d1_array",
                }[base]
                fast_var = "i" if "[i]" in fast_rexpr else "_i"
                strict_var = "i" if "[i]" in strict_rexpr else "_i"
                fast_lines.append(
                    f"    {result}.{comp} = array::from_fn(|{fast_var}| {fast_rexpr});"
                )
                strict_lines.append(
                    f"    {result}.{comp} = array::from_fn(|{strict_var}| {strict_rexpr});"
                )
            else:
                fast_var = "i" if "[i]" in fast_rexpr else "_i"
                strict_var = "i" if "[i]" in strict_rexpr else "_i"
                fast_lines.append(
                    f"    let {base}: [f64; N] = array::from_fn(|{fast_var}| {fast_rexpr});"
                )
                strict_lines.append(
                    f"    let {base}: [f64; N] = array::from_fn(|{strict_var}| {strict_rexpr});"
                )
            continue
        if decls.get(rhs.strip()) == "int" and lhs == "y_dp":
            conv_line = f"    let {lhs} = f64::from({rhs.strip()});"
            raw_fast_stmts.append((lhs, rhs.strip()))
            fast_lines.append(conv_line)
            strict_lines.append(conv_line)
            continue
        fast_rexpr = _tdc_expr(rhs, arrays, False, use_neg_bits=False)
        strict_base = _tdc_expr(rhs, arrays, False, use_neg_bits=True)
        raw_fast_stmts.append((lhs, fast_rexpr))
        strict_rexpr = _dim_val_expr(name, lhs, strict_base, result, True)
        if swapped_minmax_stmt(strict_rexpr, minmax_swapped):
            strict_rexpr = swapped_minmax_stmt(strict_rexpr, minmax_swapped)
        strict_rexpr = _tdc_nan_order_expr(name, lhs, strict_rexpr)
        strict_rexpr = _wrap_strict_mesa_ops(strict_rexpr)
        if "%" in lhs:
            field = lhs.replace("%", ".")
            fast_lines.append(f"    {field} = {fast_rexpr};")
            strict_lines.append(f"    {field} = {strict_rexpr};")
        else:
            fast_lines.append(f"    let {lhs} = {fast_rexpr};")
            strict_lines.append(f"    let {lhs} = {strict_rexpr};")

    strict_op_count = sum(len(_STRICT_OP_RE.findall(l)) for l in strict_lines)
    use_fast_path = (
        strict_op_count >= 2
        and not _has_nan_swallowing_call(name, [r for _, r in raw_fast_stmts])
        and _all_temps_used(raw_fast_stmts, result)
    )
    if not use_fast_path:
        lines = [
            f"/// `{name}` in the upstream module.",
            "#[inline]",
            "#[must_use]",
            f"pub fn {name}<const N: usize>({params}) -> {TDC_TYPE} {{",
            *init_block,
            *strict_lines,
            f"    {result}",
            "}",
        ]
        return "\n".join(lines)

    arg_names = ", ".join(args)
    acc_terms = [f"{result}.val", f"{result}.d1val1"]
    if name in _INPUT_VAL_CHECK_ROUTINES:
        acc_terms.extend(
            f"{a}.val" if decls[a] == "dual" else a
            for a in args
            if decls[a] != "int"
        )
    fast_fn = [
        f"/// `{name}` in the upstream module.",
        "#[inline]",
        "#[must_use]",
        f"pub fn {name}<const N: usize>({params}) -> {TDC_TYPE} {{",
        *init_block,
        *fast_lines,
        f"    if arrays_have_nan({' + '.join(acc_terms)}, &{result}.d1_array, &{result}.d1val1_d1_array) {{",
        f"        return {name}_nan({arg_names});",
        "    }",
        f"    {result}",
        "}",
    ]
    nan_fn = [
        f"/// Cold SSE2 NaN fallback for `{name}`.",
        "#[cold]",
        "#[inline(never)]",
        f"fn {name}_nan<const N: usize>({params}) -> {TDC_TYPE} {{",
        *init_block,
        *strict_lines,
        f"    {result}",
        "}",
    ]
    return "\n".join(fast_fn + [""] + nan_fn)


def swapped_minmax_stmt(rexpr: str, swapped: bool) -> str | None:
    """Return ``rexpr`` with ``f_min_mesa`` operands swapped, when needed."""
    if not swapped:
        return None
    m = re.fullmatch(r"f_min_mesa\((.*), (.*)\)", rexpr)
    return f"f_min_mesa({m.group(2)}, {m.group(1)})" if m else None


def translate_tdc_module(src: str, module: str, tag: str, cmd: str) -> tuple[str, int]:
    src = re.sub(r"&[ \t]*\n[ \t]*&?", " ", src)
    comps = [_component(c) for c in type_components(src, module)]
    if comps != ["val", "d1val1", "d1Array", "d1val1_d1Array"]:
        raise ValueError(f"{module}: unexpected components {comps}")
    status = check_int_variants(src)
    check_compare_assign(src, module)
    tdc_routines: list[str] = []
    n = 0
    for name, arglist, result, body in re.findall(ROUTINE_RE, src, re.S):
        if name.startswith(("equal_", "neq_", "greater_", "less_", "leq_", "geq_")):
            continue
        args = [a.strip() for a in arglist.split(",") if a.strip()]
        tdc_routines += ["", translate_tdc_routine(name, args, result, body, name in TDC_SWAPPED_MIN)]
        n += 1
    tdc_body = "\n".join(tdc_routines)
    ad_syms = ["f_abs", "f_max_mesa", "f_min_mesa", "f_neg_bits", "f_sqrt", "heaviside", "sgn"]
    for sym in ("arrays_have_nan", "f_add_mesa", "f_div_mesa", "f_mul_mesa", "f_sub_mesa"):
        if re.search(rf"\b{sym}\(", tdc_body):
            ad_syms.append(sym)
    ad_syms.sort()
    parts = [
        "// SPDX-License-Identifier: GPL-3.0-or-later",
        f"//! Generated from MESA `{tag}` `auto_diff/private/{module}_module.f90` by",
        "//! `scripts/autodiff/translate_mesa_dual.py --tdc`. Do not edit by hand:",
        "//! rerun the command below against a MESA checkout instead (`#1301`).",
        "//!",
        "//! Each function is one upstream routine, statement by statement, with its",
        "//! temporaries and parentheses; a statement on `d1Array(1:33)` or",
        "//! `d1val1_d1Array(1:33)` becomes one expression per element. The script",
        "//! checked that every comparison is `z = (this%val OP other)` (or its",
        "//! mirror) and that every assignment sets every component, so those are",
        "//! written as methods on the type. The `Min` calls of `min_self`,",
        "//! `min_self_real` and `min_real_self` have their operands swapped, as",
        "//! the object computes them (`minsd` with the second argument as",
        "//! destination); every other `Max`/`Min` keeps the source order, which is",
        "//! the object's (`minmax_operand_order.py`).",
        "//!",
        f"//! Command: `{cmd}`",
        "",
        "#![allow(",
        "    clippy::many_single_char_names,",
        "    clippy::too_many_lines,",
        "    clippy::too_many_arguments,",
        "    clippy::neg_multiply,",
        "    clippy::suboptimal_flops,",
        "    clippy::similar_names,",
        "    clippy::precedence,",
        "    clippy::unreadable_literal,",
        "    clippy::float_cmp,",
        "    clippy::manual_midpoint,",
        "    clippy::unnecessary_cast,",
        "    unused_parens,",
        "    dead_code",
        ")]",
        "",
        "use std::array;",
        "",
        f"use spyres_autodiff::{{{', '.join(ad_syms)}}};",
        "use spyres_const::{LN10, PI};",
        "use spyres_math::{",
        "    acos, acosh, asin, asinh, atan, atanh, cos, cosh, exp, expm1, log, log1p,",
        "    pow, pow2, pow3, pow4, pow5, pow6, pow7, pow8, powm1, safe_log, sin, sinh,",
        "    tan, tanh,",
        "};",
        "",
        "use crate::tdc_dual::AutoDiffRealTdc;",
        "",
        "impl<const N: usize> AutoDiffRealTdc<N> {",
    ]
    parts += ["    /// `assign_from_self`.", "    pub fn assign_from_self(&mut self, other: Self) {", "        *self = other;", "    }"]
    for nm, arg in (("real_dp", "f64"), ("int", "i32")):
        conv = "other" if nm == "real_dp" else "f64::from(other)"
        parts += [
            f"    /// `assign_from_{nm}`.",
            f"    pub fn assign_from_{nm}(&mut self, other: {arg}) {{",
            "        *self = Self {",
            f"            val: {conv},",
            "            d1val1: 0.0,",
            "            d1_array: [0.0; N],",
            "            d1val1_d1_array: [0.0; N],",
            "        };",
            "    }",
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
            parts += [f"    /// `{up}_{tail}`.", "    #[must_use]", f"    pub fn {up}_{tail}({sig}) -> bool {{", f"        {expr}", "    }"]
    parts.append("}")
    parts.append(tdc_body)
    parts.append("")
    return "\n".join(parts), n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesa-dir", type=Path, required=True)
    ap.add_argument("--tag", default="26.4.1")
    ap.add_argument("--module")
    ap.add_argument("--rust-type")
    ap.add_argument("--emit-overloads", action="store_true")
    ap.add_argument("--tdc", action="store_true")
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
    if a.tdc:
        cmd = (
            "python scripts/autodiff/translate_mesa_dual.py --mesa-dir <MESA> "
            "--tdc --module auto_diff_real_tdc --out <out>"
        )
        text, n = translate_tdc_module(
            read_module(a.mesa_dir, a.module, a.tag), a.module, a.tag, cmd
        )
        a.out.write_text(text, encoding="utf-8")
        print(f"wrote {n} routines to {a.out}")
        return
    if not a.module or not a.rust_type:
        ap.error("--module and --rust-type are required without --emit-overloads")
    src = read_module(a.mesa_dir, a.module, a.tag)
    text, n = translate_module(src, a.module, a.rust_type, a.tag)
    a.out.write_text(text, encoding="utf-8")
    print(f"wrote {n} routines to {a.out}")


if __name__ == "__main__":
    main()
