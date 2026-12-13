#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministically generate `crates/spyres-math/src/crlibm/tables/*.rs` from
vendored INRIA `crlibm 1.0beta4` C headers (`crates/spyres-crlibm-sys/csrc/`).

Usage:
    python crates/spyres-math/scripts/gen_crlibm_tables.py
    python crates/spyres-math/scripts/gen_crlibm_tables.py --check
    python crates/spyres-math/scripts/gen_crlibm_tables.py --verify-c
"""

from __future__ import annotations

import argparse
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
CRATE_DIR = SCRIPT_PATH.parent.parent
WORKSPACE_ROOT = CRATE_DIR.parent.parent
CSRC_DIR = WORKSPACE_ROOT / "crates" / "spyres-crlibm-sys" / "csrc"
TABLES_DIR = CRATE_DIR / "src" / "crlibm" / "tables"

COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
LINE_COMMENT_RE = re.compile(r"//[^\n]*")

SCS_NB_BITS = 30
SCS_MAX_RANGE = 32


def strip_comments(text: str) -> str:
    text = COMMENT_RE.sub("", text)
    return LINE_COMMENT_RE.sub("", text)


def preprocess_endian(text: str, *, big_endian: bool) -> str:
    """Resolve `#ifdef WORDS_BIGENDIAN`/`#else`/`#endif` and `#if 0`."""
    lines = text.splitlines()
    out: list[str] = []
    # Stack entries: (active: bool, is_endian: bool, else_seen: bool)
    stack: list[tuple[bool, bool, bool]] = []

    def currently_active() -> bool:
        return all(a for a, _, _ in stack)

    for raw in lines:
        s = raw.strip()
        if s.startswith("#ifdef WORDS_BIGENDIAN"):
            stack.append((big_endian, True, False))
            continue
        if re.match(r"^#if\s+0\b", s):
            stack.append((False, False, False))
            continue
        if (
            s.startswith("#if ")
            or s.startswith("#ifdef ")
            or s.startswith("#ifndef ")
        ):
            # Ignore other directives unless nested; keep `#ifndef` guards.
            if (
                s.startswith("#ifndef _")
                or s.startswith("#ifndef CRLIBM")
                or s.startswith("#ifndef INCLUDE")
                or s.startswith("#ifndef TRIPLE")
                or s.startswith("#ifndef SCS")
            ):
                stack.append((True, False, False))
            elif "SCS_TYPECPU_SPARC" in s:
                stack.append((False, True, False))
            elif "SCS_USE_FLT_MULT" in s:
                stack.append((False, True, False))
            elif (
                "CRLIBM_TYPECPU_" in s
                or "HAVE_" in s
                or "BUILD_INTERVAL" in s
                or "EVAL_PERF" in s
            ):
                stack.append((False, False, False))
            else:
                stack.append((True, False, False))
            continue
        if s.startswith("#elif "):
            if stack:
                _, is_e, _ = stack.pop()
                stack.append((False, is_e, False))
            continue
        if s.startswith("#else"):
            if stack:
                active, is_e, _ = stack.pop()
                if is_e:
                    stack.append((not active, True, True))
                else:
                    stack.append((False, False, True))
            continue
        if s.startswith("#endif"):
            if stack:
                stack.pop()
            continue
        if currently_active():
            out.append(raw)
    return "\n".join(out)


def fmt_u64(val: int) -> str:
    h = f"{val & 0xFFFF_FFFF_FFFF_FFFF:016x}"
    return f"0x{h[0:4]}_{h[4:8]}_{h[8:12]}_{h[12:16]}"


def fmt_u32(val: int) -> str:
    h = f"{val & 0xFFFF_FFFF:08x}"
    return f"0x{h[0:4]}_{h[4:8]}"


def f64_bits_from_literal(expr: str) -> int:
    s = expr.strip()
    if s.startswith("0x") or s.startswith("-0x") or s.startswith("+0x"):
        if "p" in s.lower() or "." in s:
            val = float.fromhex(s)
            return int(struct.unpack(">Q", struct.pack(">d", val))[0])
    val = float(s)
    return int(struct.unpack(">Q", struct.pack(">d", val))[0])


def f32_bits_from_double_literal(expr: str) -> int:
    """Match C `static const rri` init (`double` literal -> `float`)."""
    val_f64 = float(expr.strip())
    return int(struct.unpack(">I", struct.pack(">f", val_f64))[0])


def eval_c_int_expr(expr: str) -> int:
    e = expr.strip()
    e = e.replace("SCS_NB_BITS", str(SCS_NB_BITS))
    e = e.replace("SCS_MAX_RANGE", str(SCS_MAX_RANGE))
    if not re.fullmatch(r"[0-9a-fA-FxX\s+\-*()<>&|]+", e):
        raise ValueError(f"Unexpected integer expression: {expr!r}")
    return int(eval(e, {"__builtins__": {}}, {}))


def db_number_to_bits(hi_first: bool, w0_expr: str, w1_expr: str) -> int:
    w0 = eval_c_int_expr(w0_expr) & 0xFFFF_FFFF
    w1 = eval_c_int_expr(w1_expr) & 0xFFFF_FFFF
    if hi_first:
        hi, lo = w0, w1
    else:
        lo, hi = w0, w1
    return (hi << 32) | lo


def parse_brace_group(text: str, pos: int) -> tuple[list[object], int]:
    """Parse balanced `{ ... }` C initializer into nested lists/strings."""
    assert text[pos] == "{"
    pos += 1
    items: list[object] = []
    cur: list[str] = []
    while pos < len(text):
        ch = text[pos]
        if ch == "{":
            sub, pos = parse_brace_group(text, pos)
            items.append(sub)
        elif ch == "}":
            tok = "".join(cur).strip()
            if tok:
                items.append(tok)
            return items, pos + 1
        elif ch == ",":
            tok = "".join(cur).strip()
            if tok:
                items.append(tok)
            cur = []
            pos += 1
        else:
            cur.append(ch)
            pos += 1
    raise ValueError("Unclosed '{' in C initializer")


def find_initializer(text: str, var_name: str) -> list[object]:
    m = re.search(
        rf"\b{re.escape(var_name)}\b(?:\s*\[[^\]]*\])*\s*=\s*\{{", text
    )
    if not m:
        raise ValueError(f"Could not find initializer for {var_name!r}")
    brace_pos = m.end() - 1
    parsed, _ = parse_brace_group(text, brace_pos)
    return parsed


def unwrap_db_item(item: object, *, big_endian: bool) -> int:
    """Unwrap `{{w0, w1}}` or `{w0, w1}` into IEEE-754 `u64` bits."""
    cur = item
    while isinstance(cur, list) and len(cur) == 1 and isinstance(cur[0], list):
        cur = cur[0]
    if not isinstance(cur, list) or len(cur) != 2:
        raise ValueError(f"Expected 2-word db_number initializer, got {item!r}")
    w0, w1 = cur
    assert isinstance(w0, str) and isinstance(w1, str)
    return db_number_to_bits(big_endian, w0, w1)


def unwrap_scs_item(item: object) -> tuple[list[int], int, int, int]:
    """Parse `{{w0..w7}, DB_ONE, index, sign}` -> `(words, exc, idx, sgn)`."""
    if not isinstance(item, list) or len(item) != 4:
        raise ValueError(f"Expected 4-field scs initializer, got {item!r}")
    words_raw, exc_raw, idx_raw, sgn_raw = item
    assert isinstance(words_raw, list) and len(words_raw) == 8
    words = [int(str(w), 0) for w in words_raw]
    if isinstance(exc_raw, str) and exc_raw.strip() == "DB_ONE":
        exc_bits = 0x3FF0_0000_0000_0000
    else:
        exc_bits = unwrap_db_item(exc_raw, big_endian=False)
    idx = int(str(idx_raw), 0)
    sgn = int(str(sgn_raw), 0)
    return words, exc_bits, idx, sgn


def parse_defines(text: str) -> dict[str, str]:
    defs: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"^#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+(.+)$", s)
        if m:
            defs[m.group(1)] = m.group(2).strip()
    return defs


def to_screaming_snake(name: str) -> str:
    # Handle known camelCase / alphanumeric crlibm constant names cleanly.
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    s = s.replace("__", "_").upper()
    return s


def fmt_f64_const(bits: int) -> str:
    return f"f64::from_bits({fmt_u64(bits)})"


def fmt_f32_const(bits: int) -> str:
    return f"f32::from_bits({fmt_u32(bits)})"


def fmt_scs_const(words: list[int], exc_bits: int, idx: int, sgn: int) -> str:
    w_str = ", ".join(fmt_u32(w) for w in words)
    return (
        f"Scs {{ h_word: [{w_str}], "
        f"exception: f64::from_bits({fmt_u64(exc_bits)}), "
        f"index: {idx}, sign: {sgn} }}"
    )


def header_banner(source_files: list[str], doc: str) -> list[str]:
    joined = ", ".join(source_files)
    return [
        "// SPDX-License-Identifier: GPL-3.0-or-later",
        (
            "// @generated by `crates/spyres-math/scripts/gen_crlibm_tables.py`"
            f" from `{joined}`."
        ),
        "// Do not edit by hand.",
        "",
        f"//! {doc}",
        "",
    ]


def verify_big_vs_little(
    raw_text: str, var_name: str, expected_le: list[int]
) -> None:
    if "WORDS_BIGENDIAN" not in raw_text:
        return
    be_clean = strip_comments(preprocess_endian(raw_text, big_endian=True))
    be_init = find_initializer(be_clean, var_name)
    flat_be: list[int] = []

    def collect(node: object) -> None:
        if (
            isinstance(node, list)
            and len(node) == 1
            and isinstance(node[0], list)
            and len(node[0]) == 2
            and all(isinstance(x, str) for x in node[0])
        ):
            flat_be.append(unwrap_db_item(node, big_endian=True))
        elif (
            isinstance(node, list)
            and len(node) == 2
            and all(isinstance(x, str) for x in node)
        ):
            flat_be.append(unwrap_db_item(node, big_endian=True))
        elif isinstance(node, list):
            for el in node:
                collect(el)

    collect(be_init)
    if flat_be != expected_le:
        raise ValueError(
            f"Big-endian vs little-endian mismatch for {var_name!r}: "
            f"{len(flat_be)} vs {len(expected_le)}"
        )


def parse_scalar_db(text_le: str, text_raw: str, name: str) -> int:
    item = find_initializer(text_le, name)
    bits = unwrap_db_item(item, big_endian=False)
    verify_big_vs_little(text_raw, name, [bits])
    return bits


def gen_scs_table() -> tuple[str, dict[str, tuple[str, object]]]:
    cr_priv_raw = (CSRC_DIR / "crlibm_private.c").read_text(encoding="latin-1")
    scs_priv_raw = (CSRC_DIR / "scs_lib" / "scs_private.c").read_text(
        encoding="latin-1"
    )
    cr_le = strip_comments(preprocess_endian(cr_priv_raw, big_endian=False))
    scs_le = strip_comments(preprocess_endian(scs_priv_raw, big_endian=False))

    lines = header_banner(
        ["crlibm_private.c", "scs_lib/scs_private.c"],
        "Constants for fixed-size 240-bit `scs_lib` multiprecision arithmetic.",
    )
    lines.append("use crate::crlibm::scs::Scs;")
    lines.append("")

    verify_items: dict[str, tuple[str, object]] = {}
    for c_name, r_name in [
        ("scs_zer", "SCS_ZERO"),
        ("scs_half", "SCS_HALF"),
        ("scs_one", "SCS_ONE"),
        ("scs_two", "SCS_TWO"),
        ("scs_sixinv", "SCS_SIXINV"),
    ]:
        words, exc_bits, idx, sgn = unwrap_scs_item(
            find_initializer(cr_le, c_name)
        )
        scs_val = fmt_scs_const(words, exc_bits, idx, sgn)
        lines.append(f"pub(crate) const {r_name}: Scs = {scs_val};")
        verify_items[f"crlibm_private:{c_name}"] = (
            "scs",
            (words, exc_bits, idx, sgn),
        )

    lines.append("")
    for c_name, r_name in [
        ("radix_one_double", "SCS_RADIX_ONE_DOUBLE"),
        ("radix_two_double", "SCS_RADIX_TWO_DOUBLE"),
        ("radix_mone_double", "SCS_RADIX_MONE_DOUBLE"),
        ("radix_mtwo_double", "SCS_RADIX_MTWO_DOUBLE"),
        ("radix_rng_double", "SCS_RADIX_RNG_DOUBLE"),
        ("radix_mrng_double", "SCS_RADIX_MRNG_DOUBLE"),
        ("max_double", "SCS_MAX_DOUBLE"),
        ("min_double", "SCS_MIN_DOUBLE"),
    ]:
        bits = parse_scalar_db(scs_le, scs_priv_raw, c_name)
        lines.append(f"pub(crate) const {r_name}: f64 = {fmt_f64_const(bits)};")
        verify_items[f"scs_private:{c_name}"] = ("f64", bits)

    return "\n".join(lines) + "\n", verify_items


def gen_rem_pio2_table() -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / "rem_pio2_accurate.h").read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    lines = header_banner(
        ["rem_pio2_accurate.h"],
        (
            "Constants for arbitrary-range `pi/2` argument reduction "
            "(`rem_pio2_scs`)."
        ),
    )
    lines.append("use crate::crlibm::scs::Scs;")
    lines.append("")

    two_over_pi = [
        int(str(x), 0) for x in find_initializer(clean, "two_over_pi")
    ]
    assert len(two_over_pi) == 48
    lines.append("pub(crate) const TWO_OVER_PI: [i32; 48] = [")
    for i in range(0, len(two_over_pi), 4):
        chunk = ", ".join(fmt_u32(v) for v in two_over_pi[i : i + 4])
        lines.append(f"    {chunk},")
    lines.append("];")
    lines.append("")

    words, exc_bits, idx, sgn = unwrap_scs_item(find_initializer(clean, "Pio2"))
    pio2_val = fmt_scs_const(words, exc_bits, idx, sgn)
    lines.append(f"pub(crate) const PIO2: Scs = {pio2_val};")
    return "\n".join(lines) + "\n", {
        "rem_pio2_accurate.h:Pio2": ("scs", (words, exc_bits, idx, sgn)),
    }


def emit_f64_defines(
    defs: dict[str, str],
    names: list[tuple[str, str]],
    verify_prefix: str,
    verify_items: dict[str, tuple[str, object]],
) -> list[str]:
    out: list[str] = []
    for c_name, r_name in names:
        bits = f64_bits_from_literal(defs[c_name])
        out.append(f"pub(crate) const {r_name}: f64 = {fmt_f64_const(bits)};")
        verify_items[f"{verify_prefix}:{c_name}"] = ("f64", bits)
    return out


def gen_exp_table(
    header_name: str, doc: str, prefix: str
) -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / header_name).read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    defs = parse_defines(clean)
    lines = header_banner([header_name], doc)
    lines.append("use super::TPi;")
    lines.append("")

    verify_items: dict[str, tuple[str, object]] = {}
    for k, v in defs.items():
        r_name = to_screaming_snake(k)
        if k in ("L", "LHALF"):
            lines.append(f"pub(crate) const {r_name}: i32 = {int(v, 0)};")
        elif k in ("INDEXMASK1", "INDEXMASK2"):
            lines.append(
                f"pub(crate) const {r_name}: usize = {fmt_u32(int(v, 0))};"
            )
        elif v.startswith("0x") and "." not in v and "p" not in v.lower():
            lines.append(
                f"pub(crate) const {r_name}: i32 = {fmt_u32(int(v, 0))};"
            )
        else:
            bits = f64_bits_from_literal(v)
            lines.append(
                f"pub(crate) const {r_name}: f64 = {fmt_f64_const(bits)};"
            )
            verify_items[f"{prefix}:{k}"] = ("f64", bits)

    for tbl_c, tbl_r in [
        ("twoPowerIndex1", "TWO_POWER_INDEX1"),
        ("twoPowerIndex2", "TWO_POWER_INDEX2"),
    ]:
        entries = find_initializer(clean, tbl_c)
        assert len(entries) == 64
        lines.append("")
        lines.append(f"pub(crate) const {tbl_r}: [TPi; 64] = [")
        for idx, item in enumerate(entries):
            assert isinstance(item, list) and len(item) == 3
            hi_b = f64_bits_from_literal(str(item[0]))
            mi_b = f64_bits_from_literal(str(item[1]))
            lo_b = f64_bits_from_literal(str(item[2]))
            lines.append(
                f"    TPi {{ hi: {fmt_f64_const(hi_b)}, "
                f"mi: {fmt_f64_const(mi_b)}, lo: {fmt_f64_const(lo_b)} }},"
            )
            verify_items[f"{prefix}:{tbl_c}[{idx}].hi"] = ("f64", hi_b)
            verify_items[f"{prefix}:{tbl_c}[{idx}].mi"] = ("f64", mi_b)
            verify_items[f"{prefix}:{tbl_c}[{idx}].lo"] = ("f64", lo_b)
        lines.append("];")

    return "\n".join(lines) + "\n", verify_items


def gen_log_like_table(
    header_name: str, doc: str, prefix: str, table_len: int
) -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / header_name).read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    defs = parse_defines(clean)
    lines = header_banner([header_name], doc)
    lines.append("use super::Rri;")
    lines.append("")

    verify_items: dict[str, tuple[str, object]] = {}
    for k, v in defs.items():
        if "[" in v:
            continue
        r_name = to_screaming_snake(k)
        if k in ("L", "MAXINDEX"):
            lines.append(f"pub(crate) const {r_name}: i32 = {int(v, 0)};")
        elif k == "INDEXMASK":
            lines.append(f"pub(crate) const {r_name}: i32 = {int(v, 0)};")
        else:
            bits = f64_bits_from_literal(v)
            lines.append(
                f"pub(crate) const {r_name}: f64 = {fmt_f64_const(bits)};"
            )
            verify_items[f"{prefix}:{k}"] = ("f64", bits)

    entries = find_initializer(clean, "argredtable")
    assert len(entries) == table_len
    lines.append("")
    lines.append(f"pub(crate) const ARGREDTABLE: [Rri; {table_len}] = [")
    for idx, item in enumerate(entries):
        assert isinstance(item, list) and len(item) == 4
        ri_b = f32_bits_from_double_literal(str(item[0]))
        lh_b = f64_bits_from_literal(str(item[1]))
        lm_b = f64_bits_from_literal(str(item[2]))
        ll_b = f64_bits_from_literal(str(item[3]))
        lines.append(
            f"    Rri {{ ri: {fmt_f32_const(ri_b)}, "
            f"logih: {fmt_f64_const(lh_b)}, "
            f"logim: {fmt_f64_const(lm_b)}, "
            f"logil: {fmt_f64_const(ll_b)} }},"
        )
        verify_items[f"{prefix}:argredtable[{idx}].ri"] = ("f32", ri_b)
        verify_items[f"{prefix}:argredtable[{idx}].logih"] = ("f64", lh_b)
        verify_items[f"{prefix}:argredtable[{idx}].logim"] = ("f64", lm_b)
        verify_items[f"{prefix}:argredtable[{idx}].logil"] = ("f64", ll_b)
    lines.append("];")
    return "\n".join(lines) + "\n", verify_items


def gen_pow_table() -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / "pow.h").read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    defs = parse_defines(clean)
    lines = header_banner(
        ["pow.h"], "Lookup tables and constants for `pow_rn`."
    )
    lines.append("use super::{Rri, TPi, TPi1};")
    lines.append("")

    verify_items: dict[str, tuple[str, object]] = {}
    for k, v in defs.items():
        if "[" in v:
            continue
        r_name = to_screaming_snake(k)
        if k in ("L", "MAXINDEX", "INDEXMASK"):
            lines.append(f"pub(crate) const {r_name}: i32 = {int(v, 0)};")
        elif k in ("INDEXMASK1", "INDEXMASK2"):
            lines.append(
                f"pub(crate) const {r_name}: usize = {fmt_u32(int(v, 0))};"
            )
        else:
            bits = f64_bits_from_literal(v)
            lines.append(
                f"pub(crate) const {r_name}: f64 = {fmt_f64_const(bits)};"
            )
            verify_items[f"pow.h:{k}"] = ("f64", bits)

    entries = find_initializer(clean, "argredtable")
    assert len(entries) == 256
    lines.append("")
    lines.append("pub(crate) const ARGREDTABLE: [Rri; 256] = [")
    for idx, item in enumerate(entries):
        assert isinstance(item, list) and len(item) == 4
        ri_b = f32_bits_from_double_literal(str(item[0]))
        lh_b = f64_bits_from_literal(str(item[1]))
        lm_b = f64_bits_from_literal(str(item[2]))
        ll_b = f64_bits_from_literal(str(item[3]))
        lines.append(
            f"    Rri {{ ri: {fmt_f32_const(ri_b)}, "
            f"logih: {fmt_f64_const(lh_b)}, "
            f"logim: {fmt_f64_const(lm_b)}, "
            f"logil: {fmt_f64_const(ll_b)} }},"
        )
        verify_items[f"pow.h:argredtable[{idx}].ri"] = ("f32", ri_b)
        verify_items[f"pow.h:argredtable[{idx}].logih"] = ("f64", lh_b)
    lines.append("];")

    t1 = find_initializer(clean, "twoPowerIndex1")
    assert len(t1) == 32
    lines.append("")
    lines.append("pub(crate) const TWO_POWER_INDEX1: [TPi1; 32] = [")
    for idx, item in enumerate(t1):
        assert isinstance(item, list) and len(item) == 4
        hm1 = f64_bits_from_literal(str(item[0]))
        hi_b = f64_bits_from_literal(str(item[1]))
        mi_b = f64_bits_from_literal(str(item[2]))
        lo_b = f64_bits_from_literal(str(item[3]))
        lines.append(
            f"    TPi1 {{ hi_m1: {fmt_f64_const(hm1)}, "
            f"hi: {fmt_f64_const(hi_b)}, "
            f"mi: {fmt_f64_const(mi_b)}, "
            f"lo: {fmt_f64_const(lo_b)} }},"
        )
        verify_items[f"pow.h:twoPowerIndex1[{idx}].hi"] = ("f64", hi_b)
    lines.append("];")

    t2 = find_initializer(clean, "twoPowerIndex2")
    assert len(t2) == 256
    lines.append("")
    lines.append("pub(crate) const TWO_POWER_INDEX2: [TPi; 256] = [")
    for idx, item in enumerate(t2):
        assert isinstance(item, list) and len(item) == 3
        hi_b = f64_bits_from_literal(str(item[0]))
        mi_b = f64_bits_from_literal(str(item[1]))
        lo_b = f64_bits_from_literal(str(item[2]))
        lines.append(
            f"    TPi {{ hi: {fmt_f64_const(hi_b)}, "
            f"mi: {fmt_f64_const(mi_b)}, lo: {fmt_f64_const(lo_b)} }},"
        )
        verify_items[f"pow.h:twoPowerIndex2[{idx}].hi"] = ("f64", hi_b)
    lines.append("];")
    return "\n".join(lines) + "\n", verify_items


def gen_trig_table() -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / "trigo_fast.h").read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    defs = parse_defines(clean)
    lines = header_banner(
        ["trigo_fast.h"],
        "Lookup tables and constants for fast trigonometric phase.",
    )
    lines.append("use crate::crlibm::scs::Scs;")
    lines.append("")

    verify_items: dict[str, tuple[str, object]] = {}
    for k, v in defs.items():
        if v.startswith("("):
            continue
        r_name = to_screaming_snake(k)
        if v.startswith("0x") and "." not in v and "p" not in v.lower():
            lines.append(
                f"pub(crate) const {r_name}: i32 = {fmt_u32(int(v, 0))};"
            )
        else:
            bits = f64_bits_from_literal(v)
            lines.append(
                f"pub(crate) const {r_name}: f64 = {fmt_f64_const(bits)};"
            )
            verify_items[f"trigo_fast.h:{k}"] = ("f64", bits)

    digits = [
        int(str(x), 0) for x in find_initializer(clean, "digits_256_over_pi")
    ]
    lines.append("")
    lines.append(
        f"pub(crate) const DIGITS_256_OVER_PI: [i32; {len(digits)}] = ["
    )
    for i in range(0, len(digits), 4):
        chunk = ", ".join(fmt_u32(v) for v in digits[i : i + 4])
        lines.append(f"    {chunk},")
    lines.append("];")

    words, exc_bits, idx, sgn = unwrap_scs_item(
        find_initializer(clean, "Pio256")
    )
    lines.append("")
    pio256_val = fmt_scs_const(words, exc_bits, idx, sgn)
    lines.append(f"pub(crate) const PIO256: Scs = {pio256_val};")
    verify_items["trigo_fast.h:Pio256"] = ("scs", (words, exc_bits, idx, sgn))

    lines.append("")
    for name in [
        "s3",
        "s5",
        "s7",
        "c2",
        "c4",
        "c6",
        "t3h",
        "t3l",
        "t5",
        "t7",
        "t9",
        "t11",
    ]:
        bits = parse_scalar_db(clean, raw, name)
        lines.append(
            f"pub(crate) const {name.upper()}: f64 = {fmt_f64_const(bits)};"
        )
        verify_items[f"trigo_fast.h:{name}"] = ("f64", bits)

    sc_raw = find_initializer(clean, "sincosTable")
    sc_bits = [unwrap_db_item(item, big_endian=False) for item in sc_raw]
    assert len(sc_bits) == 260
    verify_big_vs_little(raw, "sincosTable", sc_bits)
    lines.append("")
    lines.append("pub(crate) const SINCOS_TABLE: [f64; 260] = [")
    for i, b in enumerate(sc_bits):
        lines.append(f"    {fmt_f64_const(b)},")
        verify_items[f"trigo_fast.h:sincosTable[{i}]"] = ("f64", b)
    lines.append("];")
    return "\n".join(lines) + "\n", verify_items


def gen_trig_acc_table() -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / "trigo_accurate.h").read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    defs = parse_defines(clean)
    lines = header_banner(
        ["trigo_accurate.h"],
        "SCS polynomials for accurate trigonometric evaluation.",
    )
    lines.append("use crate::crlibm::scs::Scs;")
    lines.append("")

    for k in ["DEGREE_SIN_SCS", "DEGREE_COS_SCS", "DEGREE_TAN_SCS"]:
        lines.append(f"pub(crate) const {k}: usize = {int(defs[k], 0)};")

    verify_items: dict[str, tuple[str, object]] = {}
    for c_name, r_name, expected_len in [
        ("sin_scs_poly", "SIN_SCS_POLY", 13),
        ("cos_scs_poly", "COS_SCS_POLY", 14),
        ("tan_scs_poly", "TAN_SCS_POLY", 35),
    ]:
        entries = find_initializer(clean, c_name)
        assert len(entries) == expected_len
        lines.append("")
        lines.append(f"pub(crate) const {r_name}: [Scs; {expected_len}] = [")
        for idx, item in enumerate(entries):
            words, exc_bits, e_idx, sgn = unwrap_scs_item(item)
            lines.append(f"    {fmt_scs_const(words, exc_bits, e_idx, sgn)},")
            verify_items[f"trigo_accurate.h:{c_name}[{idx}]"] = (
                "scs",
                (words, exc_bits, e_idx, sgn),
            )
        lines.append("];")
    return "\n".join(lines) + "\n", verify_items


def gen_trigpi_table() -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / "trigpi.h").read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    defs = parse_defines(clean)
    lines = header_banner(
        ["trigpi.h", "trigpi.c"],
        "Lookup tables and constants for `sinpi_rz`, `cospi_rz`, `tanpi_rz`.",
    )
    lines.append("use super::TrigPiEntry;")
    lines.append("use crate::crlibm::scs::Scs;")
    lines.append("")

    verify_items: dict[str, tuple[str, object]] = {}
    for k, v in defs.items():
        if v.startswith("("):
            continue
        r_name = to_screaming_snake(k)
        bits = f64_bits_from_literal(v)
        lines.append(f"pub(crate) const {r_name}: f64 = {fmt_f64_const(bits)};")
        verify_items[f"trigpi.h:{k}"] = ("f64", bits)

    c_raw = (CSRC_DIR / "trigpi.c").read_text(encoding="latin-1")
    c_defs = parse_defines(strip_comments(c_raw))
    lines.append("")
    for k, v in c_defs.items():
        if not re.match(r"^(sin|cos)pi(acc|quick)_coeff_", k):
            continue
        r_name = k.upper()
        bits = f64_bits_from_literal(v)
        lines.append(f"pub(crate) const {r_name}: f64 = {fmt_f64_const(bits)};")
        verify_items[f"trigpi.c:{k}"] = ("f64", bits)

    words, exc_bits, idx, sgn = unwrap_scs_item(
        find_initializer(clean, "PiSCS")
    )
    lines.append("")
    pi_scs_val = fmt_scs_const(words, exc_bits, idx, sgn)
    lines.append(f"pub(crate) const PI_SCS: Scs = {pi_scs_val};")
    verify_items["trigpi.h:PiSCS"] = ("scs", (words, exc_bits, idx, sgn))

    entries = find_initializer(clean, "sincosTable")
    assert len(entries) == 64
    lines.append("")
    lines.append("pub(crate) const SINCOS_TABLE: [TrigPiEntry; 64] = [")
    for idx_e, item in enumerate(entries):
        assert isinstance(item, list) and len(item) == 6
        vals = [f64_bits_from_literal(str(x)) for x in item]
        sh, ch, sm, cm, sl, cl = vals
        lines.append(
            f"    TrigPiEntry {{ "
            f"sh: {fmt_f64_const(sh)}, ch: {fmt_f64_const(ch)}, "
            f"sm: {fmt_f64_const(sm)}, cm: {fmt_f64_const(cm)}, "
            f"sl: {fmt_f64_const(sl)}, cl: {fmt_f64_const(cl)} }},"
        )
        verify_items[f"trigpi.h:sincosTable[{idx_e}].sh"] = ("f64", sh)
        verify_items[f"trigpi.h:sincosTable[{idx_e}].ch"] = ("f64", ch)
    lines.append("];")
    return "\n".join(lines) + "\n", verify_items


def gen_asincos_table() -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / "asincos.h").read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    defs = parse_defines(clean)
    lines = header_banner(
        ["asincos.h"],
        (
            "Lookup tables and polynomial coefficients for `asin`, `acos`, "
            "`asinpi`, `acospi`."
        ),
    )
    lines.append("")

    verify_items: dict[str, tuple[str, object]] = {}
    for k, v in defs.items():
        if "[" in v:
            continue
        r_name = to_screaming_snake(k)
        if v.startswith("0x") and "." not in v and "p" not in v.lower():
            val = int(v, 0)
            lines.append(f"pub(crate) const {r_name}: u32 = {fmt_u32(val)};")
        else:
            bits = f64_bits_from_literal(v)
            lines.append(
                f"pub(crate) const {r_name}: f64 = {fmt_f64_const(bits)};"
            )
            verify_items[f"asincos.h:{k}"] = ("f64", bits)

    for c_name, r_name, expected_len in [
        ("asinPolyQuickMiddleTbl", "ASIN_POLY_QUICK_MIDDLE_TBL", 128),
        ("asinPolyAccuMiddleTbl", "ASIN_POLY_ACCU_MIDDLE_TBL", 258),
    ]:
        entries = find_initializer(clean, c_name)
        assert len(entries) <= expected_len
        padded = [str(item) for item in entries] + ["0.0"] * (
            expected_len - len(entries)
        )
        lines.append("")
        lines.append(f"pub(crate) const {r_name}: [f64; {expected_len}] = [")
        for idx, item_str in enumerate(padded):
            bits = f64_bits_from_literal(item_str)
            lines.append(f"    {fmt_f64_const(bits)},")
            verify_items[f"asincos.h:{c_name}[{idx}]"] = ("f64", bits)
        lines.append("];")
    return "\n".join(lines) + "\n", verify_items


def gen_atan_table() -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / "atan_fast.h").read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    defs = parse_defines(clean)
    lines = header_banner(
        ["atan_fast.h"],
        "Lookup tables and constants for fast `atan` / `atanpi` evaluation.",
    )
    lines.append("")

    verify_items: dict[str, tuple[str, object]] = {}
    for name in ["HALFPI", "HALFPI_TO_PLUS_INFINITY"]:
        bits = parse_scalar_db(clean, raw, name)
        lines.append(f"pub(crate) const {name}: f64 = {fmt_f64_const(bits)};")
        verify_items[f"atan_fast.h:{name}"] = ("f64", bits)

    for k in ["MIN_REDUCTION_NEEDED", "INVPIH", "INVPIL"]:
        bits = f64_bits_from_literal(defs[k])
        lines.append(f"pub(crate) const {k}: f64 = {fmt_f64_const(bits)};")
        verify_items[f"atan_fast.h:{k}"] = ("f64", bits)

    for k in [
        "nb_of_ai",
        "nb_of_bi",
        "DEGREE",
        "A",
        "B",
        "ATAN_BHI",
        "ATAN_BLO",
    ]:
        name_s = to_screaming_snake(k)
        lines.append(f"pub(crate) const {name_s}: usize = {int(defs[k], 0)};")

    for c_name, r_name in [
        ("rncst", "RNCST"),
        ("epsilon", "EPSILON"),
        ("coef_poly", "COEF_POLY"),
    ]:
        entries = find_initializer(clean, c_name)
        assert len(entries) == 4
        lines.append("")
        lines.append(f"pub(crate) const {r_name}: [f64; 4] = [")
        for idx, item in enumerate(entries):
            bits = f64_bits_from_literal(str(item))
            lines.append(f"    {fmt_f64_const(bits)},")
            verify_items[f"atan_fast.h:{c_name}[{idx}]"] = ("f64", bits)
        lines.append("];")

    tbl_raw = find_initializer(clean, "arctan_table")
    assert len(tbl_raw) == 62
    flat_le: list[int] = []
    rows: list[list[int]] = []
    for row in tbl_raw:
        assert isinstance(row, list) and len(row) == 4
        row_bits = [unwrap_db_item(cell, big_endian=False) for cell in row]
        rows.append(row_bits)
        flat_le.extend(row_bits)
    verify_big_vs_little(raw, "arctan_table", flat_le)

    lines.append("")
    lines.append("pub(crate) const ARCTAN_TABLE: [[f64; 4]; 62] = [")
    for r_idx, row_bits in enumerate(rows):
        lines.append("    [")
        for c_idx, b in enumerate(row_bits):
            lines.append(f"        {fmt_f64_const(b)},")
            verify_items[f"atan_fast.h:arctan_table[{r_idx}][{c_idx}]"] = (
                "f64",
                b,
            )
        lines.append("    ],")
    lines.append("];")
    return "\n".join(lines) + "\n", verify_items


def gen_atan_acc_table() -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / "atan_accurate.h").read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    lines = header_banner(
        ["atan_accurate.h"],
        (
            "SCS constants and low correction terms for accurate `atan` / "
            "`atanpi`."
        ),
    )
    lines.append("use crate::crlibm::scs::Scs;")
    lines.append("")

    verify_items: dict[str, tuple[str, object]] = {}
    cpoly = find_initializer(clean, "constant_poly")
    assert len(cpoly) == 10
    lines.append("pub(crate) const CONSTANT_POLY: [Scs; 10] = [")
    for idx, item in enumerate(cpoly):
        words, exc_bits, e_idx, sgn = unwrap_scs_item(item)
        lines.append(f"    {fmt_scs_const(words, exc_bits, e_idx, sgn)},")
        verify_items[f"atan_accurate.h:constant_poly[{idx}]"] = (
            "scs",
            (words, exc_bits, e_idx, sgn),
        )
    lines.append("];")

    words, exc_bits, e_idx, sgn = unwrap_scs_item(
        find_initializer(clean, "InvPiSCS")
    )
    lines.append("")
    inv_pi_val = fmt_scs_const(words, exc_bits, e_idx, sgn)
    lines.append(f"pub(crate) const INV_PI_SCS: Scs = {inv_pi_val};")
    verify_items["atan_accurate.h:InvPiSCS"] = (
        "scs",
        (words, exc_bits, e_idx, sgn),
    )

    blolo_raw = find_initializer(clean, "atan_blolo")
    assert len(blolo_raw) == 62
    blolo_bits = [unwrap_db_item(item, big_endian=False) for item in blolo_raw]
    verify_big_vs_little(raw, "atan_blolo", blolo_bits)
    lines.append("")
    lines.append("pub(crate) const ATAN_BLOLO: [f64; 62] = [")
    for idx, b in enumerate(blolo_bits):
        lines.append(f"    {fmt_f64_const(b)},")
        verify_items[f"atan_accurate.h:atan_blolo[{idx}]"] = ("f64", b)
    lines.append("];")
    return "\n".join(lines) + "\n", verify_items


def gen_csh_table() -> tuple[str, dict[str, tuple[str, object]]]:
    raw = (CSRC_DIR / "csh_fast.h").read_text(encoding="latin-1")
    clean = strip_comments(preprocess_endian(raw, big_endian=False))
    lines = header_banner(
        ["csh_fast.h"], "Lookup tables and constants for `cosh` and `sinh`."
    )
    lines.append("")

    verify_items: dict[str, tuple[str, object]] = {}
    for c_name, r_name in [
        ("maxepsilon_csh", "MAXEPSILON_CSH"),
        ("round_cst_csh", "ROUND_CST_CSH"),
    ]:
        m = re.search(rf"\b{c_name}\s*=\s*([^;]+);", clean)
        assert m, f"Missing {c_name}"
        bits = f64_bits_from_literal(m.group(1))
        lines.append(f"pub(crate) const {r_name}: f64 = {fmt_f64_const(bits)};")
        verify_items[f"csh_fast.h:{c_name}"] = ("f64", bits)

    m_bias = re.search(r"\bbias\s*=\s*([^;]+);", clean)
    assert m_bias
    lines.append(
        f"pub(crate) const BIAS: i32 = {int(m_bias.group(1).strip(), 0)};"
    )

    for c_name in [
        "inv_ln_2",
        "ln2_hi",
        "ln2_lo",
        "two_43_44",
        "two_minus_30",
        "max_input_csh",
        "c0",
        "c2",
        "c4",
        "c6",
        "c8",
        "s1",
        "s3",
        "s5",
        "s7",
    ]:
        bits = parse_scalar_db(clean, raw, c_name)
        lines.append(
            f"pub(crate) const {c_name.upper()}: f64 = {fmt_f64_const(bits)};"
        )
        verify_items[f"csh_fast.h:{c_name}"] = ("f64", bits)

    tbl_raw = find_initializer(clean, "cosh_sinh_table")
    assert len(tbl_raw) == 179
    flat_le: list[int] = []
    rows: list[list[int]] = []
    for row in tbl_raw:
        assert isinstance(row, list) and len(row) == 4
        row_bits = [unwrap_db_item(cell, big_endian=False) for cell in row]
        rows.append(row_bits)
        flat_le.extend(row_bits)
    verify_big_vs_little(raw, "cosh_sinh_table", flat_le)

    lines.append("")
    lines.append("pub(crate) const COSH_SINH_TABLE: [[f64; 4]; 179] = [")
    for r_idx, row_bits in enumerate(rows):
        lines.append("    [")
        for c_idx, b in enumerate(row_bits):
            lines.append(f"        {fmt_f64_const(b)},")
            verify_items[f"csh_fast.h:cosh_sinh_table[{r_idx}][{c_idx}]"] = (
                "f64",
                b,
            )
        lines.append("    ],")
    lines.append("];")
    return "\n".join(lines) + "\n", verify_items


def gen_mod_rs() -> str:
    lines = header_banner(
        ["*.h", "crlibm_private.c", "scs_lib/scs_private.c"],
        "Generated lookup tables and shared record types for `crlibm`.",
    )
    lines.extend(
        [
            "#![allow(dead_code)]",
            "",
            "pub(crate) mod asincos;",
            "pub(crate) mod atan;",
            "pub(crate) mod atan_acc;",
            "pub(crate) mod csh;",
            "pub(crate) mod exp;",
            "pub(crate) mod expm1;",
            "pub(crate) mod log;",
            "pub(crate) mod log1p;",
            "pub(crate) mod pow;",
            "pub(crate) mod rem_pio2;",
            "pub(crate) mod scs;",
            "pub(crate) mod trig;",
            "pub(crate) mod trig_acc;",
            "pub(crate) mod trigpi;",
            "",
            "/// Triple-double table entry (`tPi_t` / `tPi2_t`).",
            "#[derive(Clone, Copy, Debug)]",
            "pub(crate) struct TPi {",
            "    pub hi: f64,",
            "    pub mi: f64,",
            "    pub lo: f64,",
            "}",
            "",
            "/// Quad-component power-of-two entry (`tPi1_t`).",
            "#[derive(Clone, Copy, Debug)]",
            "pub(crate) struct TPi1 {",
            "    pub hi_m1: f64,",
            "    pub hi: f64,",
            "    pub mi: f64,",
            "    pub lo: f64,",
            "}",
            "",
            "/// Argument-reduction table entry (`rri`) for log/log1p/pow.",
            "#[derive(Clone, Copy, Debug)]",
            "pub(crate) struct Rri {",
            "    pub ri: f32,",
            "    pub logih: f64,",
            "    pub logim: f64,",
            "    pub logil: f64,",
            "}",
            "",
            (
                "/// Triple-double sine/cosine table entry "
                "(`tPi_t` in `trigpi.h`)."
            ),
            "#[derive(Clone, Copy, Debug)]",
            "pub(crate) struct TrigPiEntry {",
            "    pub sh: f64,",
            "    pub ch: f64,",
            "    pub sm: f64,",
            "    pub cm: f64,",
            "    pub sl: f64,",
            "    pub cl: f64,",
            "}",
        ]
    )
    return "\n".join(lines) + "\n"


def format_rust_source(text: str) -> str:
    rustfmt = shutil.which("rustfmt")
    if not rustfmt:
        return text
    res = subprocess.run(
        [rustfmt, "--edition", "2021", "--config", "max_width=80"],
        input=text,
        text=True,
        capture_output=True,
        check=True,
    )
    return res.stdout


def build_all() -> tuple[dict[str, str], dict[str, tuple[str, object]]]:
    files: dict[str, str] = {}
    verify_items: dict[str, tuple[str, object]] = {}

    generators = [
        ("scs.rs", gen_scs_table()),
        ("rem_pio2.rs", gen_rem_pio2_table()),
        (
            "exp.rs",
            gen_exp_table(
                "exp-td.h",
                "Lookup tables and constants for `exp_rn` and `exp_rd`.",
                "exp-td.h",
            ),
        ),
        (
            "expm1.rs",
            gen_exp_table(
                "expm1.h",
                "Lookup tables and constants for `expm1_rz`.",
                "expm1.h",
            ),
        ),
        (
            "log.rs",
            gen_log_like_table(
                "log.h",
                "Lookup tables and constants for `log`, `log10`, and `log2`.",
                "log.h",
                256,
            ),
        ),
        (
            "log1p.rs",
            gen_log_like_table(
                "log-td.h",
                "Lookup tables and constants for `log1p_rz`.",
                "log-td.h",
                128,
            ),
        ),
        ("pow.rs", gen_pow_table()),
        ("trig.rs", gen_trig_table()),
        ("trig_acc.rs", gen_trig_acc_table()),
        ("trigpi.rs", gen_trigpi_table()),
        ("asincos.rs", gen_asincos_table()),
        ("atan.rs", gen_atan_table()),
        ("atan_acc.rs", gen_atan_acc_table()),
        ("csh.rs", gen_csh_table()),
    ]

    files["mod.rs"] = format_rust_source(gen_mod_rs())
    for fname, (src, items) in generators:
        files[fname] = format_rust_source(src)
        verify_items.update(items)
    return files, verify_items


def verify_against_c(verify_items: dict[str, tuple[str, object]]) -> None:
    """Compile C probe vs `csrc/*.h` and verify exact bit equality."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("No C compiler found for --verify-c")

    # Group checks by header include set so macros don't collide.
    c_program = r"""
#include "crlibm_config.h"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "crlibm.h"
#include "crlibm_private.h"
#include "scs_lib/scs.h"
#include "scs_lib/scs_private.h"

static uint64_t d2u(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static void print_scs(const char *tag, const scs *s) {
    printf(
        "%s scs %08x %08x %08x %08x %08x %08x %08x %08x %016llx %d %d\n",
        tag,
        (unsigned)s->h_word[0], (unsigned)s->h_word[1],
        (unsigned)s->h_word[2], (unsigned)s->h_word[3],
        (unsigned)s->h_word[4], (unsigned)s->h_word[5],
        (unsigned)s->h_word[6], (unsigned)s->h_word[7],
        (unsigned long long)d2u(s->exception.d), s->index, s->sign);
}
"""
    groups: list[tuple[str, list[str], list[str]]] = [
        ("exp", ["exp-td.h"], ["exp-td.h:"]),
        ("expm1", ["expm1.h"], ["expm1.h:"]),
        ("log", ["log.h"], ["log.h:"]),
        ("logtd", ["log-td.h"], ["log-td.h:"]),
        ("pow", ["pow.h"], ["pow.h:"]),
        (
            "trig",
            ["trigo_fast.h", "trigo_accurate.h"],
            ["trigo_fast.h:", "trigo_accurate.h:"],
        ),
        ("trigpi", ["trigpi.h"], ["trigpi.h:", "trigpi.c:"]),
        ("rem_pio2", ["rem_pio2_accurate.h"], ["rem_pio2_accurate.h:"]),
        ("asincos", ["asincos.h"], ["asincos.h:"]),
        (
            "atan",
            ["atan_fast.h", "atan_accurate.h"],
            ["atan_fast.h:", "atan_accurate.h:"],
        ),
        ("csh", ["csh_fast.h"], ["csh_fast.h:"]),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        checked = 0
        for gname, headers, prefixes in groups:
            g_items = {
                k: v
                for k, v in verify_items.items()
                if any(k.startswith(p) for p in prefixes)
            }
            inc = "\n".join(f'#include "{h}"' for h in headers)
            extra_defs = ""
            if gname == "trigpi":
                c_trigpi = (CSRC_DIR / "trigpi.c").read_text(encoding="latin-1")
                extra_defs = "\n".join(
                    line
                    for line in c_trigpi.splitlines()
                    if re.match(
                        r"^#define\s+(?:sin|cos)pi(?:acc|quick)_coeff_",
                        line.strip(),
                    )
                )
            body = [c_program, inc, extra_defs, "int main(void) {"]
            for key, (kind, _) in g_items.items():
                expr = key.split(":", 1)[1]
                # `db_number` scalar/array names use `.d`
                db_names_by_group = {
                    "atan": ("HALFPI", "HALFPI_TO_PLUS_INFINITY"),
                    "trig": (
                        "s3",
                        "s5",
                        "s7",
                        "c2",
                        "c4",
                        "c6",
                        "t3h",
                        "t3l",
                        "t5",
                        "t7",
                        "t9",
                        "t11",
                    ),
                    "csh": (
                        "inv_ln_2",
                        "ln2_hi",
                        "ln2_lo",
                        "two_43_44",
                        "two_minus_30",
                        "max_input_csh",
                        "c0",
                        "c2",
                        "c4",
                        "c6",
                        "c8",
                        "s1",
                        "s3",
                        "s5",
                        "s7",
                    ),
                }
                is_db = (
                    expr in db_names_by_group.get(gname, ())
                    or expr.startswith("atan_blolo[")
                    or expr.startswith("arctan_table[")
                    or expr.startswith("cosh_sinh_table[")
                    or (expr.startswith("sincosTable[") and gname == "trig")
                )
                c_expr = f"({expr}).d" if is_db else expr
                if kind == "f64":
                    body.append(
                        f'    printf("%s f64 %016llx\\n", "{key}", '
                        f"(unsigned long long)d2u((double)({c_expr})));"
                    )
                elif kind == "f32":
                    body.append(
                        f'    printf("%s f32 %08x\\n", "{key}", '
                        f"(unsigned)f2u((float)({c_expr})));"
                    )
                elif kind == "scs":
                    if "[" in c_expr:
                        body.append(f'    print_scs("{key}", &({c_expr}));')
                    else:
                        body.append(f'    print_scs("{key}", &{c_expr});')
            body.append("    return 0;\n}")
            src_path = tmp / f"{gname}.c"
            exe_path = tmp / f"{gname}"
            src_path.write_text("\n".join(body), encoding="utf-8")
            subprocess.run(
                [
                    cc,
                    "-O2",
                    f"-I{CSRC_DIR}",
                    f"-I{CSRC_DIR / '..' / 'config' / 'x86_64'}",
                    str(src_path),
                    "-o",
                    str(exe_path),
                ],
                check=True,
            )
            out = subprocess.check_output([str(exe_path)], text=True)
            for line in out.splitlines():
                parts = line.split()
                k = parts[0]
                kind = parts[1]
                expected_kind, expected_val = verify_items[k]
                assert kind == expected_kind
                if kind == "f64":
                    c_bits = int(parts[2], 16)
                    if c_bits != expected_val:
                        raise AssertionError(
                            f"Mismatch for {k}: "
                            f"python={expected_val:#018x}, c={c_bits:#018x}"
                        )
                elif kind == "f32":
                    c_bits = int(parts[2], 16)
                    if c_bits != expected_val:
                        raise AssertionError(
                            f"Mismatch for {k}: "
                            f"python={expected_val:#010x}, c={c_bits:#010x}"
                        )
                elif kind == "scs":
                    c_words = [int(w, 16) for w in parts[2:10]]
                    c_exc = int(parts[10], 16)
                    c_idx = int(parts[11])
                    c_sgn = int(parts[12])
                    got = (c_words, c_exc, c_idx, c_sgn)
                    if got != expected_val:
                        raise AssertionError(
                            f"Mismatch for {k}: python={expected_val}, c={got}"
                        )
                checked += 1
        print(
            "C header bit-exact verification PASSED for "
            f"{checked} constants/entries."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated files match disk without writing.",
    )
    parser.add_argument(
        "--verify-c",
        action="store_true",
        help="Compile C checks vs headers to assert 0-bit parity.",
    )
    args = parser.parse_args()

    files, verify_items = build_all()
    if args.verify_c:
        verify_against_c(verify_items)

    if args.check:
        mismatches = []
        for fname, content in files.items():
            target = TABLES_DIR / fname
            if (
                not target.exists()
                or target.read_text(encoding="utf-8") != content
            ):
                mismatches.append(fname)
        if mismatches:
            print(
                f"Table mismatch vs {TABLES_DIR}: {mismatches}", file=sys.stderr
            )
            return 1
        print(f"All {len(files)} generated table files match {TABLES_DIR}.")
        return 0

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for fname, content in files.items():
        (TABLES_DIR / fname).write_text(content, encoding="utf-8")
    print(f"Wrote {len(files)} table files into {TABLES_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
