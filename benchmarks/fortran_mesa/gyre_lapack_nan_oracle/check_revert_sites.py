#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify single-site revert mutations for routed GYRE LAPACK/BLAS routines."""

from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

VALID_STATUSES = (
    "pinned",
    "unobservable",
    "no_witness_found",
)

GYRE_LAPACK = "crates/spyres-gyre/src/lapack"
MTX_LAPACK = "crates/spyres-mtx/src/lapack"

T_DZNRM2 = "lapack_nan_oracle::dznrm2_nan_payload_rows_match_reference_bits"
T_ZSCAL = "lapack_nan_oracle::zscal_nan_payload_rows_match_reference_bits"
T_ZLASSQ = "lapack_nan_oracle::zlassq_nan_payload_rows_match_reference_bits"
T_ZLARFG = "lapack_nan_oracle::zlarfg_nan_payload_rows_match_reference_bits"
T_ZROT = "lapack_nan_oracle::zrot_nan_payload_rows_match_reference_bits"
T_ZLAQR1 = "lapack_nan_oracle::zlaqr1_nan_payload_rows_match_reference_bits"
T_ZLAQR0 = "lapack_nan_oracle::zlaqr0_nan_payload_rows_match_reference_bits"
T_ZBDSQR = "lapack_nan_oracle::zbdsqr_nan_payload_rows_match_reference_bits"
T_DLADIV = "lapack_nan_oracle::dladiv_nan_payload_rows_match_reference_bits"
T_ZGEMM = "lapack_nan_oracle::zgemm_nan_payload_rows_match_reference_bits"
T_ZGEMV = "lapack_nan_oracle::zgemv_nan_payload_rows_match_reference_bits"
T_ZGERC = "lapack_nan_oracle::zgerc_nan_payload_rows_match_reference_bits"
T_ZLAHQR = "lapack_nan_oracle::zlahqr_nan_payload_rows_match_reference_bits"
T_ZLAQR3 = "lapack_nan_oracle::zlaqr3_nan_payload_rows_match_reference_bits"
T_ZLAQR5 = "lapack_nan_oracle::zlaqr5_nan_payload_rows_match_reference_bits"
T_ZLAQR0G = "lapack_nan_oracle::zlaqr0g_nan_payload_rows_match_reference_bits"
T_ZDROT = "lapack_nan_oracle::zdrot_nan_payload_rows_match_reference_bits"
T_ZLASR = "lapack_nan_oracle::zlasr_nan_payload_rows_match_reference_bits"
T_ZDSCAL = "lapack_nan_oracle::zdscal_nan_payload_rows_match_reference_bits"
T_ZDOTC = "lapack_nan_oracle::zdotc_nan_payload_rows_match_reference_bits"
T_ZDOTU = "lapack_nan_oracle::zdotu_nan_payload_rows_match_reference_bits"
T_ZAXPY = "lapack_nan_oracle::zaxpy_nan_payload_rows_match_reference_bits"
T_ZTRSV = "lapack_nan_oracle::ztrsv_nan_payload_rows_match_reference_bits"
T_ZLATRS = "lapack_nan_oracle::zlatrs_nan_payload_rows_match_reference_bits"
T_ZGEBAK = "lapack_nan_oracle::zgebak_nan_payload_rows_match_reference_bits"
T_ZTREVC3 = "lapack_nan_oracle::ztrevc3_nan_payload_rows_match_reference_bits"
T_ZGEEV = "lapack_nan_oracle::zgeev_inf_rows_match_reference_bits"

TARGETS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    # Existing #1980 / #1981 targets (order and keys preserved verbatim)
    (f"{GYRE_LAPACK}/zaux.rs", "zlassq", (T_ZLASSQ,)),
    (f"{GYRE_LAPACK}/zaux.rs", "zlarfg", (T_ZLARFG,)),
    (f"{GYRE_LAPACK}/zblas.rs", "dznrm2", (T_DZNRM2,)),
    (f"{GYRE_LAPACK}/zblas.rs", "zscal", (T_ZSCAL,)),
    (f"{GYRE_LAPACK}/zeig.rs", "zrot_in", (T_ZROT,)),
    (f"{GYRE_LAPACK}/zeig.rs", "zlaqr1", (T_ZLAQR1,)),
    (f"{GYRE_LAPACK}/zeig.rs", "zlaqr0", (T_ZLAQR0,)),
    (f"{GYRE_LAPACK}/zsvd.rs", "zbdsqr_tol", (T_ZBDSQR,)),
    # Routines routed in #1981 (dladiv) and #1983
    (f"{MTX_LAPACK}/aux.rs", "dladiv2", (T_DLADIV,)),
    (f"{MTX_LAPACK}/aux.rs", "dladiv1", (T_DLADIV,)),
    (f"{MTX_LAPACK}/aux.rs", "dladiv", (T_DLADIV,)),
    (f"{GYRE_LAPACK}/zblas.rs", "zgemv", (T_ZGEMV,)),
    (f"{GYRE_LAPACK}/zblas.rs", "zgemm_add", (T_ZGEMM, T_ZGEMV, T_ZGERC)),
    (
        f"{GYRE_LAPACK}/zblas.rs",
        "zgemm_scalar_mul",
        (T_ZGEMM, T_ZGEMV, T_ZGERC),
    ),
    (
        f"{GYRE_LAPACK}/zblas.rs",
        "zgemm_scalar_mul_ydst",
        (T_ZGEMM, T_ZGEMV, T_ZGERC),
    ),
    (
        f"{GYRE_LAPACK}/zblas.rs",
        "zgemm_axpy_prod",
        (T_ZGEMM, T_ZGEMV, T_ZGERC),
    ),
    (f"{GYRE_LAPACK}/zblas.rs", "zgemm_beta_scale_alpha0", (T_ZGEMM,)),
    (f"{GYRE_LAPACK}/zblas.rs", "zgemm_beta_scale_axpy", (T_ZGEMM,)),
    (f"{GYRE_LAPACK}/zblas.rs", "zgemm_dot_an_or_tn", (T_ZGEMM, T_ZGEMV)),
    (f"{GYRE_LAPACK}/zblas.rs", "zgemm", (T_ZGEMM,)),
    (
        f"{GYRE_LAPACK}/zeig.rs",
        "cabs1_im_re",
        (T_ZLAHQR, T_ZLAQR3, T_ZLAQR5, T_ZLAQR0G),
    ),
    (f"{GYRE_LAPACK}/zeig.rs", "zlahqr", (T_ZLAHQR, T_ZLAQR0G)),
    (f"{GYRE_LAPACK}/zeig.rs", "ztrexc", (T_ZLAQR3, T_ZLAQR0G)),
    (f"{GYRE_LAPACK}/zeig.rs", "laqr5_vigilant", (T_ZLAQR5, T_ZLAQR0G)),
    (f"{GYRE_LAPACK}/zeig.rs", "zlaqr5", (T_ZLAQR5, T_ZLAQR0G)),
    (f"{GYRE_LAPACK}/zeig.rs", "zlaqr3", (T_ZLAQR3, T_ZLAQR0G)),
    # Routines routed in #1984
    (f"{GYRE_LAPACK}/zblas.rs", "zdrot_in", (T_ZDROT,)),
    (f"{GYRE_LAPACK}/zaux.rs", "zlasr", (T_ZLASR,)),
    (f"{GYRE_LAPACK}/zaux.rs", "zlasr_rot_pair", (T_ZLASR,)),
    (f"{GYRE_LAPACK}/zaux.rs", "sdk_mul_real_widened", (T_ZLASR,)),
    # Routines routed in #1988 (ZGEEV with infinite entries)
    (f"{GYRE_LAPACK}/zblas.rs", "zdscal", (T_ZDSCAL, T_ZGEEV)),
    (f"{GYRE_LAPACK}/zblas.rs", "zaxpy", (T_ZAXPY, T_ZLATRS)),
    (f"{GYRE_LAPACK}/zblas.rs", "zdotc", (T_ZDOTC, T_ZLATRS)),
    (f"{GYRE_LAPACK}/zblas.rs", "zdotu", (T_ZDOTU, T_ZLATRS)),
    (f"{GYRE_LAPACK}/zblas.rs", "ztrsv_div", (T_ZTRSV, T_ZLATRS)),
    (f"{GYRE_LAPACK}/zblas.rs", "ztrsv", (T_ZTRSV, T_ZLATRS)),
    (f"{GYRE_LAPACK}/zeig.rs", "zlatrs_csumj_term", (T_ZLATRS, T_ZTREVC3)),
    (f"{GYRE_LAPACK}/zeig.rs", "zlatrs", (T_ZLATRS, T_ZTREVC3)),
    (f"{GYRE_LAPACK}/zeig.rs", "zgebak", (T_ZGEBAK, T_ZGEEV)),
    (f"{GYRE_LAPACK}/zeig.rs", "ztrevc3", (T_ZTREVC3, T_ZGEEV)),
    (
        f"{GYRE_LAPACK}/zeig.rs",
        "normalize_c_eigenvectors",
        (T_ZGEEV,),
    ),
)

# `fmax` operand swaps are scanned only in these routed functions.
FMAX_FUNCS = frozenset({("aux.rs", "dladiv"), ("zeig.rs", "ztrevc3")})

# Non-order `ZtrsvDivOrder` fields (the conjugation is not an operand order).
ZTRSV_SEMANTIC_FIELDS = frozenset({"conj"})

ORDER_LITERAL_FUNCS = frozenset({"zlahqr", "zlaqr5", "zlaqr3"})

SDK_VEC_RT_PARAMS = ("t_re_dst", "t_im_dst", "im_t_im_first")

PROBE_MOD = """
pub mod mut_probe {
    use spyres_math::{
        f_add_mesa, f_div_mesa, f_max_mesa, f_min_mesa, f_mul_mesa, f_sub_mesa,
    };
    use std::sync::OnceLock;

    fn active() -> usize {
        static S: OnceLock<usize> = OnceLock::new();
        *S.get_or_init(|| {
            std::env::var("SPYRES_MUTATE_SITE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
        })
    }

    #[inline(never)]
    pub fn is_active(id: usize) -> bool {
        active() == id
    }

    #[inline(never)]
    pub fn flip_bool(id: usize, x: bool) -> bool {
        if active() == id { !x } else { x }
    }

    #[inline(never)]
    pub fn add(id: usize, dst: f64, src: f64) -> f64 {
        if active() == id {
            f_add_mesa(src, dst)
        } else {
            f_add_mesa(dst, src)
        }
    }

    #[inline(never)]
    pub fn add_or_drop_left(
        swap_id: usize,
        drop_id: usize,
        dst: f64,
        src: f64,
    ) -> f64 {
        let a = active();
        if a == swap_id {
            f_add_mesa(src, dst)
        } else if a == drop_id {
            src
        } else {
            f_add_mesa(dst, src)
        }
    }

    #[inline(never)]
    pub fn add_or_drop_r0(
        swap_id: usize,
        drop_id: usize,
        dst: f64,
        src: f64,
    ) -> f64 {
        let a = active();
        if a == swap_id {
            f_add_mesa(src, dst)
        } else if a == drop_id {
            dst
        } else {
            f_add_mesa(dst, src)
        }
    }

    #[inline(never)]
    pub fn sub_nan(id: usize, dst: f64, src: f64) -> f64 {
        if active() == id && dst.is_nan() && src.is_nan() {
            f_add_mesa(src, dst)
        } else {
            f_sub_mesa(dst, src)
        }
    }

    #[inline(never)]
    pub fn sub_nan_or_drop_r0(
        nan_id: usize,
        drop_id: usize,
        dst: f64,
        src: f64,
    ) -> f64 {
        let a = active();
        if a == nan_id && dst.is_nan() && src.is_nan() {
            f_add_mesa(src, dst)
        } else if a == drop_id {
            dst
        } else {
            f_sub_mesa(dst, src)
        }
    }

    #[inline(never)]
    pub fn div_nan(id: usize, dst: f64, src: f64) -> f64 {
        if active() == id && dst.is_nan() && src.is_nan() {
            f_add_mesa(src, dst)
        } else {
            f_div_mesa(dst, src)
        }
    }

    #[inline(never)]
    pub fn mul(id: usize, dst: f64, src: f64) -> f64 {
        if active() == id {
            f_mul_mesa(src, dst)
        } else {
            f_mul_mesa(dst, src)
        }
    }

    #[inline(never)]
    pub fn mul_abs(id: usize, dst: f64, src: f64) -> f64 {
        if active() == id {
            f_mul_mesa(dst.abs(), src.abs())
        } else {
            f_mul_mesa(dst, src)
        }
    }

    #[inline(never)]
    pub fn max(id: usize, dst: f64, src: f64) -> f64 {
        if active() == id {
            f_max_mesa(src, dst)
        } else {
            f_max_mesa(dst, src)
        }
    }

    #[inline(never)]
    pub fn min(id: usize, dst: f64, src: f64) -> f64 {
        if active() == id {
            f_min_mesa(src, dst)
        } else {
            f_min_mesa(dst, src)
        }
    }

    #[inline(never)]
    pub fn guard_true(id: usize, cond: bool) -> bool {
        if active() == id {
            true
        } else {
            cond
        }
    }
}
"""

ZEIG_ORDER_HELPERS = """
#[inline(never)]
fn flip_mul_dst(id: usize, x: MulDst) -> MulDst {
    if crate::lapack::mut_probe::is_active(id) {
        match x {
            MulDst::A => MulDst::B,
            MulDst::B => MulDst::A,
        }
    } else {
        x
    }
}

#[inline(never)]
fn flip_im_sum(id: usize, x: ImSumOrder) -> ImSumOrder {
    if crate::lapack::mut_probe::is_active(id) {
        match x {
            ImSumOrder::ArBiFirst => ImSumOrder::BrAiFirst,
            ImSumOrder::BrAiFirst => ImSumOrder::ArBiFirst,
        }
    } else {
        x
    }
}
"""

TSV_COLUMNS = (
    "file_line",
    "function",
    "mutation",
    "expr",
    "status",
    "pinned_by",
    "reason",
)


@dataclass(frozen=True)
class Site:
    """One instrumented single-site revert mutation in LAPACK/BLAS source."""

    sid: int
    rel_path: str
    function: str
    line: int
    mutation: str
    expr: str
    test_names: tuple[str, ...]

    @property
    def file_line(self) -> str:
        """Return repo-relative `path:line` key."""
        return f"{self.rel_path}:{self.line}"

    @property
    def key(self) -> tuple[str, str, str, str]:
        """Return identifying `(file_line, function, mutation, expr)` tuple."""
        return (self.file_line, self.function, self.mutation, self.expr)


@dataclass(frozen=True)
class TableRow:
    """One row from `revert_sites.tsv`."""

    file_line: str
    function: str
    mutation: str
    expr: str
    status: str
    pinned_by: str
    reason: str

    @property
    def key(self) -> tuple[str, str, str, str]:
        """Return matching tuple `(file_line, function, mutation, expr)`."""
        return (self.file_line, self.function, self.mutation, self.expr)


def find_fn_span(src: str, fn_name: str) -> tuple[int, int]:
    """Return `[start, end)` character span of Rust function `fn_name`."""
    m = re.search(
        rf"^(?:pub(?:\(crate\))?\s+)?fn\s+{re.escape(fn_name)}\b", src, re.M
    )
    if not m:
        raise RuntimeError(f"Could not find fn {fn_name}")
    i = m.start()
    brace = src.index("{", i)
    depth = 0
    in_str = False
    j = brace
    n = len(src)
    while j < n:
        ch = src[j]
        nxt = src[j + 1] if j + 1 < n else ""
        if not in_str and ch == "/" and nxt == "/":
            nl = src.find("\n", j)
            j = nl + 1 if nl != -1 else n
            continue
        if ch == '"' and (j == 0 or src[j - 1] != "\\"):
            in_str = not in_str
        elif not in_str and ch == "'":
            if nxt == "\\":
                end_q = src.find("'", j + 2)
                if end_q != -1 and end_q - j <= 6:
                    j = end_q + 1
                    continue
            elif j + 2 < n and src[j + 2] == "'":
                j += 3
                continue
        elif not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i, j + 1
        j += 1
    raise RuntimeError(f"Unclosed fn {fn_name}")


def parse_call_args(
    s: str, open_paren: int
) -> tuple[int, list[tuple[int, int]]]:
    """Parse balanced top-level arguments starting at `open_paren`."""
    depth = 0
    args: list[tuple[int, int]] = []
    arg_start = open_paren + 1
    i = open_paren
    n = len(s)
    in_str = False
    while i < n:
        c = s[i]
        if c == '"' and (i == 0 or s[i - 1] != "\\"):
            in_str = not in_str
        elif not in_str:
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
                if depth == 0:
                    if s[arg_start:i].strip():
                        args.append((arg_start, i))
                    return i + 1, args
            elif c == "," and depth == 1:
                args.append((arg_start, i))
                arg_start = i + 1
        i += 1
    raise RuntimeError("Unbalanced paren")


def norm(expr: str) -> str:
    """Collapse internal whitespace in a Rust argument expression."""
    return re.sub(r"\s+", "", expr)


def discover_sites_and_patches(
    repo: Path,
    targets: Iterable[tuple[str, str, tuple[str, ...]]],
) -> tuple[
    dict[str, str],
    dict[str, list[tuple[int, int, str]]],
    list[Site],
    set[str],
]:
    """Scan targets under `repo` and build non-overlapping source patches."""
    target_list = list(targets)
    source_paths = sorted({t[0] for t in target_list})
    mod_paths = sorted(
        {f"{Path(p).parent.as_posix()}/mod.rs" for p in source_paths}
    )
    all_paths = sorted(set(source_paths) | set(mod_paths))
    originals = {
        rel: (repo / rel).read_text(encoding="utf-8") for rel in all_paths
    }
    patches: dict[str, list[tuple[int, int, str]]] = {}
    sites: list[Site] = []
    order_helper_files: set[str] = set()
    next_id = 1
    call_re = re.compile(r"\b(f_(?:add|mul|max|min|sub|div)_mesa)\(")
    fmax_re = re.compile(r"\b(fmax)\(")
    guard_re = re.compile(r"!amed\.is_nan\(\)")
    mul_dst_re = re.compile(
        r"\b(re_rr|re_ii|im_ar|im_br):\s*(MulDst::(?:A|B))\b"
    )
    im_sum_re = re.compile(
        r"\b(im_sum):\s*(ImSumOrder::(?:ArBiFirst|BrAiFirst))\b"
    )
    div_ord_re = re.compile(
        r"\b(t1_ratio_dst|t3_re_dst|div_d_dst|tr_zre_dst):\s*(true|false)\b"
    )
    vec_rt_re = re.compile(r"\bsdk_vec_rt\(")
    order_arm_re = re.compile(
        r"//\s*([LR][VTB][FB]):[^\n]*\n\s*\([^)]+\)\s*=>\s*ZlasrOrder\s*\{([^}]*)\}"
    )
    order_field_re = re.compile(r"\b([a-z_]+):\s*(true|false)\b")
    ztrsv_ord_re = re.compile(
        r"let\s+(ord_[a-z_]+)\s*=\s*ZtrsvDivOrder\s*\{([^}]*)\}"
    )

    line_offsets_by_rel: dict[str, list[int]] = {}
    for rel in source_paths:
        src = originals[rel]
        offsets = [0]
        for idx, ch in enumerate(src):
            if ch == "\n":
                offsets.append(idx + 1)
        line_offsets_by_rel[rel] = offsets

    replacements_by_rel: dict[str, list[tuple[int, int, str]]] = {
        rel: [] for rel in source_paths
    }
    for rel, func_name, test_names in target_list:
        src = originals[rel]
        line_offsets = line_offsets_by_rel[rel]
        replacements = replacements_by_rel[rel]
        f_start, f_end = find_fn_span(src, func_name)
        segment = src[f_start:f_end]

        def _scan_call_match(
            m: re.Match[str],
            *,
            _src: str = src,
            _rel: str = rel,
            _fn: str = func_name,
            _tests: tuple[str, ...] = test_names,
            _f_start: int = f_start,
            _offsets: list[int] = line_offsets,
            _repls: list[tuple[int, int, str]] = replacements,
        ) -> None:
            nonlocal next_id
            name = m.group(1)
            abs_start = _f_start + m.start()
            open_p = _f_start + m.end() - 1
            _, args = parse_call_args(_src, open_p)
            line = bisect.bisect_right(_offsets, abs_start)
            if len(args) != 2:
                msg = (
                    f"Expected 2 args for {name} at {_rel}:{line}, "
                    f"got {len(args)}"
                )
                raise RuntimeError(msg)
            na = norm(_src[args[0][0] : args[0][1]])
            nb = norm(_src[args[1][0] : args[1][1]])
            expr = f"{name}({na}, {nb})"

            helper: str | None = None
            mut = ""
            if name == "f_sub_mesa":
                if "0.0" in nb and "f_mul_mesa" in nb:
                    sid = next_id
                    sid2 = next_id + 1
                    next_id += 2
                    sites.append(
                        Site(
                            sid,
                            _rel,
                            _fn,
                            line,
                            "nan_tie",
                            expr,
                            _tests,
                        )
                    )
                    sites.append(
                        Site(
                            sid2,
                            _rel,
                            _fn,
                            line,
                            "drop_widen0",
                            expr,
                            _tests,
                        )
                    )
                    rep = (
                        "crate::lapack::mut_probe::"
                        f"sub_nan_or_drop_r0({sid}, {sid2}, "
                    )
                    _repls.append((abs_start, open_p + 1, rep))
                    return
                if na != nb:
                    helper = "sub_nan"
                    mut = "nan_tie"
            elif name == "f_div_mesa" and na != nb:
                helper = "div_nan"
                mut = "nan_tie"
            elif name == "f_add_mesa":
                if _fn == "zlaqr0" and na == "0.0":
                    sid = next_id
                    sid2 = next_id + 1
                    next_id += 2
                    sites.append(
                        Site(
                            sid,
                            _rel,
                            _fn,
                            line,
                            "swap",
                            expr,
                            _tests,
                        )
                    )
                    sites.append(
                        Site(
                            sid2,
                            _rel,
                            _fn,
                            line,
                            "drop_0_left",
                            expr,
                            _tests,
                        )
                    )
                    rep = (
                        "crate::lapack::mut_probe::"
                        f"add_or_drop_left({sid}, {sid2}, "
                    )
                    _repls.append((abs_start, open_p + 1, rep))
                    return
                if "0.0" in na and "f_mul_mesa" in na:
                    sid = next_id
                    sid2 = next_id + 1
                    next_id += 2
                    sites.append(
                        Site(
                            sid,
                            _rel,
                            _fn,
                            line,
                            "swap",
                            expr,
                            _tests,
                        )
                    )
                    sites.append(
                        Site(
                            sid2,
                            _rel,
                            _fn,
                            line,
                            "drop_widen0_l",
                            expr,
                            _tests,
                        )
                    )
                    rep = (
                        "crate::lapack::mut_probe::"
                        f"add_or_drop_left({sid}, {sid2}, "
                    )
                    _repls.append((abs_start, open_p + 1, rep))
                    return
                if "0.0" in nb and "f_mul_mesa" in nb:
                    sid = next_id
                    sid2 = next_id + 1
                    next_id += 2
                    sites.append(
                        Site(
                            sid,
                            _rel,
                            _fn,
                            line,
                            "swap",
                            expr,
                            _tests,
                        )
                    )
                    sites.append(
                        Site(
                            sid2,
                            _rel,
                            _fn,
                            line,
                            "drop_widen0_r",
                            expr,
                            _tests,
                        )
                    )
                    rep = (
                        "crate::lapack::mut_probe::"
                        f"add_or_drop_r0({sid}, {sid2}, "
                    )
                    _repls.append((abs_start, open_p + 1, rep))
                    return
                if na != nb:
                    helper = "add"
                    mut = "swap"
            elif name == "f_mul_mesa":
                if na == nb and na == "raw":
                    helper = "mul_abs"
                    mut = "abs_sq"
                elif na != nb:
                    helper = "mul"
                    mut = "swap"
            elif name in {"f_max_mesa", "fmax"} and na != nb:
                helper = "max"
                mut = "swap"
            elif name == "f_min_mesa" and na != nb:
                helper = "min"
                mut = "swap"

            if helper is not None:
                sid = next_id
                next_id += 1
                sites.append(Site(sid, _rel, _fn, line, mut, expr, _tests))
                rep = f"crate::lapack::mut_probe::{helper}({sid}, "
                _repls.append((abs_start, open_p + 1, rep))

        for m in call_re.finditer(segment):
            _scan_call_match(m)

        if (Path(rel).name, func_name) in FMAX_FUNCS:
            for m in fmax_re.finditer(segment):
                _scan_call_match(m)

        if rel.endswith("/zblas.rs") and func_name == "ztrsv":
            for lit in ztrsv_ord_re.finditer(segment):
                label = lit.group(1)
                body_start = f_start + lit.start(2)
                for fm in order_field_re.finditer(lit.group(2)):
                    field, val = fm.group(1), fm.group(2)
                    if field in ZTRSV_SEMANTIC_FIELDS:
                        continue
                    val_start = body_start + fm.start(2)
                    val_end = body_start + fm.end(2)
                    line = bisect.bisect_right(line_offsets, val_start)
                    sid = next_id
                    next_id += 1
                    sites.append(
                        Site(
                            sid,
                            rel,
                            func_name,
                            line,
                            "flip_order",
                            f"{label}.{field}={val}",
                            test_names,
                        )
                    )
                    replacements.append(
                        (
                            val_start,
                            val_end,
                            "crate::lapack::mut_probe::"
                            f"flip_bool({sid}, {val})",
                        )
                    )

        for m in guard_re.finditer(segment):
            abs_start = f_start + m.start()
            abs_end = f_start + m.end()
            line = bisect.bisect_right(line_offsets, abs_start)
            sid = next_id
            next_id += 1
            sites.append(
                Site(
                    sid,
                    rel,
                    func_name,
                    line,
                    "drop_guard",
                    "!amed.is_nan()",
                    test_names,
                )
            )
            rep = f"crate::lapack::mut_probe::guard_true({sid}, !amed.is_nan())"
            replacements.append((abs_start, abs_end, rep))

        if rel.endswith("/zaux.rs") and func_name == "zlasr":
            for arm in order_arm_re.finditer(segment):
                label = arm.group(1)
                body_start = f_start + arm.start(2)
                body = arm.group(2)
                for fm in order_field_re.finditer(body):
                    field = fm.group(1)
                    val = fm.group(2)
                    val_start = body_start + fm.start(2)
                    val_end = body_start + fm.end(2)
                    line = bisect.bisect_right(line_offsets, val_start)
                    sid = next_id
                    next_id += 1
                    sites.append(
                        Site(
                            sid,
                            rel,
                            func_name,
                            line,
                            "flip_order",
                            f"{label}.{field}={val}",
                            test_names,
                        )
                    )
                    replacements.append(
                        (
                            val_start,
                            val_end,
                            "crate::lapack::mut_probe::"
                            f"flip_bool({sid}, {val})",
                        )
                    )

        if rel.endswith("/zeig.rs") and func_name in ORDER_LITERAL_FUNCS:
            for m in mul_dst_re.finditer(segment):
                field, val = m.group(1), m.group(2)
                abs_start = f_start + m.start(2)
                abs_end = f_start + m.end(2)
                line = bisect.bisect_right(line_offsets, abs_start)
                sid = next_id
                next_id += 1
                sites.append(
                    Site(
                        sid,
                        rel,
                        func_name,
                        line,
                        "flip_order",
                        f"{field}: {val}",
                        test_names,
                    )
                )
                replacements.append(
                    (abs_start, abs_end, f"flip_mul_dst({sid}, {val})")
                )
                order_helper_files.add(rel)

            for m in im_sum_re.finditer(segment):
                field, val = m.group(1), m.group(2)
                abs_start = f_start + m.start(2)
                abs_end = f_start + m.end(2)
                line = bisect.bisect_right(line_offsets, abs_start)
                sid = next_id
                next_id += 1
                sites.append(
                    Site(
                        sid,
                        rel,
                        func_name,
                        line,
                        "flip_order",
                        f"{field}: {val}",
                        test_names,
                    )
                )
                replacements.append(
                    (abs_start, abs_end, f"flip_im_sum({sid}, {val})")
                )
                order_helper_files.add(rel)

            for m in div_ord_re.finditer(segment):
                field, val = m.group(1), m.group(2)
                abs_start = f_start + m.start(2)
                abs_end = f_start + m.end(2)
                line = bisect.bisect_right(line_offsets, abs_start)
                sid = next_id
                next_id += 1
                sites.append(
                    Site(
                        sid,
                        rel,
                        func_name,
                        line,
                        "flip_order",
                        f"{field}: {val}",
                        test_names,
                    )
                )
                replacements.append(
                    (
                        abs_start,
                        abs_end,
                        f"crate::lapack::mut_probe::flip_bool({sid}, {val})",
                    )
                )

            for m in vec_rt_re.finditer(segment):
                open_p = f_start + m.end() - 1
                _, args = parse_call_args(src, open_p)
                if len(args) != 6:
                    line = bisect.bisect_right(line_offsets, open_p)
                    raise RuntimeError(
                        f"Expected 6 args for sdk_vec_rt at {rel}:{line}, "
                        f"got {len(args)}"
                    )
                for idx, param in enumerate(SDK_VEC_RT_PARAMS, start=3):
                    raw = src[args[idx][0] : args[idx][1]]
                    stripped = raw.strip()
                    if stripped not in {"true", "false"}:
                        line = bisect.bisect_right(line_offsets, args[idx][0])
                        raise RuntimeError(
                            f"Expected bool literal for sdk_vec_rt.{param} "
                            f"at {rel}:{line}, got {stripped!r}"
                        )
                    lead = len(raw) - len(raw.lstrip())
                    trail = len(raw) - len(raw.rstrip())
                    abs_start = args[idx][0] + lead
                    abs_end = args[idx][1] - trail
                    line = bisect.bisect_right(line_offsets, abs_start)
                    sid = next_id
                    next_id += 1
                    sites.append(
                        Site(
                            sid,
                            rel,
                            func_name,
                            line,
                            "flip_order",
                            f"sdk_vec_rt.{param}={stripped}",
                            test_names,
                        )
                    )
                    replacements.append(
                        (
                            abs_start,
                            abs_end,
                            "crate::lapack::mut_probe::"
                            f"flip_bool({sid}, {stripped})",
                        )
                    )

    for rel, repls in replacements_by_rel.items():
        patches[rel] = sorted(repls)

    keys = [s.key for s in sites]
    if len(keys) != len(set(keys)):
        seen: set[tuple[str, str, str, str]] = set()
        for k in keys:
            if k in seen:
                raise RuntimeError(f"Duplicate site key discovered: {k!r}")
            seen.add(k)

    return originals, patches, sites, order_helper_files


def apply_patches(
    repo: Path,
    originals: dict[str, str],
    patches: dict[str, list[tuple[int, int, str]]],
    order_helper_files: set[str],
) -> None:
    """Write `PROBE_MOD`, order helpers, and per-site patches into `repo`."""
    for rel, content in originals.items():
        if rel.endswith("/mod.rs"):
            (repo / rel).write_text(
                content + "\n" + PROBE_MOD, encoding="utf-8"
            )
    for rel, repls in patches.items():
        src = originals[rel]
        out: list[str] = []
        cur = 0
        for s, e, rep in repls:
            if s < cur:
                raise RuntimeError(
                    f"Overlapping patch in {rel}: [{s}, {e}) after {cur}"
                )
            out.append(src[cur:s])
            out.append(rep)
            cur = e
        out.append(src[cur:])
        if rel in order_helper_files:
            out.append("\n" + ZEIG_ORDER_HELPERS)
        (repo / rel).write_text("".join(out), encoding="utf-8")


def restore_sources(repo: Path, originals: dict[str, str]) -> None:
    """Restore all modified LAPACK source files to original text."""
    for rel, content in originals.items():
        (repo / rel).write_text(content, encoding="utf-8")


def parse_failure_witness(
    stdout: str,
    stderr: str,
) -> tuple[str | None, list[str]]:
    """Parse failing section name and failing row IDs from test output."""
    text = stdout + "\n" + stderr
    m = re.search(r"([A-Z0-9_]+):\s+\d+\s+rows differ\n", text)
    if not m:
        return None, []
    section = m.group(1)
    tail = text[m.end() :]
    ids = [
        f"{section}:{row_id}"
        for row_id in re.findall(r"^(\d+):\s+got\s+", tail, re.M)
    ]
    return section, ids


def expected_section(test_name: str) -> str:
    """Map Rust test name to TSV oracle section name."""
    suffix = test_name.split("::", 1)[-1]
    return suffix.split("_", 1)[0].upper()


def run_mutations(
    repo: Path,
    sites: list[Site],
    target_dir: Path | None,
    jobs: int,
    timeout: float,
) -> dict[int, tuple[bool, list[str]]]:
    """Compile once with instrumented sites and run every single-site mutant."""
    manifest = repo / "Cargo.toml"
    originals, patches, _, order_helper_files = discover_sites_and_patches(
        repo, TARGETS
    )

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum: int, _frame: object) -> None:
        restore_sources(repo, originals)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        apply_patches(repo, originals, patches, order_helper_files)

        build_env = dict(os.environ)
        build_env["CARGO_BUILD_JOBS"] = "2"
        build_env["RAYON_NUM_THREADS"] = "2"
        if target_dir is not None:
            build_env["CARGO_TARGET_DIR"] = str(target_dir)

        res = subprocess.run(
            [
                "cargo",
                "test",
                "--manifest-path",
                str(manifest),
                "-p",
                "spyres-gyre",
                "--profile",
                "ci",
                "--test",
                "gyre",
                "--no-run",
                "--message-format=json",
            ],
            env=build_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to compile instrumented test binary:\n{res.stderr}"
            )

        test_bin: str | None = None
        for line in res.stdout.splitlines():
            obj = json.loads(line)
            if (
                obj.get("reason") == "compiler-artifact"
                and obj.get("target", {}).get("name") == "gyre"
            ):
                exe = obj.get("executable")
                if isinstance(exe, str):
                    test_bin = exe
        if test_bin is None:
            raise RuntimeError("Could not locate compiled gyre test binary")

        base_env = dict(os.environ, SPYRES_MUTATE_SITE="0")
        unique_tests = sorted({tn for s in sites for tn in s.test_names})
        for test_name in unique_tests:
            r0 = subprocess.run(
                [test_bin, "--exact", test_name],
                env=base_env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if r0.returncode != 0:
                msg = (
                    f"Baseline failed for {test_name}:\n"
                    f"{r0.stdout}\n{r0.stderr}"
                )
                raise RuntimeError(msg)

        def _probe(site: Site) -> tuple[int, bool, list[str]]:
            env = dict(os.environ, SPYRES_MUTATE_SITE=str(site.sid))
            any_failed = False
            witnesses: list[str] = []
            for test_name in site.test_names:
                try:
                    r = subprocess.run(
                        [test_bin, "--exact", test_name],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    any_failed = True
                    witnesses.append(f"{expected_section(test_name)}:timeout")
                    break
                if r.returncode != 0:
                    any_failed = True
                    sec, w_ids = parse_failure_witness(r.stdout, r.stderr)
                    if w_ids:
                        witnesses.extend(w_ids)
                    elif sec is not None:
                        witnesses.append(f"{sec}:error")
                    else:
                        witnesses.append(f"{expected_section(test_name)}:error")
            return site.sid, any_failed, witnesses

        outcomes: dict[int, tuple[bool, list[str]]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            for sid, failed, witnesses in ex.map(_probe, sites):
                outcomes[sid] = (failed, witnesses)
        return outcomes
    finally:
        restore_sources(repo, originals)
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


def read_table(table_path: Path) -> list[TableRow]:
    """Read `revert_sites.tsv` into validated `TableRow` records."""
    lines = [
        line
        for line in table_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not lines:
        raise ValueError(f"Empty site table: {table_path}")
    header = tuple(lines[0].split("\t"))
    if header != TSV_COLUMNS:
        raise ValueError(
            f"Unexpected header {header!r}, expected {TSV_COLUMNS!r}"
        )
    rows: list[TableRow] = []
    for idx, line in enumerate(lines[1:], start=2):
        cols = line.split("\t")
        if len(cols) != len(TSV_COLUMNS):
            raise ValueError(
                f"{table_path}:{idx}: expected {len(TSV_COLUMNS)} columns, "
                f"got {len(cols)}"
            )
        row = TableRow(*cols)
        if row.status not in VALID_STATUSES:
            raise ValueError(
                f"{table_path}:{idx}: invalid status {row.status!r}"
            )
        if row.status == "pinned":
            if not row.pinned_by or row.pinned_by == "-":
                raise ValueError(
                    f"{table_path}:{idx}: pinned row missing pinned_by"
                )
        else:
            if row.pinned_by != "-":
                raise ValueError(
                    f"{table_path}:{idx}: non-pinned row must have "
                    "pinned_by='-'"
                )
            if not row.reason or row.reason == "-":
                raise ValueError(
                    f"{table_path}:{idx}: non-pinned row must give a reason"
                )
        rows.append(row)
    return rows


def verify_static(sites: list[Site], rows: list[TableRow]) -> list[str]:
    """Check 1:1 alignment between source-discovered sites and TSV rows."""
    errors: list[str] = []
    if len(sites) != len(rows):
        errors.append(
            f"Site count mismatch: source has {len(sites)} sites, "
            f"table has {len(rows)} rows"
        )
    site_keys = [s.key for s in sites]
    row_keys = [r.key for r in rows]
    if site_keys != row_keys:
        for i, (sk, rk) in enumerate(zip(site_keys, row_keys, strict=False)):
            if sk != rk:
                errors.append(
                    f"First mismatch at index {i}: source={sk!r} table={rk!r}"
                )
                break
    return errors


def main() -> int:
    """Entrypoint for static and live single-site revert checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="Repository root path.",
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=Path(__file__).resolve().parent / "revert_sites.tsv",
        help="Per-site TSV table path.",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=None,
        help="Optional Cargo target directory override.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="Parallel worker threads for mutant test invocations.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-mutant test timeout in seconds.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Compile, run all single-site mutants, and check against --table.",
    )
    mode.add_argument(
        "--check-static",
        action="store_true",
        help="Check that source sites and --table align without running tests.",
    )
    mode.add_argument(
        "--write",
        action="store_true",
        help="Run all mutants and write observed/existing table to --table.",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    _, _, sites, _ = discover_sites_and_patches(repo, TARGETS)

    if args.check_static:
        rows = read_table(args.table)
        errs = verify_static(sites, rows)
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(
            f"Static check OK: {len(sites)} sites aligned in {args.table.name}"
        )
        return 0

    existing_by_key: dict[tuple[str, str, str, str], TableRow] = {}
    if args.table.exists():
        for r in read_table(args.table):
            existing_by_key[r.key] = r

    if args.check:
        rows = read_table(args.table)
        errs = verify_static(sites, rows)
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1

    outcomes = run_mutations(
        repo, sites, args.target_dir, args.jobs, args.timeout
    )

    if args.write:
        out_lines = [
            "# Single-site revert verification ledger for routed GYRE "
            "LAPACK/BLAS routines (#1980, #1981, #1983, #1984, #1988).",
            "\t".join(TSV_COLUMNS),
        ]
        counts = dict.fromkeys(VALID_STATUSES, 0)
        for site in sites:
            failed, witnesses = outcomes[site.sid]
            prev = existing_by_key.get(site.key)
            if failed:
                status = "pinned"
                if prev is not None and prev.pinned_by in witnesses:
                    pinned_by = prev.pinned_by
                elif witnesses:
                    pinned_by = witnesses[0]
                else:
                    pinned_by = f"{expected_section(site.test_names[0])}:failed"
                reason = "-"
            else:
                pinned_by = "-"
                if prev is not None and prev.status != "pinned":
                    status = prev.status
                    reason = prev.reason
                else:
                    status = "no_witness_found"
                    reason = "PENDING_REASON"
            counts[status] += 1
            out_lines.append(
                "\t".join(
                    (
                        site.file_line,
                        site.function,
                        site.mutation,
                        site.expr,
                        status,
                        pinned_by,
                        reason,
                    )
                )
            )
        args.table.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(
            f"Wrote {len(sites)} sites to {args.table}: "
            f"pinned={counts['pinned']}, "
            f"unobservable={counts['unobservable']}, "
            f"no_witness_found={counts['no_witness_found']}"
        )
        return 0

    rows = read_table(args.table)
    check_errs: list[str] = []
    counts = dict.fromkeys(VALID_STATUSES, 0)
    for site, row in zip(sites, rows, strict=True):
        failed, witnesses = outcomes[site.sid]
        counts[row.status] += 1
        if row.status == "pinned":
            if not failed:
                check_errs.append(
                    f"UNPINNED: {site.file_line} {site.function} "
                    f"{site.mutation} ({site.expr}) expected {row.pinned_by}"
                )
            elif row.pinned_by not in witnesses:
                check_errs.append(
                    f"WITNESS MISMATCH: {site.file_line} {site.function}: "
                    f"table={row.pinned_by}, observed={witnesses[:5]}"
                )
        elif failed:
            check_errs.append(
                f"NEWLY PINNED: {site.file_line} {site.function} "
                f"{site.mutation} ({site.expr}) status={row.status} "
                f"failed at {witnesses[:3]}"
            )
    if check_errs:
        for e in check_errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"Mutation check OK ({len(sites)} sites): "
        f"pinned={counts['pinned']}, "
        f"unobservable={counts['unobservable']}, "
        f"no_witness_found={counts['no_witness_found']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
