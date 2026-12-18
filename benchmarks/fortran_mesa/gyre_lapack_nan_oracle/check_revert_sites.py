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
    "unverifiable_until_1983",
    "unverifiable_until_1984",
)

TARGETS: tuple[tuple[str, str, str], ...] = (
    (
        "zaux.rs",
        "zlassq",
        "lapack_nan_oracle::zlassq_nan_payload_rows_match_reference_bits",
    ),
    (
        "zaux.rs",
        "zlarfg",
        "lapack_nan_oracle::zlarfg_nan_payload_rows_match_reference_bits",
    ),
    (
        "zblas.rs",
        "dznrm2",
        "lapack_nan_oracle::dznrm2_nan_payload_rows_match_reference_bits",
    ),
    (
        "zblas.rs",
        "zscal",
        "lapack_nan_oracle::zscal_nan_payload_rows_match_reference_bits",
    ),
    (
        "zeig.rs",
        "zrot_in",
        "lapack_nan_oracle::zrot_nan_payload_rows_match_reference_bits",
    ),
    (
        "zeig.rs",
        "zlaqr1",
        "lapack_nan_oracle::zlaqr1_nan_payload_rows_match_reference_bits",
    ),
    (
        "zeig.rs",
        "zlaqr0",
        "lapack_nan_oracle::zlaqr0_nan_payload_rows_match_reference_bits",
    ),
    (
        "zsvd.rs",
        "zbdsqr_tol",
        "lapack_nan_oracle::zbdsqr_nan_payload_rows_match_reference_bits",
    ),
    (
        "zblas.rs",
        "zdrot_in",
        "lapack_nan_oracle::zdrot_nan_payload_rows_match_reference_bits",
    ),
    (
        "zaux.rs",
        "zlasr",
        "lapack_nan_oracle::zlasr_nan_payload_rows_match_reference_bits",
    ),
    (
        "zaux.rs",
        "zlasr_rot_pair",
        "lapack_nan_oracle::zlasr_nan_payload_rows_match_reference_bits",
    ),
    (
        "zaux.rs",
        "sdk_mul_real_widened",
        "lapack_nan_oracle::zlasr_nan_payload_rows_match_reference_bits",
    ),
)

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

    #[inline(never)]
    pub fn flip_bool(id: usize, val: bool) -> bool {
        if active() == id {
            !val
        } else {
            val
        }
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
    file_name: str
    function: str
    line: int
    mutation: str
    expr: str
    test_name: str

    @property
    def file_line(self) -> str:
        """Return repo-relative `path:line` key."""
        return f"crates/spyres-gyre/src/lapack/{self.file_name}:{self.line}"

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
    lapack_dir: Path,
    targets: Iterable[tuple[str, str, str]],
) -> tuple[dict[str, str], dict[str, list[tuple[int, int, str]]], list[Site]]:
    """Scan targets in `lapack_dir` and build non-overlapping source patches."""
    target_list = list(targets)
    files = sorted({t[0] for t in target_list} | {"mod.rs"})
    originals = {
        fn: (lapack_dir / fn).read_text(encoding="utf-8") for fn in files
    }
    patches: dict[str, list[tuple[int, int, str]]] = {}
    sites: list[Site] = []
    next_id = 1
    call_re = re.compile(r"\b(f_(?:add|mul|max|min|sub|div)_mesa)\(")
    guard_re = re.compile(r"!amed\.is_nan\(\)")
    order_arm_re = re.compile(
        r"//\s*([LR][VTB][FB]):[^\n]*\n\s*\([^)]+\)\s*=>\s*ZlasrOrder\s*\{([^}]*)\}"
    )
    order_field_re = re.compile(r"\b([a-z_]+):\s*(true|false)\b")

    line_offsets_by_file: dict[str, list[int]] = {}
    replacements_by_file: dict[str, list[tuple[int, int, str]]] = {
        fn: [] for fn in sorted({t[0] for t in target_list})
    }
    for fn, func_name, test_name in target_list:
        src = originals[fn]
        line_offsets = line_offsets_by_file.get(fn)
        if line_offsets is None:
            line_offsets = [0]
            for idx, ch in enumerate(src):
                if ch == "\n":
                    line_offsets.append(idx + 1)
            line_offsets_by_file[fn] = line_offsets

        replacements = replacements_by_file[fn]
        f_start, f_end = find_fn_span(src, func_name)
        segment = src[f_start:f_end]

        for m in call_re.finditer(segment):
            name = m.group(1)
            abs_start = f_start + m.start()
            open_p = f_start + m.end() - 1
            _, args = parse_call_args(src, open_p)
            line = bisect.bisect_right(line_offsets, abs_start)
            if len(args) != 2:
                msg = (
                    f"Expected 2 args for {name} at {fn}:{line}, "
                    f"got {len(args)}"
                )
                raise RuntimeError(msg)
            na = norm(src[args[0][0] : args[0][1]])
            nb = norm(src[args[1][0] : args[1][1]])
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
                            fn,
                            func_name,
                            line,
                            "nan_tie",
                            expr,
                            test_name,
                        )
                    )
                    sites.append(
                        Site(
                            sid2,
                            fn,
                            func_name,
                            line,
                            "drop_widen0",
                            expr,
                            test_name,
                        )
                    )
                    rep = (
                        "crate::lapack::mut_probe::"
                        f"sub_nan_or_drop_r0({sid}, {sid2}, "
                    )
                    replacements.append((abs_start, open_p + 1, rep))
                    continue
                if na != nb:
                    helper = "sub_nan"
                    mut = "nan_tie"
            elif name == "f_div_mesa" and na != nb:
                helper = "div_nan"
                mut = "nan_tie"
            elif name == "f_add_mesa":
                if func_name == "zlaqr0" and na == "0.0":
                    sid = next_id
                    sid2 = next_id + 1
                    next_id += 2
                    sites.append(
                        Site(
                            sid,
                            fn,
                            func_name,
                            line,
                            "swap",
                            expr,
                            test_name,
                        )
                    )
                    sites.append(
                        Site(
                            sid2,
                            fn,
                            func_name,
                            line,
                            "drop_0_left",
                            expr,
                            test_name,
                        )
                    )
                    rep = (
                        "crate::lapack::mut_probe::"
                        f"add_or_drop_left({sid}, {sid2}, "
                    )
                    replacements.append((abs_start, open_p + 1, rep))
                    continue
                if "0.0" in na and "f_mul_mesa" in na:
                    sid = next_id
                    sid2 = next_id + 1
                    next_id += 2
                    sites.append(
                        Site(
                            sid,
                            fn,
                            func_name,
                            line,
                            "swap",
                            expr,
                            test_name,
                        )
                    )
                    sites.append(
                        Site(
                            sid2,
                            fn,
                            func_name,
                            line,
                            "drop_widen0_l",
                            expr,
                            test_name,
                        )
                    )
                    rep = (
                        "crate::lapack::mut_probe::"
                        f"add_or_drop_left({sid}, {sid2}, "
                    )
                    replacements.append((abs_start, open_p + 1, rep))
                    continue
                if "0.0" in nb and "f_mul_mesa" in nb:
                    sid = next_id
                    sid2 = next_id + 1
                    next_id += 2
                    sites.append(
                        Site(
                            sid,
                            fn,
                            func_name,
                            line,
                            "swap",
                            expr,
                            test_name,
                        )
                    )
                    sites.append(
                        Site(
                            sid2,
                            fn,
                            func_name,
                            line,
                            "drop_widen0_r",
                            expr,
                            test_name,
                        )
                    )
                    rep = (
                        "crate::lapack::mut_probe::"
                        f"add_or_drop_r0({sid}, {sid2}, "
                    )
                    replacements.append((abs_start, open_p + 1, rep))
                    continue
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
            elif name == "f_max_mesa" and na != nb:
                helper = "max"
                mut = "swap"
            elif name == "f_min_mesa" and na != nb:
                helper = "min"
                mut = "swap"

            if helper is not None:
                sid = next_id
                next_id += 1
                sites.append(
                    Site(sid, fn, func_name, line, mut, expr, test_name)
                )
                rep = f"crate::lapack::mut_probe::{helper}({sid}, "
                replacements.append((abs_start, open_p + 1, rep))

        for m in guard_re.finditer(segment):
            abs_start = f_start + m.start()
            abs_end = f_start + m.end()
            line = bisect.bisect_right(line_offsets, abs_start)
            sid = next_id
            next_id += 1
            sites.append(
                Site(
                    sid,
                    fn,
                    func_name,
                    line,
                    "drop_guard",
                    "!amed.is_nan()",
                    test_name,
                )
            )
            rep = f"crate::lapack::mut_probe::guard_true({sid}, !amed.is_nan())"
            replacements.append((abs_start, abs_end, rep))

        if func_name == "zlasr":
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
                    expr = f"{label}.{field}={val}"
                    sites.append(
                        Site(
                            sid,
                            fn,
                            func_name,
                            line,
                            "flip_order",
                            expr,
                            test_name,
                        )
                    )
                    rep = f"crate::lapack::mut_probe::flip_bool({sid}, {val})"
                    replacements.append((val_start, val_end, rep))

    for fn, repls in replacements_by_file.items():
        patches[fn] = sorted(repls)
    return originals, patches, sites


def apply_patches(
    lapack_dir: Path,
    originals: dict[str, str],
    patches: dict[str, list[tuple[int, int, str]]],
) -> None:
    """Write `PROBE_MOD` and per-site patches into `lapack_dir`."""
    (lapack_dir / "mod.rs").write_text(
        originals["mod.rs"] + "\n" + PROBE_MOD,
        encoding="utf-8",
    )
    for fn, repls in patches.items():
        src = originals[fn]
        out: list[str] = []
        cur = 0
        for s, e, rep in repls:
            out.append(src[cur:s])
            out.append(rep)
            cur = e
        out.append(src[cur:])
        (lapack_dir / fn).write_text("".join(out), encoding="utf-8")


def restore_sources(lapack_dir: Path, originals: dict[str, str]) -> None:
    """Restore all modified LAPACK source files to original text."""
    for fn, content in originals.items():
        (lapack_dir / fn).write_text(content, encoding="utf-8")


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
    lapack_dir = repo / "crates/spyres-gyre/src/lapack"
    manifest = repo / "Cargo.toml"
    originals, patches, _ = discover_sites_and_patches(lapack_dir, TARGETS)

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum: int, _frame: object) -> None:
        restore_sources(lapack_dir, originals)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        apply_patches(lapack_dir, originals, patches)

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
        for test_name in sorted({s.test_name for s in sites}):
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
            try:
                r = subprocess.run(
                    [test_bin, "--exact", site.test_name],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return (
                    site.sid,
                    True,
                    [f"{expected_section(site.test_name)}:timeout"],
                )
            if r.returncode == 0:
                return site.sid, False, []
            sec, witnesses = parse_failure_witness(r.stdout, r.stderr)
            if not witnesses and sec is not None:
                witnesses = [f"{sec}:error"]
            return site.sid, True, witnesses

        outcomes: dict[int, tuple[bool, list[str]]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            for sid, failed, witnesses in ex.map(_probe, sites):
                outcomes[sid] = (failed, witnesses)
        return outcomes
    finally:
        restore_sources(lapack_dir, originals)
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
    lapack_dir = repo / "crates/spyres-gyre/src/lapack"
    _, _, sites = discover_sites_and_patches(lapack_dir, TARGETS)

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
            "LAPACK/BLAS routines (#1980, #1981, #1984).",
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
                    pinned_by = f"{expected_section(site.test_name)}:failed"
                reason = "-"
            elif site.function == "zlaqr0":
                if prev is not None and prev.status != "pinned":
                    status = prev.status
                    reason = prev.reason
                else:
                    status = "unverifiable_until_1983"
                    reason = (
                        "unverifiable until callees zlahqr/zlaqr3/zlaqr5 "
                        "are routed (#1983)"
                    )
                pinned_by = "-"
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
            f"no_witness_found={counts['no_witness_found']}, "
            f"unverifiable_until_1983={counts['unverifiable_until_1983']}, "
            f"unverifiable_until_1984={counts['unverifiable_until_1984']}"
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
        f"no_witness_found={counts['no_witness_found']}, "
        f"unverifiable_until_1983={counts['unverifiable_until_1983']}, "
        f"unverifiable_until_1984={counts['unverifiable_until_1984']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
