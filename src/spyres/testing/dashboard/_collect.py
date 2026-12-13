# SPDX-License-Identifier: GPL-3.0-or-later
"""Data collectors for the generated SPYRES progress dashboard (`#174`)."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

from spyres.testing.harness import case_manifest, gap_markers, report_inventory
from spyres.testing.inventory import (
    port_manifest,
    routine_inventory,
    routine_table,
    taxonomy_types,
    test_taxonomy,
)

MODULE_CODE_PATHS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "star": (("crates/spyres-star/src",), ("src/spyres/star",)),
    "star_data": ((), ()),
    "binary": (("crates/spyres-binary/src",), ("src/spyres/binary",)),
    "astero": (("crates/spyres-astero/src",), ("src/spyres/astero",)),
    "eos": (("crates/spyres-eos/src",), ("src/spyres/eos",)),
    "kap": (("crates/spyres-kap/src",), ("src/spyres/kap",)),
    "net": (("crates/spyres-net/src",), ("src/spyres/net",)),
    "rates": (("crates/spyres-rates/src",), ("src/spyres/rates",)),
    "neu": (("crates/spyres-neu/src",), ("src/spyres/neu",)),
    "atm": (("crates/spyres-atm/src",), ("src/spyres/atm",)),
    "turb": (("crates/spyres-turb/src",), ("src/spyres/turb",)),
    "chem": (("crates/spyres-chem/src",), ("src/spyres/chem",)),
    "ionization": (
        ("crates/spyres-ionization/src",),
        ("src/spyres/ionization",),
    ),
    "colors": (("crates/spyres-colors/src",), ("src/spyres/colors",)),
    "num": (("crates/spyres-num/src",), ("src/spyres/num",)),
    "mtx": (("crates/spyres-mtx/src",), ("src/spyres/mtx",)),
    "interp_1d": (
        ("crates/spyres-interp1d/src",),
        ("src/spyres/interp_1d",),
    ),
    "interp_2d": (
        ("crates/spyres-interp2d/src",),
        ("src/spyres/interp_2d",),
    ),
    "auto_diff": (
        ("crates/spyres-autodiff/src",),
        ("src/spyres/auto_diff",),
    ),
    "math": (
        ("crates/spyres-math/src", "crates/spyres-crlibm-sys/src"),
        ("src/spyres/math",),
    ),
    "const": (("crates/spyres-const/src",), ("src/spyres/constants",)),
    "utils": (
        (
            "crates/spyres-utils/src",
            "crates/spyres-schema/src",
            "crates/spyres-data/src",
        ),
        (
            "src/spyres/utils",
            "src/spyres/schema",
            "src/spyres/data",
        ),
    ),
    "gyre": ((), ()),
    "adipls": ((), ()),
    "stella": ((), ()),
    "plotting": ((), ("src/spyres/plotting",)),
}


def _count_dir_lines(
    repo_root: pathlib.Path, rel_dirs: tuple[str, ...], suffix: str
) -> int:
    total = 0
    for rel in rel_dirs:
        base = repo_root / rel
        if not base.is_dir():
            continue
        for fp in sorted(base.rglob(f"*{suffix}")):
            if fp.is_file():
                total += len(fp.read_bytes().splitlines())
    return total


def _collect_plotting_panel_counts(
    manifest: port_manifest.PortManifest, repo_root: pathlib.Path
) -> dict[str, int]:
    plot_fns: list[str] = []
    plot_dir = repo_root / "src" / "spyres" / "plotting"
    if plot_dir.is_dir():
        for py_fp in sorted(plot_dir.rglob("*.py")):
            rel_parts = py_fp.relative_to(plot_dir).parts
            if (
                py_fp.name == "__init__.py"
                or py_fp.name == "cli.py"
                or py_fp.name.startswith("_")
                or any(p.startswith("_") or p == "cli" for p in rel_parts[:-1])
            ):
                continue
            plot_fns.extend(
                re.findall(
                    r"^def\s+(plot_[A-Za-z0-9_]+)\b",
                    py_fp.read_text(encoding="utf-8"),
                    flags=re.MULTILINE,
                )
            )
    pgstar_panels = sum(
        1
        for e in manifest.entries
        if e.module == "plotting"
        and e.upstream_path.endswith(".f90")
        and not e.upstream_path.endswith(
            (
                "ctrls_io.f90",
                "support.f90",
                "stub.f90",
                "pgstar.f90",
                "pgbinary.f90",
                "lib.f90",
            )
        )
    )
    return {
        "spyres_plot_builders": len(plot_fns),
        "upstream_panel_modules": pgstar_panels,
    }


# Routine-table counts copied into each module row (`#174`). The routine
# and line counts are per evidence level of `routine_table.LEVELS`; the file
# counts are per derived status of `routine_table.FILE_STATUSES`.
ROUTINE_ROW_KEYS: tuple[str, ...] = (
    "upstream_files",
    "upstream_lines",
    "lines_in_routines",
    "lines_outside_routines",
    "routines_total",
    *(f"routines_{lv}" for lv in routine_table.LEVELS),
    *(f"lines_{lv}" for lv in routine_table.LEVELS),
    *(f"files_{st}" for st in routine_table.FILE_STATUSES),
)


def add_shares(row: dict[str, Any]) -> dict[str, Any]:
    """Add the routine-line shares to a module or group row, in place.

    The denominator is the applicable routine lines: the own lines of every
    routine not declared not applicable (full, partial, unmapped and
    deferred-scope routines). Lines outside any routine (declarations,
    module headers, data) belong to no routine and are not in it.

    Args:
        row: Row holding the `ROUTINE_ROW_KEYS` counts.

    Returns:
        ``row`` with ``lines_applicable``, ``pct_full``, ``pct_started``
        (full or partial), ``pct_oracle_exact`` and ``pct_case_reached``
        (percent, one decimal).
    """
    app = sum(
        int(row[f"lines_{lv}"])
        for lv in ("full", "partial", "unmapped", "deferred_scope")
    )

    def pct(num: int) -> float:
        return round(100.0 * num / app, 1) if app else 0.0

    full = int(row["lines_full"])
    row["lines_applicable"] = app
    row["pct_full"] = pct(full)
    row["pct_started"] = pct(full + int(row["lines_partial"]))
    row["pct_oracle_exact"] = pct(int(row["lines_oracle_exact"]))
    row["pct_case_reached"] = pct(int(row["lines_case_reached"]))
    return row


def sum_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum module rows into a group row and recompute its shares.

    Args:
        rows: Module rows of `collect_module_coverage`.

    Returns:
        Row with every count summed and the shares of `add_shares`.
    """
    keys = (
        *ROUTINE_ROW_KEYS,
        "deferred_scope",
        "rust_lines",
        "python_jax_lines",
    )
    out: dict[str, Any] = {k: sum(int(r.get(k, 0)) for r in rows) for k in keys}
    return add_shares(out)


def collect_module_coverage(
    manifest: port_manifest.PortManifest, repo_root: pathlib.Path
) -> dict[str, Any]:
    """Aggregate routine-table counts per module plus Rust and Python LOC.

    Every count comes from `routine_table.build_table` with the verified
    oracle ids and the reach gate (`#1520`) applied, so the dashboard and the
    routine table agree. The hand-set ``status`` of the port manifest is not
    read (`#174`).

    Args:
        manifest: Loaded port manifest.
        repo_root: Repository checkout root.

    Returns:
        ``rows`` (one per module of `port_manifest.MODULE_ORDER`, with
        `ROUTINE_ROW_KEYS`, the shares of `add_shares`, ``deferred_scope``
        upstream lines and code line counts) and module metadata.

    Raises:
        FileNotFoundError: If the routine inventory is missing.
    """
    inv = routine_inventory.load_inventory(
        repo_root / routine_inventory.INVENTORY_RELPATH
    )
    rt = routine_table.build_table(
        manifest,
        inv,
        repo_root,
        oracle_ids=routine_table.oracle_routine_ids(repo_root, manifest),
        gaps=[],
    )
    rt_modules: dict[str, dict[str, Any]] = rt["modules"]

    rows: list[dict[str, Any]] = []
    for mod in port_manifest.MODULE_ORDER:
        rt_mod = rt_modules.get(mod, {})
        counts = {
            "upstream_files": int(rt_mod.get("files", 0)),
            "routines_total": int(rt_mod.get("routines", 0)),
            **{
                k: int(rt_mod.get(k, 0))
                for k in ROUTINE_ROW_KEYS
                if k not in ("upstream_files", "routines_total")
            },
        }
        is_deferred = mod in port_manifest.DEFERRED_SCOPE_MODULES
        rs_dirs, py_dirs = MODULE_CODE_PATHS[mod]
        row: dict[str, Any] = {
            "module": mod,
            **counts,
            "deferred_scope": counts["upstream_lines"] if is_deferred else 0,
            "rust_lines": _count_dir_lines(repo_root, rs_dirs, ".rs"),
            "python_jax_lines": _count_dir_lines(repo_root, py_dirs, ".py"),
        }
        rows.append(add_shares(row))

    infra_rs = _count_dir_lines(
        repo_root,
        (
            "crates/spyres-py/src",
            "crates/spyres-testing/src",
            "crates/spyres-bench/src",
        ),
        ".rs",
    )
    infra_py = _count_dir_lines(
        repo_root,
        ("src/spyres/testing", "src/spyres/bench"),
        ".py",
    )
    return {
        "rows": rows,
        "deferred_scope_modules": sorted(port_manifest.DEFERRED_SCOPE_MODULES),
        "deferred_scope_issues": dict(port_manifest.DEFERRED_SCOPE_ISSUES),
        "plotting_panels": _collect_plotting_panel_counts(manifest, repo_root),
        "infrastructure_lines": {
            "rust_bridge_testing_bench": infra_rs,
            "python_testing_bench": infra_py,
        },
    }


_PLATFORM_INTRINSIC_SECTIONS: frozenset[str] = frozenset(
    {
        "dlog",
        "dlog10",
        "intrinsic_log10",
        "intrinsic_exp",
        "atan2",
        "datan2",
        "intrinsic_pow",
    }
)


def collect_numerics_and_module_verification(
    repo_root: pathlib.Path,
) -> dict[str, Any]:
    """Collect numerics-mode verification status and module hex inventory."""
    ci_yml = (repo_root / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    strict_report = (
        repo_root / "benchmarks" / "numerics" / "strict_verification.json"
    )
    fast_vs_strict = repo_root / "notes" / "audit" / "fast_vs_strict.json"
    math_vectors = (
        repo_root
        / "benchmarks"
        / "fortran_mesa"
        / "math_hex_vectors"
        / "mesa_26_4_1_math_vectors.txt"
    )
    has_165_ci = "strict-cross-machine-gate:" in ci_yml

    hex_summary_path = (
        repo_root
        / "tests"
        / "fixtures"
        / "golden"
        / "module_hex"
        / "summary.json"
    )
    hex_data: dict[str, Any] = json.loads(
        hex_summary_path.read_text(encoding="utf-8")
    )
    in_scope_hex = [
        item
        for item in hex_data.get("modules", [])
        if str(item["module"]) not in {"forum", "sample"}
    ]

    strict_mods: dict[str, str] = {}
    if has_165_ci and strict_report.is_file():
        rep: dict[str, Any] = json.loads(
            strict_report.read_text(encoding="utf-8")
        )
        level1 = str(rep.get("cross_machine_status", "not yet measured"))
        level2 = str(
            rep.get("kernels_bit_identical_status", "not yet measured")
        )
        raw_smods = rep.get("modules", {})
        if isinstance(raw_smods, dict):
            strict_mods = {str(k): str(v) for k, v in raw_smods.items()}
    elif has_165_ci and fast_vs_strict.is_file() and math_vectors.is_file():
        fvs: dict[str, Any] = json.loads(
            fast_vs_strict.read_text(encoding="utf-8")
        )
        vec_n = int(fvs.get("total_vector_inputs", 0))
        evo = fvs.get("short_evolution", {})
        evo_case = f"{evo.get('suite')}/{evo.get('case')}"
        evo_steps = int(evo.get("max_steps", 0))
        crmath_n = 0
        plat_n = 0
        for fn_rec in fvs.get("functions", []):
            n_in = int(fn_rec.get("total_inputs", 0))
            if str(fn_rec.get("section", "")) in _PLATFORM_INTRINSIC_SECTIONS:
                plat_n += n_in
            else:
                crmath_n += n_in
        det_script = repo_root / "scripts" / "check_strict_determinism.py"
        det_txt = (
            det_script.read_text(encoding="utf-8")
            if det_script.is_file()
            else ""
        )
        if (
            "_DEFAULT_STEPS: int | None = None" in det_txt
            and "jdot_gr_check" in det_txt
        ):
            evo_summary = "uncapped star/1.3M_ms_high_Z + binary/jdot_gr_check"
        else:
            evo_summary = f"{evo_case} {evo_steps}-step trace"
        level1 = (
            "gated in CI by scripts/check_strict_determinism.py "
            "(x86_64 vs aarch64, 1 vs 4 threads; "
            f"{vec_n:,} math vectors + {evo_summary} "
            "run with unsupported controls ignored; "
            "a bit-identity check, not a comparison with MESA)"
        )
        mhex_path = (
            repo_root / "benchmarks" / "module_hex" / "module_hex_summary.json"
        )
        if mhex_path.is_file():
            mhex: dict[str, Any] = json.loads(
                mhex_path.read_text(encoding="utf-8")
            )
            probed_non_math = 0
            for item in mhex.get("modules", []):
                mname = str(item.get("module", ""))
                if not mname or mname in {"forum", "sample", "math"}:
                    continue
                chk = int(item.get("checked_values", 0))
                exp = int(item.get("expected_outputs", 0))
                z_n = int(item.get("zero_ulp_values", 0))
                m_ulp = int(item.get("max_ulp", 0))
                if chk > 0:
                    probed_non_math += 1
                    if m_ulp == 0:
                        suffix = "(0 ULP)" if chk == exp else "(0 ULP partial)"
                        strict_mods[mname] = f"{z_n:,}/{exp:,} {suffix}"
                    else:
                        strict_mods[mname] = (
                            f"{z_n:,}/{chk:,} 0 ULP "
                            f"(max {m_ulp:,} ULP, {exp:,} total)"
                        )
            chk_tot = int(mhex.get("total_values_checked", 0))
            zero_tot = int(mhex.get("total_values_0_ulp", 0))
            pass_mods = int(mhex.get("modules_passing_0_ulp", 0))
            level2 = (
                f"math: {crmath_n:,}/{crmath_n:,} CRMATH 0 ULP "
                f"({plat_n:,} libm <= 1 ULP); "
                f"{zero_tot:,}/{chk_tot:,} probed module hex 0 ULP "
                f"({pass_mods} with every probed value at 0 ULP, "
                f"{probed_non_math} non-math probed)"
            )
        else:
            level2 = (
                f"math: {crmath_n:,}/{crmath_n:,} CRMATH 0 ULP "
                f"({plat_n:,} libm <= 1 ULP); "
                f"0/{len(in_scope_hex) - 1} other module suites"
            )
        strict_mods["math"] = (
            f"{crmath_n:,} CRMATH (0 ULP) + {plat_n:,} libm (<= 1 ULP)"
        )
    else:
        level1 = "not yet measured"
        level2 = "not yet measured"

    mod_rows = [
        {
            "module": str(item["module"]),
            "upstream_exact_values": int(item.get("exact_values_captured", 0)),
            "exact_strict_compared": (
                "not yet measured"
                if level2 == "not yet measured"
                else strict_mods.get(str(item["module"]), "0")
            ),
        }
        for item in in_scope_hex
    ]
    return {
        "has_165_ci": bool(level1 != "not yet measured"),
        "strict_cross_machine_identical": level1,
        "strict_kernels_bit_identical": level2,
        "total_upstream_hex_values": int(
            hex_data.get("total_exact_values_captured", 0)
        ),
        "modules": mod_rows,
    }


def collect_harness_summary(repo_root: pathlib.Path) -> dict[str, Any]:
    """Summarize the 106-case history harness via ``report_inventory``."""
    hh_dir = repo_root / "benchmarks" / "history_harness"
    _, gaps_by_key, records = report_inventory.build_manifest_inventory_records(
        manifest_path=hh_dir / "case_manifest.toml",
        known_gaps_path=hh_dir / "known_gaps.toml",
        baseline_json_path=hh_dir / "baseline_run_26_4_1.json",
    )

    by_suite: dict[str, dict[str, int]] = {
        s: {
            "total": 0,
            "mesa_26_4_1_ref": 0,
            "no_reference_yet": 0,
            "strict_validated": 0,
            "diagnostic_runs": 0,
            "reached_termination": 0,
            "within_numeric_tol": 0,
            "passing": 0,
            "tolerance_pass": 0,
            "unmeasured_pre_strict": 0,
            "bit_identical": 0,
            "declared_gaps": 0,
            "undeclared_failures": 0,
        }
        for s in case_manifest.VALID_SUITES
    }
    within_tol_non_pass: list[dict[str, str]] = []
    full_history_diffs: list[dict[str, Any]] = []
    for rec in records:
        sr = by_suite[rec.suite]
        sr["total"] += 1
        if rec.reference_status in ("mesa_26_4_1", "mesa_26_4_1_artifact"):
            sr["mesa_26_4_1_ref"] += 1
        elif rec.reference_status == "no_reference_yet":
            sr["no_reference_yet"] += 1
        within_tol = False
        if rec.executed:
            if rec.controls_ignored:
                sr["diagnostic_runs"] += 1
            else:
                sr["strict_validated"] += 1
        if rec.executed and rec.termination_matches:
            sr["reached_termination"] += 1
            if rec.is_within_tolerances:
                sr["within_numeric_tol"] += 1
                within_tol = True
        if rec.bit_identical is True:
            sr["bit_identical"] += 1
        if rec.verdict == "pass":
            sr["passing"] += 1
        elif rec.is_tolerance_pass:
            sr["tolerance_pass"] += 1
            if rec.known_gap_issue:
                sr["declared_gaps"] += 1
            within_tol_non_pass.append(
                {
                    "suite": rec.suite,
                    "case": rec.case,
                    "issue": rec.known_gap_issue or "",
                }
            )
        elif rec.verdict == "unmeasured (pre-strict)":
            sr["unmeasured_pre_strict"] += 1
        elif rec.verdict.startswith("declared gap"):
            sr["declared_gaps"] += 1
            if within_tol:
                within_tol_non_pass.append(
                    {
                        "suite": rec.suite,
                        "case": rec.case,
                        "issue": rec.known_gap_issue or "",
                    }
                )
        elif rec.is_undeclared_failure:
            sr["undeclared_failures"] += 1

        fc = rec.full_comparison
        if fc is not None and (
            fc.differing_columns or fc.first_diff is not None
        ):
            fd = fc.first_diff
            first_diff_info: dict[str, Any] | None = None
            if fd is not None:
                first_diff_info = {
                    "part": fd.part,
                    "kind": fd.kind,
                    "model_number": fd.model_number,
                    "column": fd.column,
                    "ulp_diff": fd.ulp_diff,
                }
            full_history_diffs.append(
                {
                    "suite": rec.suite,
                    "case": rec.case,
                    "verdict": rec.verdict,
                    "identical_cols": fc.identical_cols,
                    "total_ref_cols": fc.total_ref_cols,
                    "first_diff": first_diff_info,
                    "max_rel_diff_per_col": {
                        c: fc.max_rel_diff_per_col.get(c)
                        for c in fc.differing_columns
                    },
                    "max_abs_diff_per_col": {
                        c: fc.max_abs_diff_per_col.get(c)
                        for c in fc.differing_columns
                    },
                }
            )

    gaps_by_issue: dict[str, int] = {}
    for gspec in gaps_by_key.values():
        gaps_by_issue[gspec.issue] = gaps_by_issue.get(gspec.issue, 0) + 1

    fig_dir = hh_dir / "figures"
    fig_count = len(list(fig_dir.glob("*.png"))) if fig_dir.is_dir() else 0
    return {
        "by_suite": by_suite,
        "within_tol_non_pass": within_tol_non_pass,
        "full_history_diffs": full_history_diffs,
        "gaps_by_issue": dict(
            sorted(
                gaps_by_issue.items(), key=lambda kv: (-kv[1], int(kv[0][1:]))
            )
        ),
        "comparison_figures_count": fig_count,
    }


def collect_controls_summary(
    repo_root: pathlib.Path, mesa_dir: pathlib.Path | None
) -> list[dict[str, Any]]:
    """Parse control and default counts from ``defaults_diff_26_4_1.md``."""
    diff_md = (
        repo_root / "notes" / "audit" / "defaults_diff_26_4_1.md"
    ).read_text(encoding="utf-8")
    rows: list[dict[str, Any]] = []
    in_summary = False
    for line in diff_md.splitlines():
        if line.startswith("## Summary by Namelist"):
            in_summary = True
            continue
        if in_summary and line.startswith("## "):
            break
        if not in_summary or not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) == 8 and cols[1].isdigit():
            rows.append(
                {
                    "namelist": cols[0],
                    "upstream_scalars": int(cols[1]),
                    "matched_in_spyres": int(cols[2]),
                    "defaults_agree": int(cols[3]),
                    "value_mismatch": int(cols[4]),
                    "disabled_limit_none": int(cols[5]),
                    "skipped_unparseable_rust": int(cols[6]),
                    "unimplemented": int(cols[7]),
                }
            )
        elif len(cols) == 7 and cols[1].isdigit():
            rows.append(
                {
                    "namelist": cols[0],
                    "upstream_scalars": int(cols[1]),
                    "matched_in_spyres": int(cols[2]),
                    "defaults_agree": int(cols[3]),
                    "value_mismatch": int(cols[4]),
                    "disabled_limit_none": int(cols[5]),
                    "skipped_unparseable_rust": 0,
                    "unimplemented": int(cols[6]),
                }
            )
    if mesa_dir is not None and mesa_dir.is_dir():
        assign_re = re.compile(
            r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*="
        )
        for label, rel in (
            ("star &pgstar", "star/defaults/pgstar.defaults"),
            ("binary &pgbinary", "binary/defaults/pgbinary.defaults"),
        ):
            p = mesa_dir / rel
            if p.is_file():
                names = {
                    m.group(1).lower()
                    for raw in p.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines()
                    if (m := assign_re.match(raw.split("!")[0])) is not None
                }
                rows.append(
                    {
                        "namelist": label,
                        "upstream_scalars": len(names),
                        "matched_in_spyres": 0,
                        "defaults_agree": 0,
                        "value_mismatch": 0,
                        "disabled_limit_none": 0,
                        "skipped_unparseable_rust": 0,
                        "unimplemented": len(names),
                    }
                )
    return rows


def extract_rust_ignores_from_text(
    raw_text: str, rel: str
) -> list[dict[str, str]]:
    """Extract ``#[ignore]`` and ``#[cfg_attr(..., ignore)]`` annotations."""
    return [
        {
            "location": f"{marker.file}:{marker.line}",
            "reason": marker.reason,
            "issues": ", ".join(marker.issues),
        }
        for marker in gap_markers.extract_rust_test_ignores(raw_text, rel)
    ]


def extract_py_decorator_skips_from_text(
    source: str, rel: str
) -> list[dict[str, str]]:
    """Extract ``@pytest.mark.{xfail,skip,skipif}`` decorators using ``ast``."""
    return [
        {
            "location": f"{marker.file}:{marker.line}",
            "reason": marker.reason,
            "issues": ", ".join(marker.issues),
        }
        for marker in gap_markers.extract_python_test_markers(source, rel)
    ]


def collect_ignored_and_skipped_tests(
    repo_root: pathlib.Path,
) -> dict[str, Any]:
    """Scan Rust ``#[ignore]`` and Python ``xfail``/``skip`` annotations."""
    rust_ignores: list[dict[str, str]] = []
    for rs_path in sorted((repo_root / "crates").rglob("*.rs")):
        rel = rs_path.relative_to(repo_root).as_posix()
        rust_ignores.extend(
            extract_rust_ignores_from_text(
                rs_path.read_text(encoding="utf-8"), rel
            )
        )

    py_skips: list[dict[str, str]] = []
    for root_sub in ("tests", "src/spyres"):
        for py_path in sorted((repo_root / root_sub).rglob("*.py")):
            if py_path.name == "conftest.py":
                continue
            rel = py_path.relative_to(repo_root).as_posix()
            py_skips.extend(
                extract_py_decorator_skips_from_text(
                    py_path.read_text(encoding="utf-8"), rel
                )
            )

    unlinked = [
        x["location"] for x in [*rust_ignores, *py_skips] if not x["issues"]
    ]
    return {
        "rust_ignore_count": len(rust_ignores),
        "rust_ignores": rust_ignores,
        "python_xfail_or_skip_count": len(py_skips),
        "python_skips": py_skips,
        "unlinked_locations": unlinked,
    }


def collect_test_taxonomy(
    repo_root: pathlib.Path,
    manifest: port_manifest.PortManifest | None = None,
) -> dict[str, Any]:
    """Collect W4 file-level taxonomy and listed routine oracle counts."""
    tax_path = repo_root / taxonomy_types.DEFAULT_TAXONOMY_REL
    if not taxonomy_types.has_test_taxonomy(tax_path):
        return {
            "total_files": 0,
            "total_tests": 0,
            "by_kind": {k: {"files": 0} for k in taxonomy_types.VALID_KINDS},
            "by_language": {
                lang: {"files": 0, "tests": 0}
                for lang in taxonomy_types.VALID_LANGUAGES
            },
            "mislabeled_count": 0,
            "mislabeled_files": [],
            "mapped_routines_total": 0,
            "listed_oracle_routines_total": 0,
            "listed_oracle_routines_pct": 0.0,
            "listed_oracle_routine_ids": [],
            "by_module": [],
        }
    taxonomy = taxonomy_types.load_test_taxonomy(tax_path)
    return test_taxonomy.summarize_test_taxonomy(repo_root, taxonomy, manifest)
