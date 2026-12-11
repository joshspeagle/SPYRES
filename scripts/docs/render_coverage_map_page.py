# SPDX-License-Identifier: GPL-3.0-or-later
"""Render or verify the public MkDocs port coverage map (`#142`, `#174`).

Builds `docs/benchmarks/coverage-map.md` deterministically from
`benchmarks/dashboard/port_manifest/`, `notes/audit/defaults_diff_26_4_1.md`
tables, `benchmarks/fortran_mesa/math_hex_vectors/mesa_26_4_1_math_vectors.txt`,
`benchmarks/history_harness/{case_manifest,known_gaps}.toml`, and
`notes/audit/coverage-map.md` (without volatile per-merge JSON snapshots).
Rendered into the documentation site at build time (`#1279`) and not committed.
"""

from __future__ import annotations

import pathlib
import re
import sys
from typing import Any

from spyres.testing.dashboard import _collect, _render
from spyres.testing.inventory import port_manifest

try:
    import _common
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import _common

GENERATED_COMMENT = _common.generated_comment(
    "scripts/docs/render_coverage_map_page.py", "#142, #174"
)
DEFAULT_OUTPUT = pathlib.Path("docs") / "benchmarks" / "coverage-map.md"
_PRE_AUDIT_DEFAULT_KEYS = ("PORTED", "PARTIAL", "STUB", "ABSENT")


def _count_math_vectors(repo_root: pathlib.Path) -> int:
    vec_path = (
        repo_root
        / "benchmarks"
        / "fortran_mesa"
        / "math_hex_vectors"
        / "mesa_26_4_1_math_vectors.txt"
    )
    if not vec_path.is_file():
        return 0
    return sum(
        1
        for line in vec_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith(("#", "["))
    )


def _parse_pre_audit_coverage(repo_root: pathlib.Path) -> dict[str, int]:
    audit_path = repo_root / "notes" / "audit" / "coverage-map.md"
    counts = dict.fromkeys(_PRE_AUDIT_DEFAULT_KEYS, 0)
    counts["denom_non_plot"] = 0
    if not audit_path.is_file():
        return counts

    in_totals = False
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## 8. Totals"):
            in_totals = True
            continue
        if in_totals and line.startswith("## "):
            break
        if not in_totals or not line.startswith("|"):
            continue
        if "share excluding plotting" in line:
            match = re.search(r"excluding plotting\s*\((\d+)\)", line)
            if match:
                counts["denom_non_plot"] = int(match.group(1))
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) == 4 and cols[0] in _PRE_AUDIT_DEFAULT_KEYS:
            if cols[1].isdigit():
                counts[cols[0]] = int(cols[1])
            if cols[0] == "ABSENT":
                raw_non_plot = cols[3].split("=")[0].strip()
                if raw_non_plot.isdigit():
                    counts["ABSENT"] = int(raw_non_plot)

    if counts["denom_non_plot"] == 0:
        counts["denom_non_plot"] = sum(
            counts[k] for k in _PRE_AUDIT_DEFAULT_KEYS
        )
    return counts


def _pct_rounded(part: int, whole: int) -> int:
    return round(100.0 * part / whole) if whole else 0


def render_coverage_map_markdown(repo_root: pathlib.Path) -> str:
    """Render deterministic Markdown for `docs/benchmarks/coverage-map.md`.

    Args:
        repo_root: Root directory of the `SPYRES` repository checkout.

    Returns:
        Deterministic UTF-8 Markdown document ending with a newline.
    """
    manifest = port_manifest.load_port_manifest(
        repo_root / "benchmarks" / "dashboard" / "port_manifest.toml"
    )
    mod_cov = _collect.collect_module_coverage(manifest, repo_root)
    modules: list[dict[str, Any]] = mod_cov["rows"]
    totals = _render._sum_rows(modules)
    core = _render._sum_rows(
        [r for r in modules if r["module"] in port_manifest.CORE_ENGINE_MODULES]
    )
    in_scope = _render._sum_rows(
        [
            r
            for r in modules
            if r["module"] not in port_manifest.DEFERRED_SCOPE_MODULES
        ]
    )
    deferred = _render._sum_rows(
        [
            r
            for r in modules
            if r["module"] in port_manifest.DEFERRED_SCOPE_MODULES
        ]
    )

    hh = _collect.collect_harness_summary(repo_root)
    hh_tot = _render._summarize_harness(hh["by_suite"])
    numerics = _collect.collect_numerics_and_module_verification(repo_root)
    math_vector_count = _count_math_vectors(repo_root)
    other_suites_total = sum(
        1 for item in numerics["modules"] if item["module"] != "math"
    )
    other_suites_verified = sum(
        1
        for item in numerics["modules"]
        if item["module"] != "math"
        and str(item["exact_strict_compared"]) not in {"0", "not yet measured"}
    )

    controls = _collect.collect_controls_summary(repo_root, None)
    star_ctrl = next(c for c in controls if c["namelist"] == "star &controls")
    job_ctrl = next(c for c in controls if c["namelist"] == "star &star_job")
    star_pct_unimp = (
        100.0 * star_ctrl["unimplemented"] / star_ctrl["upstream_scalars"]
    )
    job_pct_unimp = (
        100.0 * job_ctrl["unimplemented"] / job_ctrl["upstream_scalars"]
    )

    pre = _parse_pre_audit_coverage(repo_root)
    pre_den = pre["denom_non_plot"]
    bundled_loc = sum(
        int(r["upstream_lines"])
        for r in modules
        if r["module"] in port_manifest.BUNDLED_MODULES
    )
    plot_counts = mod_cov["plotting_panels"]

    def share(row: dict[str, Any], key: str, pct: str) -> str:
        return f"{int(row[key]):,} ({float(row[pct]):.1f}%)"

    c_app = f"{core['lines_applicable']:,}"
    c_full = share(core, "lines_full", "pct_full")
    c_ver = share(core, "lines_oracle_exact", "pct_oracle_exact")
    t_app = f"{totals['lines_applicable']:,}"
    t_full = share(totals, "lines_full", "pct_full")
    t_ver = share(totals, "lines_oracle_exact", "pct_oracle_exact")
    s_app = f"{in_scope['lines_applicable']:,}"
    s_full = share(in_scope, "lines_full", "pct_full")
    s_ver = share(in_scope, "lines_oracle_exact", "pct_oracle_exact")
    d_loc = f"{deferred['upstream_lines']:,}"
    d_routines = int(deferred.get("routines_deferred_scope", 0))
    na_routines = int(totals.get("routines_na", 0))
    na_lines = int(totals.get("lines_na", 0))
    s_unimp = (
        f"{star_ctrl['unimplemented']:,} / {star_ctrl['upstream_scalars']:,}"
    )
    j_unimp = (
        f"{job_ctrl['unimplemented']:,} / {job_ctrl['upstream_scalars']:,}"
    )

    lines: list[str] = [
        GENERATED_COMMENT,
        "# Upstream Port Coverage Map (MESA `26.4.1`)",
        "",
        "Routine- and line-level port tracking in "
        "`benchmarks/dashboard/port_manifest/` measures `SPYRES` against "
        f"**MESA release `{manifest.upstream_version}`** (commit "
        f"`{manifest.upstream_commit[:7]}`, archive MD5 "
        f"`{manifest.archive_md5}`), reconciled below with the pre-rebaseline "
        "structural audit in [`notes/audit/coverage-map.md`]"
        f"({_common.GH_BLOB}/notes/audit/coverage-map.md). Live per-commit "
        "Rust/Python line counts and test coverage appear in the "
        "[Live Progress & Verification Dashboard](progress-dashboard.md).",
        "",
        "Progress is tracked on the upstream MESA `26.4.1` routines of the "
        "[routine table](routine-table.md) "
        "(`scripts/dashboard/build_routine_table.py`), never by written Rust "
        "or Python lines and never by a hand-set file status (`#174`). "
        "Shares are of applicable routine lines: the own lines of every "
        "routine not declared N/A. A routine is ported in full when its "
        "`routine_map` counterpart passes the routine-map gate and it is "
        "not listed in `routine_map_partial`; the exact-oracle column counts "
        "full routines a verified 0-ULP oracle against a committed MESA "
        "`26.4.1` artifact covers.",
        "",
        "## Headline Coverage Reconciliation",
        "",
        "| Denominator Scope | Applicable Routine Lines | Ported in Full | "
        "Exact MESA `26.4.1` Oracle | Notes |",
        "| :--- | ---: | ---: | ---: | :--- |",
        (
            f"| Core engines (`star` + `star_data` + `binary` + `astero`) | "
            f"{c_app} | {c_full} | {c_ver} | "
            f"`{core['lines_partial']:,}` lines in partially ported "
            "routines |"
        ),
        (
            f"| All `{len(modules)}` MESA `26.4.1` modules (incl. `gyre`, "
            "`adipls`, `stella`, `plotting`) | "
            f"{t_app} | {t_full} | {t_ver} | "
            "Full upstream MESA denominator (`notes/SCOPE.md`) |"
        ),
        (
            "| In-scope `v0.1.0` modules (every module but `stella`, "
            "`#172`) | "
            f"{s_app} | {s_full} | {s_ver} | "
            f"Excludes deferred `stella` (`{d_loc}` LOC); `plotting` "
            "routines are N/A |"
        ),
        (
            "| Deferred post-`v0.1.0` scope (`stella`, `#172`) | "
            f"{d_loc} (`{d_routines:,}` routines) | 0 (0.0%) | 0 (0.0%) | "
            "In-scope post-`v0.1.0` target (`deferred_scope`); never N/A "
            "or unmapped |"
        ),
        (
            "| Out-of-scope N/A routines (`port_status_na/`) | "
            f"{na_lines:,} routine lines (`{na_routines:,}` routines) | "
            "N/A | N/A | "
            "`plotting` (`#173`), `const` init, `star_data` globals, and "
            "Fortran I/O/debug |"
        ),
        (
            "| Pre-rebaseline non-plotting `star`+`binary`+`astero` audit "
            f"(`0b2e6bb`) | {pre_den:,} | {pre['PORTED']:,} `PORTED` "
            f"({_pct_rounded(pre['PORTED'], pre_den)}%) / "
            f"{pre['PARTIAL']:,} `PARTIAL` "
            f"({_pct_rounded(pre['PARTIAL'], pre_den)}%) | "
            "not compared pre-audit | "
            f"`{_pct_rounded(pre['STUB'], pre_den)}%` `STUB` "
            f"({pre['STUB']:,} LOC), "
            f"`{_pct_rounded(pre['ABSENT'], pre_den)}%` `ABSENT` "
            f"({pre['ABSENT']:,} LOC) |"
        ),
        (
            "| `math` strict-mode scalar vectors (`#165`) | "
            f"{math_vector_count:,} vectors | "
            f"{numerics['strict_kernels_bit_identical']} | "
            "None against MESA: "
            f"{numerics['strict_cross_machine_identical']} | "
            f"{other_suites_verified} / {other_suites_total} remaining module "
            "suites with MESA reference evidence in `port_manifest/` |"
        ),
        (
            f"| End-to-end `test_suite` cases | {hh_tot['total']} cases | "
            f"{hh_tot['total']} in manifest | "
            f"**{hh_tot['passing']} / {hh_tot['total']}** passing | "
            f"{hh_tot['tolerance_pass']} tolerance pass, "
            f"{hh_tot['declared_gaps']} declared gaps, "
            f"{hh_tot['unmeasured_pre_strict']} unmeasured pre-strict, "
            f"{hh_tot['no_reference_yet']} `no_reference_yet` |"
        ),
        "",
        f"## Per-Module Port Status (`{len(modules)}` MESA `26.4.1` Modules)",
        "",
        "| Module | Upstream LOC | Applicable Routine Lines | "
        "Lines Full | Lines Partial | Lines Exact Oracle | "
        "Deferred Routines (#172) | N/A Routines | % Full | "
        "% Exact Oracle |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: |",
    ]

    def module_row(label: str, row: dict[str, Any]) -> str:
        return (
            f"| {label} | {row['upstream_lines']:,} | "
            f"{row['lines_applicable']:,} | {row['lines_full']:,} | "
            f"{row['lines_partial']:,} | {row['lines_oracle_exact']:,} | "
            f"{row['routines_deferred_scope']:,} | {row['routines_na']:,} | "
            f"{row['pct_full']:.1f}% | {row['pct_oracle_exact']:.1f}% |"
        )

    lines.extend(module_row(f"`{row['module']}`", row) for row in modules)

    lines.extend(
        [
            module_row("**Core Engine Subtotal**", core),
            module_row("**In-Scope v0.1.0 Subtotal (excl. #172)**", in_scope),
            module_row(f"**All {len(modules)} Modules Total**", totals),
            "",
            "## Namelist Controls & Defaults Alignment",
            "",
            "Compared against MESA `26.4.1` `.defaults` schemas, "
            f"**{s_unimp}** `&controls` keys (`{star_pct_unimp:.1f}%`) "
            f"and **{j_unimp}** `&star_job` keys (`{job_pct_unimp:.1f}%`) "
            "are currently unimplemented (details in "
            "[`notes/audit/defaults_diff_26_4_1.md`]"
            f"({_common.GH_BLOB}/notes/audit/defaults_diff_26_4_1.md); "
            "loud rejection of unsupported keys is tracked in `#147` and "
            "default alignment in `#149`):",
            "",
            "| Namelist | Upstream Scalars | Matched in SPYRES | "
            "Defaults Agree | Value Mismatch | Disabled (`none`/limit) | "
            "Non-Scalar Rust | Unimplemented |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for ctrl in controls:
        lines.append(
            f"| `{ctrl['namelist']}` | {ctrl['upstream_scalars']:,} | "
            f"{ctrl['matched_in_spyres']:,} | {ctrl['defaults_agree']:,} | "
            f"{ctrl['value_mismatch']:,} | {ctrl['disabled_limit_none']:,} | "
            f"{ctrl.get('skipped_unparseable_rust', 0):,} | "
            f"{ctrl['unimplemented']:,} |"
        )

    lines.extend(
        [
            "",
            "## Key Structural & Physics Gaps "
            f"(`{hh_tot['passing']} / {hh_tot['total']}` Strict Passes, "
            f"`{hh_tot['declared_gaps']}` Declared Gaps)",
            "",
            "- **Model Construction & Relaxation (`#154`, `#150`)**: "
            "Multi-step `relax.f90` and `create_initial_model.f90` operations "
            "(`#154`) and upstream binary `.photo` compatibility (`#150`) "
            "remain unported; current `.photo` byte round-trips validate "
            "internal continuation consistency only.",
            "- **Silent Inlist Drops & Default Mismatches (`#147`, `#149`)**: "
            "Existing parsers silently ignore unimplemented namelist keys or "
            "map unknown option strings (`mlt_option`, `atm_option`, "
            "`screening_mode`) onto defaults instead of failing loudly.",
            "- **In-Library Per-Case Extras Removed (`#148`)**: In-library "
            "`Tier1..Tier5` test-case extras and fabricated ZAMS/gravity/"
            "opacity overrides have been deleted from library crates; upstream "
            "`run_star_extras.f90` and `run_binary_extras.f90` callbacks now "
            "live strictly in `tests/case_extras/`.",
            "- **Solver Control, Remeshing, Mixing & Transport "
            "(`#152`-`#162`)**: Upstream Newton retry scheduling, "
            "`mesh_adjust.f90` zoning, convective premixing, predictive "
            "mixing, Burgers diffusion, monochromatic radiative levitation "
            "(`op_radacc`), shellular rotation variables, and coupled binary "
            "stepping remain partial or without reference evidence.",
            "- **Bundled Codes & Plotting (`#170`-`#173`)**: Upstream `GYRE`, "
            f"`ADIPLS`, and `STELLA` (`{bundled_loc:,}` combined upstream LOC) "
            "are the bundled codes: `GYRE` and `ADIPLS` are partly ported to "
            "Safe Rust (`spyres-gyre`, `spyres-adipls`; per-routine "
            "status in [Module Scorecard](module-scorecard.md)), while "
            "`STELLA` follows "
            "`v0.1.0` (`#172`) as deferred in-scope work (`deferred_scope`, "
            "neither N/A nor unmapped), and `spyres.plotting` (`#173`) "
            "replaces upstream PGPLOT/PGSTAR/PGBINARY (`N/A` in "
            "`port_status_na/`) with "
            f"`{plot_counts['spyres_plot_builders']}` Matplotlib builders "
            f"against `{plot_counts['upstream_panel_modules']}` upstream "
            "`PGSTAR`/`PGBINARY` panel modules.",
            "- **Derived JAX Engine Twins (`#166`)**: Python/JAX kernels under "
            "`src/spyres/{star,binary,astero}` are frozen from new engine "
            "feature additions until canonical Safe Rust `strict` mode "
            "clears the MESA `26.4.1` trajectory harness.",
            "",
            "## Reading `port_manifest/` in Python",
            "",
            "```python",
            "from spyres.testing.harness import case_manifest",
            "from spyres.testing.inventory import port_manifest",
            "",
            "m = port_manifest.load_port_manifest_from_repo(",
            "    case_manifest.repo_root()",
            ")",
            'assert m.upstream_version == "r26.4.1"',
            "n_partial = sum(len(e.routine_map_partial) for e in m.entries)",
            'print("Routines listed as partially ported:", n_partial)',
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `docs/benchmarks/coverage-map.md`.

    Args:
        argv: Optional argument list overriding `sys.argv[1:]`.

    Returns:
        Exit status code (`0` when rendered or matching under `--check`).
    """
    return _common.run_render_cli(
        argv=argv,
        description="Render or check docs/benchmarks/coverage-map.md.",
        default_rel_output=DEFAULT_OUTPUT,
        render_fn=render_coverage_map_markdown,
        regen_cmd="python scripts/docs/render_coverage_map_page.py",
        check_ok_msg=(
            "OK: {out_path} matches port_manifest/, harness inputs, and "
            "audit defaults."
        ),
        allow_uncommitted=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
