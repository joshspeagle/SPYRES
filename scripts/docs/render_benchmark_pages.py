# SPDX-License-Identifier: GPL-3.0-or-later
"""Render MESA `26.4.1` benchmark scorecards and overview (`#146`).

Builds the two public benchmark Markdown pages (`overview.md` and
`kernel-scorecards.md`) deterministically from committed raw captures under
`benchmarks/raw/26.4.1/` using `scripts/docs/raw_benchmarks.py`.
"""

from __future__ import annotations

import argparse
import difflib
import pathlib
import sys
from collections.abc import Callable
from typing import cast

from spyres.testing.harness import report_inventory, report_json

try:
    import _common
    import raw_benchmarks
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import _common
    import raw_benchmarks

DEFAULT_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_REL = "scripts/docs/render_benchmark_pages.py"
GENERATED_COMMENT = _common.generated_comment(SCRIPT_REL, "#146")

_COMPARATOR_LABELS: dict[str, str] = {
    "mesa_26_4_1_all_stages": "MESA `r26.4.1` (all stages)",
    "mesa_26_4_1_stages_0_1_reference_fortran_stages_2_3": (
        "MESA `r26.4.1` (0-1) / Ref. Fortran (2-3)"
    ),
    "hybrid_mesa_helpers_and_reference_fortran": "Ref. Fortran (hybrid)",
    "standalone_reference_fortran_non_mesa": "Ref. Fortran (non-MESA)",
}


def _fmt_med(timing: raw_benchmarks.StageTiming) -> str:
    return f"`{timing.median_us:.2f}`"


def _rel_diff(lhs: float, rhs: float) -> float:
    denom = abs(rhs)
    if denom == 0.0:
        return abs(lhs - rhs)
    return abs(lhs - rhs) / denom


#: Largest relative rounding error of a checksum printed with 9 significant
#: digits. Differences between a printed Fortran or Rust checksum and a
#: full-precision one cannot be resolved below this.
PRINT_ROUNDING_9_DIGITS = 5.0e-9


def _printed_checksum_range(
    suite: raw_benchmarks.RawBenchmarkSuite, wave: str
) -> tuple[float, float]:
    """Smallest and largest relative difference, over every workload and
    size of ``wave``, between the printed Rust and Fortran checksums."""
    diffs = [
        _rel_diff(suite.rust[key].checksum, f_rec.checksum)
        for key, f_rec in suite.fortran.items()
        if f_rec.wave == wave and key in suite.rust
    ]
    return min(diffs), max(diffs)


def _fmt_factor_or_pct(rel: float) -> str:
    """Format a relative difference as a percentage, or as a factor when
    it exceeds 100%."""
    if rel > 1.0:
        return f"a factor of `{1.0 + rel:.1f}`"
    return f"`{100.0 * rel:.2f}%`"


def _provenance_bullets(
    suite: raw_benchmarks.RawBenchmarkSuite,
) -> list[str]:
    prov = suite.provenance
    hw = cast(dict[str, object], prov["hardware"])
    tc = cast(dict[str, object], prov["toolchains"])
    comp = cast(dict[str, object], prov["comparators"])
    m_all = len(cast(list[object], comp["mesa_26_4_1_all_stages"]))
    m_mix = len(
        cast(
            list[object],
            comp["mesa_26_4_1_stages_0_1_reference_fortran_stages_2_3"],
        )
    )
    m_hyb = len(
        cast(
            list[object],
            comp["hybrid_mesa_helpers_and_reference_fortran"],
        )
    )
    m_non = len(
        cast(list[object], comp["standalone_reference_fortran_non_mesa"])
    )
    m_sup = m_hyb + m_non
    base_sha = str(
        prov.get("spyres_base_commit", prov.get("flexmesa_base_commit", ""))
    )[:7]
    rerun_utc = str(prov["fortran_wave3b_wave4_clean_rerun_utc"])
    ci_flag = str(prov["ci_continuous_verification"]).lower()
    return [
        (
            "- **Raw archive**: `benchmarks/raw/26.4.1/` (`provenance.json`, "
            "`fortran_wave*.txt`, `rust_waves_1_to_5.txt`, "
            "`python_waves_1_to_5.json`)."
        ),
        (
            f"- **Capture timestamp (UTC)**: `{prov['date_utc']}` (with clean "
            "`fortran_wave3b.txt` and `fortran_wave4.txt` rerun from a "
            f"relative `MESA_DIR` layout at `{rerun_utc}` on base commit "
            f"`{base_sha}`)."
        ),
        (
            f"- **Continuous verification**: `ci_continuous_verification = "
            f"{ci_flag}` (CI builds and tests Safe Rust and PyO3 without a "
            "MESA installation, so the Fortran comparators run offline on a "
            "workstation)."
        ),
        (
            f"- **Host hardware**: `{hw['cpu_model']}` ({hw['logical_cores']} "
            f"logical cores, `OMP_NUM_THREADS={tc['omp_num_threads']}`, "
            f"`RAYON_NUM_THREADS={tc['rayon_max_threads']}`), `{hw['os']}`."
        ),
        (
            f"- **Toolchains**: MESA `{tc['mesa_release']}`, SDK "
            f"`{tc['mesa_sdk']}`, `{tc['gfortran']}` "
            f"(`{tc['fortran_fflags']}`), `{tc['rustc']}`, `{tc['python']}`."
        ),
        (
            f"- **Workload taxonomy (`{comp['total_workloads']}` archived "
            f"captures; `{m_all + m_mix}` MESA-anchored workloads surfaced "
            f"below)**: `{m_all}` full MESA `r26.4.1` workloads, `{m_mix}` "
            "mixed MESA `0-1` / Ref. Fortran `2-3` workloads (`auto_diff`, "
            f"`mtx_tridiag`, `chem_comp`), and `{m_sup}` supplementary "
            "Reference-Fortran captures in `benchmarks/raw/26.4.1/` excluded "
            "from these CPU scorecards."
        ),
    ]


def _render_scorecard_table(
    suite: raw_benchmarks.RawBenchmarkSuite,
    rows: list[tuple[str, str, int]],
    *,
    fortran_col_prefix: str,
    pyo3_mode: str,
) -> list[str]:
    lines = [
        (
            f"| Workload | Comparator | {fortran_col_prefix} 1t Stage 2 "
            f"($\\mu\\mathrm{{s}}$) | {fortran_col_prefix} 4t Stage 3 "
            "($\\mu\\mathrm{s}$) | Safe Rust 1t Stage 2 "
            "($\\mu\\mathrm{s}$) | Safe Rust 4t Stage 3 "
            "($\\mu\\mathrm{s}$) | PyO3 "
            f"{pyo3_mode} ($\\mu\\mathrm{{s}}$) | "
            f"{fortran_col_prefix} Checksum | Safe Rust Checksum | Rel. Diff |"
        ),
        (
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: |"
        ),
    ]
    for wl, desc, nz in rows:
        f_rec = suite.get("fortran", wl, nz)
        r_rec = suite.get("rust", wl, nz)
        p_rec = suite.get("python", wl, nz)
        if pyo3_mode == "Best":
            pyo3_val = min(p_rec.stage0.median_us, p_rec.stage1.median_us)
        elif pyo3_mode == "1t Stage 0":
            pyo3_val = p_rec.stage0.median_us
        else:
            pyo3_val = p_rec.stage1.median_us
        rel = _rel_diff(r_rec.checksum, f_rec.checksum)
        comp_lbl = _COMPARATOR_LABELS[suite.comparator_kind[wl]]
        lines.append(
            f"| `{wl}` ({desc}) | {comp_lbl} | {_fmt_med(f_rec.stage2)} | "
            f"{_fmt_med(f_rec.stage3)} | {_fmt_med(r_rec.stage2)} | "
            f"{_fmt_med(r_rec.stage3)} | `{pyo3_val:.2f}` | "
            f"`{f_rec.checksum:.8e}` | `{r_rec.checksum:.8e}` | "
            f"`{rel:.2e}` |"
        )
    return lines


def _render_kernel_scorecards(
    suite: raw_benchmarks.RawBenchmarkSuite,
    _repo_root: pathlib.Path,
) -> str:
    bc = suite.fortran_bcyclic[4096]
    f_w4_rem = suite.get("fortran", "star_remesh", 1024)
    r_w4_rem = suite.get("rust", "star_remesh", 1024)
    f_w4_newt = suite.get("fortran", "star_newton_step", 1024)
    r_w4_newt = suite.get("rust", "star_newton_step", 1024)
    p_w4_newt = suite.get("python", "star_newton_step", 1024)
    f_w4_hyd = suite.get("fortran", "star_hydro_eqns", 1024)
    r_w4_hyd = suite.get("rust", "star_hydro_eqns", 1024)
    f_w4_mic = suite.get("fortran", "star_micro_vars", 1024)
    r_w4_mic = suite.get("rust", "star_micro_vars", 1024)
    f_w4_evo = suite.get("fortran", "star_evolve_step", 1024)
    r_w4_evo = suite.get("rust", "star_evolve_step", 1024)
    f_i2d = suite.get("fortran", "interp_2d", 4096)
    r_i2d = suite.get("rust", "interp_2d", 4096)
    f_tri = suite.get("fortran", "mtx_tridiag", 4096)
    r_tri = suite.get("rust", "mtx_tridiag", 4096)
    f_fe56 = suite.get("fortran", "ion_fe56", 4096)
    r_fe56 = suite.get("rust", "ion_fe56", 4096)
    p_fe56 = suite.get("python", "ion_fe56", 4096)
    raw_url = (
        "https://github.com/joshspeagle/SPYRES/tree/main/benchmarks/raw/26.4.1"
    )
    rel_mic = _rel_diff(r_w4_mic.checksum, f_w4_mic.checksum)
    rel_hyd = _rel_diff(r_w4_hyd.checksum, f_w4_hyd.checksum)
    rel_newt = _rel_diff(r_w4_newt.checksum, f_w4_newt.checksum)
    rel_evo = _rel_diff(r_w4_evo.checksum, f_w4_evo.checksum)
    w1_max_rf = _printed_checksum_range(suite, "wave1")[1]
    w3_max_rf = max(
        _printed_checksum_range(suite, "wave3a")[1],
        _printed_checksum_range(suite, "wave3b")[1],
    )

    lines: list[str] = [
        GENERATED_COMMENT,
        "",
        "# Kernel Performance Scorecards (MESA `r26.4.1`)",
        "",
        (
            "These CPU scorecards report the Fortran and Safe Rust / PyO3 "
            "measurements in the committed MESA `r26.4.1` raw captures in "
            f"[`benchmarks/raw/26.4.1/`]({raw_url}). All Rust numbers were "
            "recorded in `NumericsMode::Strict` (`crlibm` elementary "
            "functions, no FMA contraction); see "
            "`notes/audit/fast_vs_strict.md` for `fast` vs. `strict` "
            "scaling (`#165`)."
        ),
        "",
        "## Provenance & Stage Semantics",
        "",
        *_provenance_bullets(suite),
        "",
        "Each workload reports medians in microseconds ($\\mu\\mathrm{s}$):",
        "",
        (
            "1. **Stage 0**: 1-thread baseline (`gfortran -O2`, Safe Rust "
            "`--release` strict mode, and 1-thread `spyres._rust` PyO3)."
        ),
        (
            "2. **Stage 1**: 1-thread contiguous Structure-of-Arrays (SoA) "
            "loops in Fortran and Rust, and 4-thread `rayon` `spyres._rust` "
            "PyO3 in Python."
        ),
        (
            "3. **Stage 2**: 1-thread hoisted/fused loops in Fortran and Rust "
            "(using Reference Fortran loops on `auto_diff`, `mtx_tridiag`, "
            "and `chem_comp`)."
        ),
        (
            "4. **Stage 3**: 4-thread OpenMP (`OMP_NUM_THREADS=4`) in Fortran "
            "and 4-thread `rayon` in Safe Rust."
        ),
        "",
        "---",
        "",
        (
            "## 1. Foundational Numerics, Splines, Neutrinos & Convection "
            "($N_{\\mathrm{zones}} = 4096$)"
        ),
        "",
        (
            "Three caveats apply to the foundational numerics and convection "
            "workloads at $N_{\\mathrm{zones}} = 4096$:"
        ),
        "",
        (
            "- **Mixed comparators**: `auto_diff` (`eval_autodiff_fused`) "
            "and `mtx_tridiag` (`fast_block_thomas_solve`) Stages 2-3 time "
            "Reference Fortran loops rather than MESA library routines; "
            "MESA's single-matrix `bcyclic_dble_decsolblk` 4096-zone "
            f"timing is `{bc.t1_median_us:.2f} us` (1t) and "
            f"`{bc.t4_median_us:.2f} us` (4t OpenMP)."
        ),
        (
            "- **Workloads where Fortran is faster**: At 4 threads, Fortran "
            "MESA outperforms Safe Rust on `interp_2d` "
            f"(`{f_i2d.stage3.median_us:.2f} us` vs. "
            f"`{r_i2d.stage3.median_us:.2f} us`), and Reference Fortran batch "
            "Thomas outperforms Safe Rust on `mtx_tridiag` "
            f"(`{f_tri.stage3.median_us:.2f} us` vs. "
            f"`{r_tri.stage3.median_us:.2f} us`)."
        ),
        (
            "- **Checksum precision**: Fortran and Safe Rust print 9 "
            "significant digits, and every printed checksum across these six "
            "foundational workloads agrees (maximum relative difference "
            f"`{w1_max_rf:.2e}`, within `{PRINT_ROUNDING_9_DIGITS:.0e}` "
            "9-digit print rounding)."
        ),
        "",
        *_render_scorecard_table(
            suite,
            [
                ("auto_diff", "hyperdual", 4096),
                ("interp_2d", "bicubic", 4096),
                ("neu", "Itoh 5-channel", 4096),
                ("mtx_tridiag", "$5 \\times 5$ block", 4096),
                ("turb_mlt", "Cox MLT", 4096),
                ("turb_tdc", "Kuhfuss TDC", 4096),
            ],
            fortran_col_prefix="Fortran",
            pyo3_mode="Best",
        ),
        "",
        "---",
        "",
        (
            "## 2. Atomic Composition, Ionization & Synthetic Photometry "
            "($N_{\\mathrm{zones}} = 4096$)"
        ),
        "",
        (
            "Stage 2/3 `chem_comp` Fortran timings run the hoisted Reference "
            "Fortran loop (`eval_comp_hoisted`). At 4 threads on `ion_fe56`, "
            f"Fortran MESA (`{f_fe56.stage3.median_us:.2f} us`) is faster than "
            f"Safe Rust Stage 3 (`{r_fe56.stage3.median_us:.2f} us`) and PyO3 "
            f"Stage 1 (`{p_fe56.stage1.median_us:.2f} us`)."
        ),
        "",
        *_render_scorecard_table(
            suite,
            [
                ("chem_comp", "$\\bar{A}, \\bar{Z}, Y_e$", 4096),
                ("ion_fe56", "$\\mathrm{Fe}^{56}$ in $\\mathrm{He}^4$", 4096),
                ("ion_4d", "4D partial ion.", 4096),
                ("colors_sed", "Kurucz + $UBVRI$", 4096),
            ],
            fortran_col_prefix="Fortran",
            pyo3_mode="4t Stage 1",
        ),
        "",
        "---",
        "",
        (
            "## 3. Equations of State, Opacity, Networks & Atmospheres "
            "($N_{\\mathrm{zones}} = 4096$)"
        ),
        "",
        (
            "All nine EOS, opacity, reaction-network, and atmosphere "
            "workloads invoke compiled MESA `r26.4.1` subroutines in every "
            "Fortran stage and match printed 9-digit checksums between "
            f"Fortran and Safe Rust (maximum relative difference "
            f"`{w3_max_rf:.2e}`)."
        ),
        "",
        *_render_scorecard_table(
            suite,
            [
                ("eos_ideal", "neutral + rad", 4096),
                ("eos_helm", "Timmes & Swesty", 4096),
                ("eos_pc", "Potekhin-Chabrier", 4096),
                ("eos_skye", "3rd-order AD", 4096),
                ("eos_4d", "`OPAL`/`FreeEOS`", 4096),
                ("kap_fixed", "rad + cond", 4096),
                ("rates_screen", "REACLIB", 4096),
                ("net_eval", "`basic.net` + $J$", 4096),
                ("atm_table", "2D bicubic", 4096),
            ],
            fortran_col_prefix="MESA",
            pyo3_mode="4t Stage 1",
        ),
        "",
        "---",
        "",
        (
            "## 4. 1D Stellar Structure, Henyey Solver & Evolution "
            "($N_{\\mathrm{zones}} = 1024$)"
        ),
        "",
        (
            "All five 1D stellar-structure workloads below run post-`51e1adc` "
            "(`need_to_setvars = .true.`), but **do not yet match MESA "
            "`26.4.1` numerically or execute equal work scope**:"
        ),
        "",
        (
            "- **Workloads where Fortran is faster**: At 4 threads, MESA "
            "`r26.4.1` outperforms Safe Rust on `star_hydro_eqns` "
            f"(`{f_w4_hyd.stage3.median_us:.2f} us` vs. "
            f"`{r_w4_hyd.stage3.median_us:.2f} us`) and `star_newton_step` "
            f"(`{f_w4_newt.stage3.median_us:.2f} us` vs. "
            f"`{r_w4_newt.stage3.median_us:.2f} us`). The `star_remesh` "
            f"timings (`{f_w4_rem.stage3.median_us:.2f} us` Fortran vs. "
            f"`{r_w4_rem.stage3.median_us:.2f} us` Rust 4t / "
            f"`{r_w4_rem.stage2.median_us:.2f} us` 1t Stage 2) are not a "
            "like-for-like comparison: the Fortran stage times only "
            "`set_mesh_function_data`, the Rust stage the whole "
            "`do_adjust_mesh`."
        ),
        (
            "- **PyO3 `star_newton_step` Stage 0 mismatch**: Python Stage 0 "
            f"PyO3 (`{p_w4_newt.stage0.median_us:.2f} us`) times only the "
            "`bcyclic` linear solve without calling `eval_equations`."
        ),
        (
            "- **Checksum discrepancies (`1024` zones)**: `star_micro_vars` "
            f"differs by `{rel_mic:.2e}`, `star_hydro_eqns` by "
            f"`{rel_hyd:.2e}`, `star_newton_step` by `{rel_newt:.2%}`, "
            f"`star_evolve_step` by `{rel_evo:.2e}` (comparing Fortran "
            "`dt = 100 s` in `do_struct_burn_mix` against Rust `base.dt`, "
            "and Fortran's `8`-zone pre-flight check logs "
            "`hydro_solver_step returned ierr -1`), and `star_remesh` "
            "mismatches between Fortran `set_mesh_function_data` "
            f"(`{f_w4_rem.checksum:.8e}`) and Rust `do_adjust_mesh` "
            f"(`{r_w4_rem.checksum:.8e}`)."
        ),
        "",
        *_render_scorecard_table(
            suite,
            [
                ("star_micro_vars", "EOS/kap/net/MLT", 1024),
                ("star_hydro_eqns", "residuals + $J$", 1024),
                ("star_newton_step", "Henyey solve", 1024),
                ("star_remesh", "unequal work", 1024),
                ("star_evolve_step", "unequal `dt`", 1024),
            ],
            fortran_col_prefix="MESA",
            pyo3_mode="1t Stage 0",
        ),
        "",
    ]
    return "\n".join(lines)


def _baseline_counts(
    repo_root: pathlib.Path,
) -> tuple[int, int, int, int, int, int]:
    hh_dir = repo_root / "benchmarks" / "history_harness"
    manifest, gaps, records = report_inventory.build_manifest_inventory_records(
        manifest_path=hh_dir / "case_manifest.toml",
        known_gaps_path=hh_dir / "known_gaps.toml",
        baseline_json_path=hh_dir / "baseline_run_26_4_1.json",
    )
    summary = report_json.summarize_records(manifest, records, gaps)
    total_cases = int(summary["total_cases"])
    declared_gaps = int(summary["declared_known_gaps"])
    passing = int(summary["passing_mesa_26_4_1"])
    tolerance_passing = int(summary.get("tolerance_passing_mesa_26_4_1", 0))
    unmeasured = int(summary.get("unmeasured_pre_strict", 0))
    awaiting = int(summary["reference_none_yet"])
    return (
        passing,
        tolerance_passing,
        declared_gaps,
        unmeasured,
        awaiting,
        total_cases,
    )


def _render_overview(
    suite: raw_benchmarks.RawBenchmarkSuite,
    repo_root: pathlib.Path,
) -> str:
    (
        passing,
        tolerance_passing,
        declared_gaps,
        unmeasured,
        awaiting,
        total_cases,
    ) = _baseline_counts(repo_root)

    rep_rows: list[tuple[str, str, int, str]] = [
        (
            "Turbulent Convection",
            "turb_tdc",
            4096,
            "MESA `set_TDC`; scalar `f64` root + IFT (`DualOrder1<6>`)",
        ),
        (
            "Mixing Length Theory",
            "turb_mlt",
            4096,
            "MESA `set_MLT`; closed-form cubic root + IFT tangents",
        ),
        (
            "Synthetic Photometry",
            "colors_sed",
            1024,
            "MESA `colors`; 32-gather stencil + precomputed Simpson weights",
        ),
        (
            "Model Atmospheres",
            "atm_table",
            4096,
            "MESA `atm_eval_table`; pre-validated bicubic spline lookup",
        ),
        (
            "4D Tabulated EOS",
            "eos_4d",
            4096,
            "MESA `eosDT_get`; sorted `patch_lut` + stack 16-channel blend",
        ),
        (
            "Analytical `Skye` EOS",
            "eos_skye",
            4096,
            "MESA `eosDT_get_component`; `OnceLock<NuclideCatalog>` + AD",
        ),
        (
            "Nuclear Networks",
            "net_eval",
            4096,
            "MESA `net_get`; `real(qp)` sums + thread-local buffers",
        ),
        (
            "2D Bicubic Spline",
            "interp_2d",
            4096,
            (
                "MESA `interp_evbicub_db`; Fortran 4t faster; printed "
                "checksums identical"
            ),
        ),
        (
            "1D Hydro Equations",
            "star_hydro_eqns",
            1024,
            "MESA `eval_equ`; Fortran 4t faster; `1.60e-5` checksum diff",
        ),
        (
            "1D Stellar Evolution",
            "star_evolve_step",
            1024,
            "Unequal `dt = 100 s` vs `base.dt`; checksum diff `7.48e-6`",
        ),
    ]

    rep_table = [
        (
            "| Physics Domain | Workload ($N_{\\mathrm{zones}}$) | "
            "Comparator | Comparator 4t ($\\mu\\mathrm{s}$) | Safe Rust 4t "
            "($\\mu\\mathrm{s}$) | Scope & Result Notes |"
        ),
        "| :--- | :--- | :--- | ---: | ---: | :--- |",
    ]
    for domain, wl, nz, note in rep_rows:
        f = suite.get("fortran", wl, nz)
        r = suite.get("rust", wl, nz)
        comp_lbl = _COMPARATOR_LABELS[suite.comparator_kind[wl]]
        rust_ratio = f.stage3.median_us / r.stage3.median_us
        rep_table.append(
            f"| **{domain}** | `{wl}` (`{nz}`) | {comp_lbl} | "
            f"`{f.stage3.median_us:.2f}` | "
            f"`{r.stage3.median_us:.2f}` (`{rust_ratio:.2f}x`) | {note} |"
        )

    micro_diffs = [
        _rel_diff(suite.rust[key].checksum, f_rec.checksum)
        for key, f_rec in suite.fortran.items()
        if f_rec.wave in ("wave1", "wave2", "wave3a", "wave3b")
        and key in suite.rust
    ]
    max_micro_rf = max(micro_diffs)

    lines: list[str] = [
        GENERATED_COMMENT,
        "",
        "# Verification & Benchmarks Overview",
        "",
        (
            "`SPYRES` compares its numerical kernels, microphysics "
            "evaluators, linear solvers, and stellar evolution drivers "
            "against upstream Fortran MESA (release `26.4.1`, commit "
            "`c8c2026`, Zenodo record `19722306`) across three CPU execution "
            "paths:"
        ),
        "",
        (
            "1. **Fortran Comparator (`gfortran -O2 -fopenmp`)**: Compiled "
            "against MESA `r26.4.1` static archives in "
            "`benchmarks/fortran_mesa/`. Across the `24` MESA-anchored "
            "workloads shown here, `21` call MESA subroutines in all stages "
            "and `3` call MESA in Stages 0-1 and Reference Fortran in "
            "Stages 2-3 (`auto_diff`, `mtx_tridiag`, `chem_comp`). (`4` "
            "supplementary standalone Reference-Fortran captures live in "
            "`benchmarks/raw/26.4.1/`.)"
        ),
        (
            "2. **Safe Rust (`crates/spyres-*`)**: Canonical implementation "
            "in `NumericsMode::Strict` (`crlibm`, no FMA contraction, "
            "4-thread `rayon` pool)."
        ),
        (
            "3. **Python / PyO3 (`spyres._rust`)**: C-contiguous "
            "`numpy.float64` bindings releasing the Python GIL."
        ),
        "",
        (
            f"The acceptance pass rate against MESA `26.4.1` references "
            f"currently stands at **{passing} / {total_cases} passing cases** "
            f"(`{tolerance_passing}` tolerance passes, `{declared_gaps}` "
            f"declared gaps, `{unmeasured}` unmeasured pre-strict, "
            f"`{awaiting}` awaiting reference runs; see "
            "[Declared Known Gaps](known-gaps.md) and "
            "[Port Coverage Map](coverage-map.md))."
        ),
        "",
        "---",
        "",
        "## Provenance & Representative MESA `r26.4.1` Timings",
        "",
        *_provenance_bullets(suite),
        "",
        (
            f"- **Checksum accounting**: Across all `{len(micro_diffs)}` "
            "`(workload, N_zones)` operating points spanning numerics, "
            "convection, composition, photometry, EOS, opacity, reaction "
            "networks, and atmospheres, Safe Rust and Fortran agree across "
            f"all 9 printed significant digits (maximum relative difference "
            f"`{max_micro_rf:.2e}`, within `{PRINT_ROUNDING_9_DIGITS:.0e}` "
            "9-digit print formatting). The five 1D stellar-structure "
            "workloads diverge across all three sizes (`"
            f"{_printed_checksum_range(suite, 'wave4')[0]:.2e}` to "
            f"{_fmt_factor_or_pct(_printed_checksum_range(suite, 'wave4')[1])}"
            "; `star_remesh` stages also time different work)."
        ),
        (
            "- **Cases where Fortran is faster**: At 4 threads, Fortran is "
            "faster than Safe Rust on `interp_2d`, `mtx_tridiag` (batch "
            "Thomas), `ion_fe56`, `star_hydro_eqns`, and `star_newton_step`. "
            "`star_remesh` is not listed either way: its Fortran stage times "
            "only `set_mesh_function_data`, while the Rust stage times the "
            "whole `do_adjust_mesh`."
        ),
        "",
        *rep_table,
        "",
        "---",
        "",
        "## Reproducing the Benchmarks Locally",
        "",
        (
            "Run the standalone Rust benchmark binary or (when a local MESA "
            "`26.4.1` build is installed) the Fortran comparator drivers:"
        ),
        "",
        "```bash",
        (
            "# 1. Safe Rust CPU benchmark CLI table (`--quick` runs "
            "N_zones=8 smoke pass)"
        ),
        (
            "cargo run --release -p spyres-bench --bin "
            "run_rust_benchmarks -- --quick"
        ),
        "",
        "# 2. Fortran comparator against a local MESA 26.4.1 checkout",
        "make -C benchmarks/fortran_mesa MESA_DIR=/path/to/mesa run",
        "```",
        "",
        "```python",
        "import json",
        "import pathlib",
        "import numpy as np",
        "import spyres",
        "from spyres import eos",
        "",
        "repo_root = pathlib.Path(spyres.__file__).resolve().parents[2]",
        "prov_path = (",
        '    repo_root / "benchmarks" / "raw" / "26.4.1" / "provenance.json"',
        ")",
        'prov = json.loads(prov_path.read_text(encoding="utf-8"))',
        'assert prov["comparators"]["total_workloads"] == 28',
        "",
        "# Quick 128-zone Skye EOS pass on CPU via Safe Rust rayon threads",
        "nz = 128",
        "skye_cpu = eos.eval_skye_eos_zones(",
        "    np.geomspace(1.0e4, 1.0e7, nz, dtype=np.float64),",
        "    np.full(nz, 1.0e7, dtype=np.float64),",
        "    np.full(nz, 13.714285714285714, dtype=np.float64),",
        "    np.full(nz, 6.857142857142857, dtype=np.float64),",
        "    np.tile(np.array([0.50, 0.50], dtype=np.float64), (nz, 1)),",
        "    z=(6, 8),",
        "    acmi=np.array([12.0, 15.99491461957], dtype=np.float64),",
        "    a=np.array([12.0, 16.0], dtype=np.float64),",
        '    backend="rust",',
        ")",
        "assert skye_cpu.res.shape[0] == nz",
        "gamma1_mean = float(np.mean(skye_cpu.res[:, eos.I_GAMMA1]))",
        'print(f"Skye 128-zone mean Gamma_1 = {gamma1_mean:.6f}")',
        "```",
        "",
        (
            "For all 24 MESA-anchored workload tables, see "
            "**[Kernel Performance Scorecards](kernel-scorecards.md)**. For "
            "tolerance rules and documented discrepancies, see "
            "**[Tolerance & Discrepancy Ledger]"
            "(tolerance-and-discrepancy-ledger.md)**."
        ),
        "",
    ]
    return "\n".join(lines)


_PAGE_SPECS: tuple[
    tuple[
        pathlib.Path,
        Callable[[raw_benchmarks.RawBenchmarkSuite, pathlib.Path], str],
    ],
    ...,
] = (
    (
        pathlib.Path("docs") / "benchmarks" / "kernel-scorecards.md",
        _render_kernel_scorecards,
    ),
    (
        pathlib.Path("docs") / "benchmarks" / "overview.md",
        _render_overview,
    ),
)


def render_all_pages(repo_root: pathlib.Path) -> dict[pathlib.Path, str]:
    """Render both public MESA 26.4.1 benchmark Markdown files.

    Args:
        repo_root: Root directory of the `SPYRES` repository.

    Returns:
        Mapping from repository-relative Markdown path to rendered content.
    """
    suite = raw_benchmarks.load_raw_benchmarks(repo_root=repo_root)
    return {
        rel_path: renderer(suite, repo_root)
        for rel_path, renderer in _PAGE_SPECS
    }


def main(argv: list[str] | None = None) -> int:
    """Run CLI to render or verify benchmark Markdown documentation.

    Args:
        argv: Optional argument list overriding `sys.argv[1:]`.

    Returns:
        Exit code (`0` on success, `1` when `--check` detects drift).
    """
    parser = argparse.ArgumentParser(
        description="Render or check MESA 26.4.1 benchmark Markdown pages."
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=DEFAULT_REPO_ROOT,
        help="Path to SPYRES repository root.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check that generated Markdown files match without rewriting.",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    rendered = render_all_pages(repo_root)

    if args.check:
        stale = False
        for rel_path, expected in rendered.items():
            out_path = repo_root / rel_path
            if not out_path.is_file():
                sys.stderr.write(f"Missing generated file: {out_path}\n")
                stale = True
                continue
            actual = out_path.read_text("utf-8")
            if actual != expected:
                diff = "".join(
                    difflib.unified_diff(
                        actual.splitlines(keepends=True),
                        expected.splitlines(keepends=True),
                        fromfile=str(rel_path),
                        tofile="expected",
                    )
                )
                sys.stderr.write(
                    f"{rel_path.as_posix()} is out of date. Run "
                    "`python scripts/docs/render_benchmark_pages.py`.\n"
                    f"{diff[:2000]}\n"
                )
                stale = True
        if stale:
            return 1
        print(
            f"Benchmark Markdown pages are up to date ({len(rendered)} files)."
        )
        return 0

    for rel_path, content in rendered.items():
        out_path = repo_root / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
