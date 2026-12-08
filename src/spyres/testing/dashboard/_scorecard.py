# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase B per-module scorecard collector and Markdown renderer (`#1104`).

Builds deterministic per-module routine, line-weighted, oracle-provenance,
nightly Rust/Python coverage, open ``[Parity]`` backlog, and known-gaps
summaries directly from repository inventory, manifest fragments, and
committed dashboard inputs.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import pathlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.testing.dashboard import _collect, _render
from spyres.testing.harness import case_manifest, gap_markers
from spyres.testing.inventory import (
    _oracle_provenance,
    _toml_fragments,
    port_manifest,
    routine_inventory,
    routine_table,
)

ROUTINE_TABLE_JSON_REL = pathlib.Path("notes") / "audit" / "routine_table.json"
ORACLE_PROVENANCE_JSON_REL = (
    pathlib.Path("notes") / "audit" / "oracle_provenance.json"
)
KNOWN_GAPS_TOML_REL = (
    pathlib.Path("benchmarks") / "history_harness" / "known_gaps.toml"
)
BASELINE_JSON_REL = (
    pathlib.Path("benchmarks") / "history_harness" / "baseline_run_26_4_1.json"
)
COVERAGE_SUMMARY_JSON_REL = (
    pathlib.Path("benchmarks") / "dashboard" / "coverage_summary.json"
)
COVERAGE_COMMIT_REL = (
    pathlib.Path("benchmarks") / "dashboard" / "coverage_commit.txt"
)
GITHUB_SNAPSHOT_JSON_REL = (
    pathlib.Path("benchmarks") / "dashboard" / "github_snapshot.json"
)
SCORECARD_DOC_REL = pathlib.Path("docs") / "benchmarks" / "module-scorecard.md"
RENDER_SCRIPT_REL = "scripts/docs/render_module_scorecard.py"
DEFERRED_SCOPE_ISSUE = "#172"

_VALID_MODULES = frozenset(port_manifest.MODULE_ORDER)
_GENERIC_ISSUE_LABELS = frozenset(
    {
        "bug",
        "deferred",
        "deferred-scope",
        "enhancement",
        "needs-confirmation",
        "parity",
        "parity-pending",
        "tracking",
        "upstream-bug",
    }
)
_MODULE_ALIASES: dict[str, str] = {
    "adipls": "adipls",
    "astero": "astero",
    "atm": "atm",
    "auto_diff": "auto_diff",
    "autodiff": "auto_diff",
    "binary": "binary",
    "chem": "chem",
    "colors": "colors",
    "const": "const",
    "constants": "const",
    "data": "utils",
    "eos": "eos",
    "gyre": "gyre",
    "interp1d": "interp_1d",
    "interp_1d": "interp_1d",
    "interp2d": "interp_2d",
    "interp_2d": "interp_2d",
    "ionization": "ionization",
    "kap": "kap",
    "math": "math",
    "mtx": "mtx",
    "net": "net",
    "neu": "neu",
    "num": "num",
    "plotting": "plotting",
    "rates": "rates",
    "schema": "utils",
    "star": "star",
    "star_data": "star_data",
    "stardata": "star_data",
    "stella": "stella",
    "turb": "turb",
    "utils": "utils",
}
_CROSS_MODULE_TITLE_MARKERS = (
    "20 python mirrors",
    "compare profiles, photos, and final models",
    "namelist array sections",
    "cluster: history output",
    "probe wiring for interp_1d, interp_2d, mtx and num",
)
# Ordered most-specific first so e.g. `star/private/kap_support.f90` routes to
# `star` before generic `kap` substring matches.
_TITLE_KEYWORD_TO_MODULE: tuple[tuple[tuple[str, ...], str], ...] = (
    (("adipls", "takata", "signew"), "adipls"),
    (("gyre",), "gyre"),
    (("astero", "surf_coefs", "r_010"), "astero"),
    (("micro.f90",), "star"),
    (
        (
            "kap_support.f90",
            "atm_support.f90",
            "turb_info.f90",
            "turb_support.f90",
            "micro.f90",
            "hydro_vars",
            "hydro_eqns",
            "hydro_energy",
            "hydro_momentum",
            "hydro_rotation",
            "hydro_rsp",
            "star_solver",
            "star_utils",
            "star_job_init",
            "struct_burn_mix",
            "mesh_adjust",
            "mesh_functions",
            "adjust_mesh",
            "remesh",
            "timestep.f90",
            "evolve.f90",
            "do_one_check_model",
            "mix_info.f90",
            "rotation_mix_info",
            "solve_omega_mix",
            "set_surf_avg_rotation_info",
            "eval_surf_avg_rotation_info",
            "eval_upstream_omega_crit",
            "eval_conv_time_scale_zone",
            "check1_chem",
            "do_check_limits",
            "inlist_runner",
            "do_brunt",
            "brunt.f90",
            "profile_getval",
            "flux_limit_",
            "dvdt_drag",
            "report.f90",
            "winds.f90",
            "relax_to_star_cut",
            "relax_composition",
            "change_initial_z",
            "new_generation",
            "cburn_inward",
            "power_*_burn",
            "lnd_{k-1}",
            "rsp2",
            "rsp ",
            "set_xh",
            "pack_xh",
            "cz_bot_mass",
            "mass_conv_core",
            "diffusion",
            "use_other_",
            "set_vars_for_solver",
            "get_results",
            "mlt_pturb",
            "set_mdot",
            "new-step",
            "retry snapshot",
            "step driver",
            "first-model profile",
            "element diffusion",
            "per-step refreshes",
            "get_dtau1",
            "d_ssi",
            "rti mixing",
            "mix_info",
            "alpha_rti",
            "hydro_vars",
            "atm_support",
            "eps_grav",
            "do_uface_and_pface",
            "mlt & turbulence",
            "microphysics:",
        ),
        "star",
    ),
    (
        (
            "binary/",
            "binary ",
            "binary_roche",
            "binary_jdot",
            "binary_mdot",
            "binary_controls",
            "run_binary",
            "set_point_mass_i",
            "donor",
            "mtransfer",
            "jdot_ls",
        ),
        "binary",
    ),
    (("pc_eos", "eos_helm", "eoscms", "eosde", "skye"), "eos"),
    (
        (
            "kap_eval",
            "aesopus",
            "fit_kap_spline",
            "op mono get_kap",
            "kap_frac",
        ),
        "kap",
    ),
    (
        (
            "nuclear net",
            "do_net",
            "set_net",
            "net_burn",
            "net_derivs",
            "net_screen",
            "net_initialize",
            "net_approx21",
            "get_qs_rfe56ec",
            "get_q",
        ),
        "net",
    ),
    (
        (
            "rate_list",
            "weak_rate_list",
            "reaclib",
            "ecapture",
            "chugunov",
            "weak_reaction",
            "weak tables",
            "weaklib",
        ),
        "rates",
    ),
    (("semiconvection", "thermohaline"), "turb"),
    (("dgbsvx", "band lapack"), "mtx"),
    (("flexmesa-colors",), "colors"),
)


@dataclasses.dataclass(frozen=True)
class ModuleScorecardRow:
    """Routine, line, deferred, N/A, oracle, parity, and coverage counts."""

    module: str
    files: int
    routines: int
    routines_full: int
    routines_partial: int
    routines_deferred_scope: int
    routines_na: int
    routines_unmapped: int
    routines_oracle_exact: int
    routines_oracle_print: int
    upstream_lines: int
    lines_full: int
    lines_partial: int
    lines_deferred_scope: int
    lines_na: int
    lines_unmapped: int
    lines_outside_routines: int
    lines_oracle_exact: int
    lines_oracle_print: int
    deferred_scope_issue: str | None = None
    routines_oracle_exact_unreached: int = 0
    open_parity_issues: int = 0
    rust_lines_covered: int | None = None
    rust_lines_total: int | None = None
    python_statements_covered: int | None = None
    python_statements_total: int | None = None

    @property
    def applicable_routines(self) -> int:
        """Routines excluding out-of-scope N/A and deferred-scope entries."""
        return max(
            0,
            self.routines - self.routines_na - self.routines_deferred_scope,
        )

    @property
    def applicable_lines(self) -> int:
        """Upstream lines excluding N/A and deferred-scope entries."""
        return max(
            0,
            self.upstream_lines - self.lines_na - self.lines_deferred_scope,
        )

    @property
    def pct_routines_full_excl_na_deferred(self) -> float:
        """Percentage of applicable routines mapped in full."""
        return _pct(self.routines_full, self.applicable_routines)

    @property
    def pct_lines_full(self) -> float:
        """Percentage of all upstream lines covered by full routines."""
        return _pct(self.lines_full, self.upstream_lines)

    @property
    def pct_lines_full_excl_na_deferred(self) -> float:
        """Percentage of applicable upstream lines covered by full routines."""
        return _pct(self.lines_full, self.applicable_lines)


@dataclasses.dataclass(frozen=True)
class ScorecardSnapshot:
    """Complete deterministic snapshot for the Phase B module scorecard."""

    mesa_version: str
    upstream_commit: str
    files_in_table: int
    files_not_in_inventory: int
    na_declared: int
    deferred_scope_declared: int
    modules: tuple[ModuleScorecardRow, ...]
    core_engine: ModuleScorecardRow
    all_modules: ModuleScorecardRow
    oracle_claims: int
    oracle_claims_verified: int
    oracle_routines_claimed: int
    oracle_routines_exact: int
    oracle_routines_print: int
    oracle_routines_not_counted: int
    oracle_not_counted_only_scope_or_precision: tuple[str, ...]
    baseline_passing: int
    baseline_total: int
    baseline_bit_identical: int
    baseline_case_gaps: int
    known_case_gaps: int
    known_test_gaps: int
    test_gaps_by_role: tuple[tuple[str, int], ...]
    coverage_run_date: str
    coverage_commit: str
    coverage_rust_overall: tuple[int, int, float]
    coverage_python_overall: tuple[int, int, float]
    open_parity_total: int
    open_parity_unassigned: int
    reach_reports: tuple[tuple[str, int], ...] = ()
    reach_target_cases: int = 0


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    return int(value)


def _normalize_issue(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return text if text.startswith("#") else f"#{text}"


def _parse_deferred_scope(
    raw: Mapping[str, Any],
) -> tuple[int, int, str | None]:
    """Read optional ``deferred_scope`` routine/line counts and issue tag."""
    issue = _normalize_issue(raw.get("deferred_scope_issue"))
    nested = raw.get("deferred_scope")
    if isinstance(nested, Mapping):
        routines = _as_int(nested.get("routines"))
        lines = _as_int(nested.get("lines", nested.get("upstream_lines")))
        issue = issue or _normalize_issue(nested.get("issue"))
    else:
        routines = _as_int(raw.get("routines_deferred_scope"))
        lines = _as_int(raw.get("lines_deferred_scope"))
        if routines == 0 and isinstance(nested, (int, float)):
            routines = _as_int(nested)
            if lines == 0:
                lines = _as_int(raw.get("deferred_scope_lines"))
        if routines == 0 and "routines_deferred" in raw:
            routines = _as_int(raw.get("routines_deferred"))
        if lines == 0 and "lines_deferred" in raw:
            lines = _as_int(raw.get("lines_deferred"))

    if (routines > 0 or lines > 0) and issue is None:
        issue = DEFERRED_SCOPE_ISSUE
    return routines, lines, issue


def _module_code_targets() -> dict[
    str, tuple[tuple[str, ...], tuple[str, ...]]
]:
    """Resolve Rust crate names and Python subpackages per MESA module."""
    crates_by_mod: dict[str, list[str]] = {
        m: [] for m in port_manifest.MODULE_ORDER
    }
    subpkgs_by_mod: dict[str, list[str]] = {
        m: [] for m in port_manifest.MODULE_ORDER
    }
    for mod, (rs_dirs, py_dirs) in _collect.MODULE_CODE_PATHS.items():
        if mod not in crates_by_mod:
            continue
        for rel in rs_dirs:
            parts = pathlib.PurePosixPath(rel).parts
            if len(parts) >= 2 and parts[0] == "crates":
                crates_by_mod[mod].append(parts[1])
        for rel in py_dirs:
            norm = rel.removeprefix("src/").replace("/", ".")
            if norm:
                subpkgs_by_mod[mod].append(norm)
    for crate_name, mod in _toml_fragments.CRATE_TO_MODULE.items():
        if mod in crates_by_mod and crate_name not in crates_by_mod[mod]:
            crates_by_mod[mod].append(crate_name)
    return {
        m: (tuple(crates_by_mod[m]), tuple(subpkgs_by_mod[m]))
        for m in port_manifest.MODULE_ORDER
    }


def _resolve_coverage_source(
    repo_root: pathlib.Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # dashboard.json is no longer committed (#1179); coverage comes only from
    # the committed coverage_summary.json.
    cov_payload = _load_json_if_present(repo_root / COVERAGE_SUMMARY_JSON_REL)
    if cov_payload:
        return cov_payload, cov_payload
    return {}, {}


def _resolve_coverage_provenance(
    repo_root: pathlib.Path,
    cov_src: Mapping[str, Any],
) -> tuple[str, str]:
    commit_file = repo_root / COVERAGE_COMMIT_REL
    commit = str(cov_src.get("measured_commit", "")).strip()
    if not commit and commit_file.is_file():
        commit = commit_file.read_text(encoding="utf-8").strip()

    raw_ts = str(cov_src.get("measured_at_utc", "")).strip()
    if raw_ts:
        date_str = raw_ts[:10] if len(raw_ts) >= 10 else raw_ts
        return date_str, commit
    return "unknown", commit


def _collect_coverage_tables(
    cov_src: Mapping[str, Any],
) -> tuple[
    dict[str, tuple[int, int]],
    dict[str, tuple[int, int]],
    tuple[int, int, float],
    tuple[int, int, float],
]:
    rs_sec = cov_src.get("rust", {})
    py_sec = cov_src.get("python", {})
    by_crate: dict[str, tuple[int, int]] = {}
    if isinstance(rs_sec, Mapping):
        for item in rs_sec.get("by_crate", []):
            if isinstance(item, Mapping):
                name = str(item.get("crate", ""))
                if name:
                    by_crate[name] = (
                        _as_int(item.get("covered")),
                        _as_int(item.get("lines")),
                    )
        rs_ov = rs_sec.get("overall", {})
    else:
        rs_ov = {}

    by_subpkg: dict[str, tuple[int, int]] = {}
    if isinstance(py_sec, Mapping):
        for item in py_sec.get("by_subpackage", []):
            if isinstance(item, Mapping):
                name = str(item.get("subpackage", ""))
                if name:
                    by_subpkg[name] = (
                        _as_int(item.get("covered")),
                        _as_int(item.get("statements")),
                    )
        py_ov = py_sec.get("overall", {})
    else:
        py_ov = {}

    rs_cov_tot = _as_int(rs_ov.get("covered"))
    rs_lines_tot = _as_int(rs_ov.get("lines"))
    rs_pct = float(rs_ov.get("percent", _pct(rs_cov_tot, rs_lines_tot)))

    py_cov_tot = _as_int(py_ov.get("covered"))
    py_stmts_tot = _as_int(py_ov.get("statements"))
    py_pct = float(py_ov.get("percent", _pct(py_cov_tot, py_stmts_tot)))

    return (
        by_crate,
        by_subpkg,
        (rs_cov_tot, rs_lines_tot, rs_pct),
        (py_cov_tot, py_stmts_tot, py_pct),
    )


def _match_alias_token(token: str) -> str | None:
    clean = token.strip().lower().strip("`'\"")
    for prefix in (
        "module:",
        "mod:",
        "crate:",
        "spyres-",
        "flexmesa-",
        "spyres.",
    ):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
    clean = clean.split("/", 1)[0].split(".", 1)[0]
    return _MODULE_ALIASES.get(clean)


def classify_parity_issue_module(item: Mapping[str, Any]) -> str | None:
    """Resolve the canonical MESA module for one open ``[Parity]`` issue.

    Inspects ``labels`` first when present, then falls back cleanly to title
    prefixes and deterministic keyword/filename rules for older snapshots.
    Returns ``None`` for cross-module or harness-wide issues.
    """
    raw_labels = item.get("labels", [])
    if isinstance(raw_labels, Sequence) and not isinstance(
        raw_labels, (str, bytes)
    ):
        matched_labels: set[str] = set()
        for raw_lbl in raw_labels:
            lbl = str(raw_lbl).strip().lower()
            if not lbl or lbl in _GENERIC_ISSUE_LABELS:
                continue
            mod = _match_alias_token(lbl)
            if mod is not None and mod in _VALID_MODULES:
                matched_labels.add(mod)
        if len(matched_labels) == 1:
            return next(iter(matched_labels))
        if len(matched_labels) > 1:
            return None

    title = str(item.get("title", ""))
    rest = re.sub(r"^\[parity\]\s*", "", title, flags=re.IGNORECASE).strip()
    low = rest.lower()
    if any(marker in low for marker in _CROSS_MODULE_TITLE_MARKERS):
        return None

    m_head = re.match(r"^([A-Za-z0-9_ /&.-]{1,40}):(?!:)\s+", rest)
    if m_head is not None:
        head = m_head.group(1).strip()
        if not any(
            star_kw in low
            for star_kw in (
                "hydro_vars.f90",
                "atm_support.f90",
                "turb_info.f90",
                "turb_support.f90",
                "kap_support.f90",
                "do_uface_and_pface",
                "eps_grav",
            )
        ):
            head_mods: list[str] = []
            for part in re.split(r"[\s/,&]+", head):
                mod = _match_alias_token(part)
                if mod is not None and mod not in head_mods:
                    head_mods.append(mod)
            if head_mods:
                return head_mods[0]

    for keywords, mod in _TITLE_KEYWORD_TO_MODULE:
        if any(kw in low for kw in keywords):
            return mod
    return None


def _collect_open_parity_counts(
    repo_root: pathlib.Path,
) -> tuple[dict[str, int], int, int]:
    """Count open non-tracker ``[Parity]`` issues by module."""
    gh = _load_json_if_present(repo_root / GITHUB_SNAPSHOT_JSON_REL)
    counts: dict[str, int] = dict.fromkeys(port_manifest.MODULE_ORDER, 0)
    total = 0
    unassigned = 0
    seen_nums: set[int] = set()
    for item in gh.get("parity_726", []):
        if not isinstance(item, Mapping):
            continue
        if str(item.get("state", "")).lower() != "open":
            continue
        num = _as_int(item.get("number"))
        if num in seen_nums:
            continue
        title = str(item.get("title", ""))
        raw_labels = item.get("labels", [])
        labels_low = (
            {str(lb).lower() for lb in raw_labels}
            if isinstance(raw_labels, Sequence)
            and not isinstance(raw_labels, (str, bytes))
            else set()
        )
        if (
            title.startswith("[Tracker]")
            or "tracking" in labels_low
            or num in (546, 722, 726)
        ):
            continue
        seen_nums.add(num)
        total += 1
        mod = classify_parity_issue_module(item)
        if mod is not None and mod in counts:
            counts[mod] += 1
        else:
            unassigned += 1
    return counts, total, unassigned


def _aggregate_cov_targets(
    names: Sequence[str],
    lookup: Mapping[str, tuple[int, int]],
) -> tuple[int | None, int | None]:
    present = [lookup[n] for n in names if n in lookup]
    if not present:
        return None, None
    cov = sum(c for c, _ in present)
    tot = sum(t for _, t in present)
    return cov, tot


def _row_from_mapping(
    module: str,
    raw: Mapping[str, Any],
    *,
    open_parity: int = 0,
    rust_cov: tuple[int | None, int | None] = (None, None),
    py_cov: tuple[int | None, int | None] = (None, None),
) -> ModuleScorecardRow:
    def_routines, def_lines, def_issue = _parse_deferred_scope(raw)
    return ModuleScorecardRow(
        module=module,
        files=_as_int(raw.get("files")),
        routines=_as_int(raw.get("routines")),
        routines_full=_as_int(raw.get("routines_full")),
        routines_partial=_as_int(raw.get("routines_partial")),
        routines_deferred_scope=def_routines,
        routines_na=_as_int(raw.get("routines_na")),
        routines_unmapped=_as_int(raw.get("routines_unmapped")),
        routines_oracle_exact=_as_int(raw.get("routines_oracle_exact")),
        routines_oracle_print=_as_int(raw.get("routines_oracle_print")),
        upstream_lines=_as_int(raw.get("upstream_lines")),
        lines_full=_as_int(raw.get("lines_full")),
        lines_partial=_as_int(raw.get("lines_partial")),
        lines_deferred_scope=def_lines,
        lines_na=_as_int(raw.get("lines_na")),
        lines_unmapped=_as_int(raw.get("lines_unmapped")),
        lines_outside_routines=_as_int(raw.get("lines_outside_routines")),
        lines_oracle_exact=_as_int(raw.get("lines_oracle_exact")),
        lines_oracle_print=_as_int(raw.get("lines_oracle_print")),
        routines_oracle_exact_unreached=_as_int(
            raw.get("routines_oracle_exact_unreached")
        ),
        deferred_scope_issue=def_issue,
        open_parity_issues=open_parity,
        rust_lines_covered=rust_cov[0],
        rust_lines_total=rust_cov[1],
        python_statements_covered=py_cov[0],
        python_statements_total=py_cov[1],
    )


def _sum_optional_pairs(
    pairs: Sequence[tuple[int | None, int | None]],
) -> tuple[int | None, int | None]:
    present = [(c, t) for c, t in pairs if c is not None and t is not None]
    if not present:
        return None, None
    return sum(c for c, _ in present), sum(t for _, t in present)


def _sum_scorecard_rows(
    label: str, rows: Sequence[ModuleScorecardRow]
) -> ModuleScorecardRow:
    issues = [
        r.deferred_scope_issue
        for r in rows
        if r.deferred_scope_issue
        and (r.routines_deferred_scope > 0 or r.lines_deferred_scope > 0)
    ]
    def_routines = sum(r.routines_deferred_scope for r in rows)
    def_lines = sum(r.lines_deferred_scope for r in rows)
    resolved_issue = (
        issues[0]
        if issues
        else (DEFERRED_SCOPE_ISSUE if (def_routines or def_lines) else None)
    )
    rs_cov, rs_tot = _sum_optional_pairs(
        [(r.rust_lines_covered, r.rust_lines_total) for r in rows]
    )
    py_cov, py_tot = _sum_optional_pairs(
        [(r.python_statements_covered, r.python_statements_total) for r in rows]
    )
    return ModuleScorecardRow(
        module=label,
        files=sum(r.files for r in rows),
        routines=sum(r.routines for r in rows),
        routines_full=sum(r.routines_full for r in rows),
        routines_partial=sum(r.routines_partial for r in rows),
        routines_deferred_scope=def_routines,
        routines_na=sum(r.routines_na for r in rows),
        routines_unmapped=sum(r.routines_unmapped for r in rows),
        routines_oracle_exact=sum(r.routines_oracle_exact for r in rows),
        routines_oracle_print=sum(r.routines_oracle_print for r in rows),
        upstream_lines=sum(r.upstream_lines for r in rows),
        lines_full=sum(r.lines_full for r in rows),
        lines_partial=sum(r.lines_partial for r in rows),
        lines_deferred_scope=def_lines,
        lines_na=sum(r.lines_na for r in rows),
        lines_unmapped=sum(r.lines_unmapped for r in rows),
        lines_outside_routines=sum(r.lines_outside_routines for r in rows),
        lines_oracle_exact=sum(r.lines_oracle_exact for r in rows),
        lines_oracle_print=sum(r.lines_oracle_print for r in rows),
        routines_oracle_exact_unreached=sum(
            r.routines_oracle_exact_unreached for r in rows
        ),
        deferred_scope_issue=resolved_issue,
        open_parity_issues=sum(r.open_parity_issues for r in rows),
        rust_lines_covered=rs_cov,
        rust_lines_total=rs_tot,
        python_statements_covered=py_cov,
        python_statements_total=py_tot,
    )


def _load_json_if_present(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return loaded


def _load_routine_table_and_provenance(
    repo_root: pathlib.Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute routine table & oracle provenance directly in memory."""
    inv_path = repo_root / routine_inventory.INVENTORY_RELPATH
    if not inv_path.is_file():
        raise FileNotFoundError(f"Routine inventory JSON not found: {inv_path}")
    man_path = repo_root / "benchmarks" / "dashboard" / "port_manifest.toml"
    if not port_manifest.has_port_manifest(man_path):
        raise FileNotFoundError(f"Port manifest source not found: {man_path}")
    manifest = port_manifest.load_port_manifest(man_path)
    inv = routine_inventory.load_inventory(inv_path)
    claims = routine_table.oracle_claims(repo_root, manifest)
    table = routine_table.build_table(
        manifest,
        inv,
        repo_root,
        oracle_ids=_oracle_provenance.verified_ids(claims),
    )
    op = _oracle_provenance.summarize_claims(claims)
    return table, op


def _reach_reports(header: dict[str, Any]) -> tuple[tuple[str, int], ...]:
    """Return ``(module, census cases)`` for each module with a reach report.

    ``star__*`` fragments are one module. A module with several reports
    shows the smallest census among them.
    """
    cases: dict[str, int] = {}
    for c in header.get("reach_census", []):
        mod = str(c["module"]).split("__")[0]
        cases[mod] = min(cases.get(mod, 10**9), _as_int(c["cases"]))
    return tuple(sorted(cases.items()))


def collect_scorecard_snapshot(
    repo_root: pathlib.Path,
) -> ScorecardSnapshot:
    """Load Phase B scorecard inputs from ``repo_root`` without hardcoding.

    Args:
        repo_root: Repository checkout root.

    Returns:
        Populated ``ScorecardSnapshot``.

    Raises:
        FileNotFoundError: If required inventory, manifest, or taxonomy
            sources are missing.
        ValueError: If input files have invalid schemas.
    """
    table, op = _load_routine_table_and_provenance(repo_root)
    header = table.get("header", {})
    raw_modules = table.get("modules", {})
    if not isinstance(raw_modules, Mapping):
        raise ValueError("'modules' must be a mapping in routine table")

    cov_src, _cov_file = _resolve_coverage_source(repo_root)
    cov_date, cov_commit = _resolve_coverage_provenance(repo_root, cov_src)
    by_crate, by_subpkg, rs_overall, py_overall = _collect_coverage_tables(
        cov_src
    )
    code_targets = _module_code_targets()
    parity_counts, parity_total, parity_unassigned = (
        _collect_open_parity_counts(repo_root)
    )

    ordered_names = [
        m for m in port_manifest.MODULE_ORDER if m in raw_modules
    ] + sorted(m for m in raw_modules if m not in port_manifest.MODULE_ORDER)
    rows_list: list[ModuleScorecardRow] = []
    for name in ordered_names:
        rs_crates, py_subpkgs = code_targets.get(name, ((), ()))
        rows_list.append(
            _row_from_mapping(
                name,
                raw_modules[name],
                open_parity=parity_counts.get(name, 0),
                rust_cov=_aggregate_cov_targets(rs_crates, by_crate),
                py_cov=_aggregate_cov_targets(py_subpkgs, by_subpkg),
            )
        )
    module_rows = tuple(rows_list)

    core_filtered = [
        r for r in module_rows if r.module in port_manifest.CORE_ENGINE_MODULES
    ]
    eng_raw = table.get("engine")
    if isinstance(eng_raw, Mapping):
        core_cov_rs, core_cov_py = (
            _sum_optional_pairs(
                [
                    (r.rust_lines_covered, r.rust_lines_total)
                    for r in core_filtered
                ]
            ),
            _sum_optional_pairs(
                [
                    (r.python_statements_covered, r.python_statements_total)
                    for r in core_filtered
                ]
            ),
        )
        core_row = _row_from_mapping(
            "Core Engine Subtotal",
            eng_raw,
            open_parity=sum(r.open_parity_issues for r in core_filtered),
            rust_cov=core_cov_rs,
            py_cov=core_cov_py,
        )
    else:
        core_row = _sum_scorecard_rows("Core Engine Subtotal", core_filtered)

    all_label = f"All {len(module_rows)} Modules Total"
    all_row = _sum_scorecard_rows(all_label, module_rows)

    header_def = _as_int(
        header.get(
            "deferred_scope_declared",
            header.get("deferred_scope", all_row.routines_deferred_scope),
        )
    )

    exact_list = list(op.get("routines_exact", []))
    print_list = list(op.get("routines_print", []))
    not_counted_map = op.get("routines_not_counted", {})
    scope_only = tuple(
        str(x) for x in op.get("not_counted_only_on_scope_or_precision", [])
    )

    bl = _load_json_if_present(repo_root / BASELINE_JSON_REL)
    bl_summary = bl.get("summary", {}) if isinstance(bl, dict) else {}

    gaps_path = repo_root / KNOWN_GAPS_TOML_REL
    if gaps_path.is_file():
        case_gaps = case_manifest.load_known_gaps(gaps_path)
        test_gaps, _dups = gap_markers.load_declared_test_gaps(gaps_path)
        role_counts = collections.Counter(g.role for g in test_gaps)
        known_case_count = len(case_gaps)
        known_test_count = len(test_gaps)
        by_role = tuple(sorted(role_counts.items()))
    else:
        known_case_count = 0
        known_test_count = 0
        by_role = ()

    return ScorecardSnapshot(
        mesa_version=str(header.get("mesa_version", "r26.4.1")),
        upstream_commit=str(header.get("upstream_commit", "")),
        files_in_table=_as_int(header.get("files_in_table")),
        files_not_in_inventory=_as_int(header.get("files_not_in_inventory")),
        na_declared=_as_int(header.get("na_declared")),
        deferred_scope_declared=header_def,
        modules=module_rows,
        core_engine=core_row,
        all_modules=all_row,
        oracle_claims=_as_int(op.get("claims")),
        oracle_claims_verified=_as_int(op.get("claims_verified")),
        oracle_routines_claimed=_as_int(op.get("routines_claimed")),
        oracle_routines_exact=len(exact_list),
        oracle_routines_print=len(print_list),
        oracle_routines_not_counted=len(not_counted_map),
        oracle_not_counted_only_scope_or_precision=scope_only,
        baseline_passing=_as_int(bl_summary.get("passing_mesa_26_4_1")),
        baseline_total=_as_int(bl_summary.get("total_cases")),
        baseline_bit_identical=_as_int(
            bl_summary.get("bit_identical_mesa_26_4_1")
        ),
        baseline_case_gaps=_as_int(bl_summary.get("declared_known_gaps")),
        known_case_gaps=known_case_count,
        known_test_gaps=known_test_count,
        test_gaps_by_role=by_role,
        reach_reports=_reach_reports(header),
        reach_target_cases=_as_int(header.get("reach_target_cases", 0)),
        coverage_run_date=cov_date,
        coverage_commit=cov_commit,
        coverage_rust_overall=rs_overall,
        coverage_python_overall=py_overall,
        open_parity_total=parity_total,
        open_parity_unassigned=parity_unassigned,
    )


def _fmt_count(value: int, bold: bool = False) -> str:
    text = f"{value:,}"
    return f"**{text}**" if bold else text


def _fmt_pct(value: float, bold: bool = False) -> str:
    text = f"{value:.1f}%"
    return f"**{text}**" if bold else text


def _fmt_cov_cell(
    covered: int | None, total: int | None, *, bold: bool = False
) -> str:
    if covered is None or total is None:
        return "**-**" if bold else "-"
    text = f"{_pct(covered, total):.1f}% ({covered:,}/{total:,})"
    return f"**{text}**" if bold else text


def _fmt_deferred_cell(
    count: int, issue: str | None, *, bold: bool = False
) -> str:
    if count == 0:
        return "**0**" if bold else "0"
    tag = (issue or DEFERRED_SCOPE_ISSUE).lstrip("#")
    num_text = _fmt_count(count, bold)
    return f"{num_text} ({_render._issue_link(tag)})"


def _fmt_label(label: str, *, bold: bool = False) -> str:
    return f"**{label}**" if bold else f"`{label}`"


def _unreached_note(count: int) -> str:
    """Return the ``(+N unreached)`` suffix, empty when nothing is demoted."""
    return f" (+{count:,} unreached)" if count else ""


def _format_routine_row(row: ModuleScorecardRow, *, bold: bool = False) -> str:
    oracle_pair = (
        f"{row.routines_oracle_exact:,} / {row.routines_oracle_print:,}"
    )
    oracle_pair += _unreached_note(row.routines_oracle_exact_unreached)
    if bold:
        oracle_pair = f"**{oracle_pair}**"
    def_cell = _fmt_deferred_cell(
        row.routines_deferred_scope,
        row.deferred_scope_issue,
        bold=bold,
    )
    rs_cov_cell = _fmt_cov_cell(
        row.rust_lines_covered, row.rust_lines_total, bold=bold
    )
    py_cov_cell = _fmt_cov_cell(
        row.python_statements_covered, row.python_statements_total, bold=bold
    )
    return (
        f"| {_fmt_label(row.module, bold=bold)} "
        f"| {_fmt_count(row.files, bold)} "
        f"| {_fmt_count(row.routines, bold)} "
        f"| {_fmt_count(row.routines_full, bold)} "
        f"| {_fmt_count(row.routines_partial, bold)} "
        f"| {def_cell} "
        f"| {_fmt_count(row.routines_na, bold)} "
        f"| {_fmt_count(row.routines_unmapped, bold)} "
        f"| {oracle_pair} "
        f"| {_fmt_pct(row.pct_routines_full_excl_na_deferred, bold)} "
        f"| {_fmt_count(row.open_parity_issues, bold)} "
        f"| {rs_cov_cell} "
        f"| {py_cov_cell} |"
    )


def _format_line_row(row: ModuleScorecardRow, *, bold: bool = False) -> str:
    def_cell = _fmt_deferred_cell(
        row.lines_deferred_scope,
        row.deferred_scope_issue,
        bold=bold,
    )
    return (
        f"| {_fmt_label(row.module, bold=bold)} "
        f"| {_fmt_count(row.upstream_lines, bold)} "
        f"| {_fmt_count(row.lines_full, bold)} "
        f"| {_fmt_count(row.lines_partial, bold)} "
        f"| {def_cell} "
        f"| {_fmt_count(row.lines_na, bold)} "
        f"| {_fmt_count(row.lines_unmapped, bold)} "
        f"| {_fmt_count(row.lines_outside_routines, bold)} "
        f"| {_fmt_pct(row.pct_lines_full_excl_na_deferred, bold)} |"
    )


def _summary_row(label: str, core_val: str, all_val: str) -> str:
    return f"| {label} | {core_val} | {all_val} |"


def render_module_scorecard_markdown(repo_root: pathlib.Path) -> str:
    """Render deterministic Markdown for `docs/benchmarks/module-scorecard.md`.

    Args:
        repo_root: Root directory of the SPYRES repository checkout.

    Returns:
        Deterministic UTF-8 Markdown ending with a single newline.
    """
    snap = collect_scorecard_snapshot(repo_root)
    banner = (
        f"<!-- GENERATED BY `{RENDER_SCRIPT_REL}` (#1104). "
        "DO NOT EDIT BY HAND. -->"
    )
    commit_short = (
        f"`{snap.upstream_commit[:7]}`" if snap.upstream_commit else "`unknown`"
    )
    rt_gen_link = _render._blob(
        "`scripts/dashboard/build_routine_table.py`",
        "scripts/dashboard/build_routine_table.py",
    )
    pm_tree_link = (
        "[`benchmarks/dashboard/port_manifest/`]"
        f"({_render.REPO_URL}/tree/main/benchmarks/dashboard/port_manifest)"
    )
    tax_tree_link = (
        "[`benchmarks/dashboard/test_taxonomy/`]"
        f"({_render.REPO_URL}/tree/main/benchmarks/dashboard/test_taxonomy)"
    )
    op_gen_link = _render._blob(
        "`_oracle_provenance.py`",
        "src/spyres/testing/inventory/_oracle_provenance.py",
    )
    cov_json_link = _render._blob(
        "`coverage_summary.json`",
        "benchmarks/dashboard/coverage_summary.json",
    )
    gh_json_link = _render._blob(
        "`github_snapshot.json`",
        "benchmarks/dashboard/github_snapshot.json",
    )

    core = snap.core_engine
    all_m = snap.all_modules
    core_def_str = _fmt_deferred_cell(
        core.routines_deferred_scope, core.deferred_scope_issue
    )
    all_def_str = _fmt_deferred_cell(
        all_m.routines_deferred_scope, all_m.deferred_scope_issue
    )
    core_def_lines_str = _fmt_deferred_cell(
        core.lines_deferred_scope, core.deferred_scope_issue
    )
    all_def_lines_str = _fmt_deferred_cell(
        all_m.lines_deferred_scope, all_m.deferred_scope_issue
    )

    role_summary = (
        ", ".join(f"{n} `{role}`" for role, n in snap.test_gaps_by_role)
        if snap.test_gaps_by_role
        else "0 markers"
    )
    cov_meta = (
        f"`{snap.coverage_run_date}` (`{snap.coverage_commit[:7]}`)"
        if snap.coverage_commit
        else f"`{snap.coverage_run_date}`"
    )
    rs_cov_tot = _fmt_cov_cell(
        snap.coverage_rust_overall[0], snap.coverage_rust_overall[1]
    )
    py_cov_tot = _fmt_cov_cell(
        snap.coverage_python_overall[0], snap.coverage_python_overall[1]
    )

    summary_rows = [
        _summary_row("Inventory Files", f"{core.files:,}", f"{all_m.files:,}"),
        _summary_row(
            "Total Routines", f"{core.routines:,}", f"{all_m.routines:,}"
        ),
        _summary_row(
            "Full Routines",
            f"{core.routines_full:,}",
            f"{all_m.routines_full:,}",
        ),
        _summary_row(
            "Partial Routines",
            f"{core.routines_partial:,}",
            f"{all_m.routines_partial:,}",
        ),
        _summary_row("Deferred-Scope Routines", core_def_str, all_def_str),
        _summary_row(
            "Out-of-Scope N/A Routines",
            f"{core.routines_na:,}",
            f"{all_m.routines_na:,}",
        ),
        _summary_row(
            "Not Yet Mapped Routines",
            f"{core.routines_unmapped:,}",
            f"{all_m.routines_unmapped:,}",
        ),
        _summary_row(
            "Routines With Oracle Provenance (`exact` / `print`; `unreached`: "
            "credited by an oracle whose reach is unmeasured or incomplete)",
            (
                f"{core.routines_oracle_exact:,} / "
                f"{core.routines_oracle_print:,}"
                + _unreached_note(core.routines_oracle_exact_unreached)
            ),
            (
                f"{all_m.routines_oracle_exact:,} / "
                f"{all_m.routines_oracle_print:,}"
                + _unreached_note(all_m.routines_oracle_exact_unreached)
            ),
        ),
        _summary_row(
            f"Oracle Reach Reports (#1520; module, census cases of {snap.reach_target_cases})",
            ", ".join(
                f"{m} ({n}/{snap.reach_target_cases})"
                for m, n in snap.reach_reports
                if m in port_manifest.CORE_ENGINE_MODULES
            )
            or "none",
            ", ".join(
                f"{m} ({n}/{snap.reach_target_cases})"
                for m, n in snap.reach_reports
            )
            or "none",
        ),
        _summary_row(
            "Full Routines (% excl. N/A and Deferred)",
            f"{core.pct_routines_full_excl_na_deferred:.1f}%",
            f"{all_m.pct_routines_full_excl_na_deferred:.1f}%",
        ),
        _summary_row(
            "Open `[Parity]` Issues (module-attributed)",
            f"{core.open_parity_issues:,}",
            f"{all_m.open_parity_issues:,} (of {snap.open_parity_total:,})",
        ),
        _summary_row(
            f"Rust Line Coverage ({snap.coverage_run_date})",
            _fmt_cov_cell(core.rust_lines_covered, core.rust_lines_total),
            _fmt_cov_cell(all_m.rust_lines_covered, all_m.rust_lines_total),
        ),
        _summary_row(
            f"Python Statement Coverage ({snap.coverage_run_date})",
            _fmt_cov_cell(
                core.python_statements_covered, core.python_statements_total
            ),
            _fmt_cov_cell(
                all_m.python_statements_covered, all_m.python_statements_total
            ),
        ),
        _summary_row(
            "Upstream Lines",
            f"{core.upstream_lines:,}",
            f"{all_m.upstream_lines:,}",
        ),
        _summary_row(
            "Lines in Full Routines",
            f"{core.lines_full:,}",
            f"{all_m.lines_full:,}",
        ),
        _summary_row(
            "Lines in Partial Routines",
            f"{core.lines_partial:,}",
            f"{all_m.lines_partial:,}",
        ),
        _summary_row(
            "Lines in Deferred-Scope Routines",
            core_def_lines_str,
            all_def_lines_str,
        ),
        _summary_row(
            "Lines in Out-of-Scope N/A Routines",
            f"{core.lines_na:,}",
            f"{all_m.lines_na:,}",
        ),
        _summary_row(
            "Lines in Not Yet Mapped Routines",
            f"{core.lines_unmapped:,}",
            f"{all_m.lines_unmapped:,}",
        ),
        _summary_row(
            "Lines Full (% excl. N/A and Deferred)",
            f"{core.pct_lines_full_excl_na_deferred:.1f}%",
            f"{all_m.pct_lines_full_excl_na_deferred:.1f}%",
        ),
    ]

    lines: list[str] = [
        banner,
        "# Phase B Module Scorecard",
        "",
        (
            f"Generated by `{RENDER_SCRIPT_REL}` against **MESA "
            f"`{snap.mesa_version}`** (commit {commit_short})."
        ),
        (
            f"Inputs: {rt_gen_link} ({pm_tree_link}, {tax_tree_link}), "
            f"`known_gaps.toml`, `baseline_run_26_4_1.json`, "
            f"{cov_json_link}, and {gh_json_link}."
        ),
        (
            "For file-level statuses, see the "
            "[Port Coverage Map](coverage-map.md) and "
            "[Live Progress Dashboard](progress-dashboard.md)."
        ),
        "",
        "## Summary Scorecard",
        "",
        (
            "| Metric | Core Engine (`star`+`binary`+`astero`+`star_data`) | "
            "All Modules |"
        ),
        "| :--- | ---: | ---: |",
        *summary_rows,
        "",
        "## Per-Module Routine Scorecard",
        "",
        (
            "Each module partitions every upstream routine across five "
            "disjoint buckets: `Full`, `Partial`, `Deferred Scope`, "
            "`Out-of-Scope N/A`, and `Not Yet Mapped`."
        ),
        (
            f"Open `[Parity]` counts come from {gh_json_link}; "
            f"nightly coverage (`{snap.coverage_run_date}`) aggregates "
            "each module's crates and Python subpackages."
        ),
        "",
        (
            "| Module | Files | Routines | Full | Partial | Deferred Scope | "
            "Out-of-Scope N/A | Not Yet Mapped | Oracle (`exact` / `print`) | "
            "% Full (excl. N/A & Deferred) | Open `[Parity]` | "
            "Rust Cov | Py Cov |"
        ),
        (
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: |"
        ),
    ]
    lines.extend(_format_routine_row(r) for r in snap.modules)
    lines.extend(
        [
            _format_routine_row(core, bold=True),
            _format_routine_row(all_m, bold=True),
            "",
            "## Per-Module Line-Weighted Breakdown",
            "",
            (
                "Own-line counts credit each procedure for its span minus "
                "contained subprocedures, plus lines outside routines."
            ),
            "",
            (
                "| Module | Upstream Lines | Full | Partial | "
                "Deferred Scope | Out-of-Scope N/A | Not Yet Mapped | "
                "Outside Routines | % Full (excl. N/A & Deferred) |"
            ),
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    lines.extend(_format_line_row(r) for r in snap.modules)
    lines.extend(
        [
            _format_line_row(core, bold=True),
            _format_line_row(all_m, bold=True),
            "",
            "## Coverage, Provenance & Known-Gaps Snapshot",
            "",
            "| Gate | Measured Value | Details Link |",
            "| :--- | :--- | :--- |",
            (
                f"| Checked `[[tests.oracles]]` claims | "
                f"{snap.oracle_claims_verified:,} / {snap.oracle_claims:,} "
                f"({snap.oracle_routines_exact:,} exact, "
                f"{snap.oracle_routines_print:,} print, "
                f"{snap.oracle_routines_not_counted:,} uncounted) | "
                f"{op_gen_link} |"
            ),
            (
                f"| Strict trajectory harness baseline | "
                f"{snap.baseline_passing:,} / {snap.baseline_total:,} passing "
                f"({snap.baseline_bit_identical:,} bit-identical, "
                f"{snap.baseline_case_gaps:,} baseline gaps) | "
                "[Per-Case Status History](case-status-history.md) |"
            ),
            (
                f"| Declared gaps (`known_gaps.toml`) | "
                f"{snap.known_case_gaps:,} case gaps, "
                f"{snap.known_test_gaps:,} test markers ({role_summary}) | "
                "[Declared Known Gaps](known-gaps.md) |"
            ),
            (
                f"| Nightly workspace coverage ({cov_meta}) | "
                f"Rust {rs_cov_tot}, Python {py_cov_tot} | "
                f"{cov_json_link} |"
            ),
            (
                f"| Open `[Parity]` tracker issues | "
                f"{snap.open_parity_total:,} open "
                f"({all_m.open_parity_issues:,} module-attributed, "
                f"{snap.open_parity_unassigned:,} cross-module) | "
                f"{gh_json_link} |"
            ),
            "",
            "## Category Definitions",
            "",
            (
                "- **Full**: The routine mapping resolves cleanly and covers "
                "every upstream branch and error path."
            ),
            (
                "- **Partial**: The routine mapping resolves, and "
                "`routine_map_partial` documents remaining omissions."
            ),
            (
                "- **Deferred Scope**: In-scope post-`v0.1.0` modules or "
                "routines tracked explicitly under open scope issues."
            ),
            (
                "- **Out-of-Scope N/A**: Fortran-only boilerplate, handle "
                "machinery, or excluded upstream subsystems declared in "
                "`port_status_na/`."
            ),
            (
                "- **Not Yet Mapped**: Routines not yet mapped in "
                "`port_manifest/`. Includes `stella` and `plotting` until "
                "scope reclassification lands."
            ),
            (
                "- **Oracle (`exact` / `print`)**: Full routines backed by "
                "provenance-checked MESA `26.4.1` exact (0 ULP) or "
                "print-precision comparisons."
            ),
            (
                "- **Coverage & Parity (`-`)**: Dash denotes zero mapped "
                "crates or Python subpackages (`star_data` structs live in "
                "`spyres-star`)."
            ),
            "",
        ]
    )
    return "\n".join(lines)
