# SPDX-License-Identifier: GPL-3.0-or-later
"""Invariant tests for ``benchmarks/migration_map/hooks.toml`` (#1820)."""

from __future__ import annotations

import json
import os
import pathlib
import re
import tomllib

import pytest

from spyres import cli
from spyres.extras.registry import HOOK_REGISTRY
from spyres.migrate import check, schema, store

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
REAL_MAP_DIR: pathlib.Path = REPO_ROOT / "benchmarks" / "migration_map"
HOOKS_TOML_PATH: pathlib.Path = REAL_MAP_DIR / "hooks.toml"
EXTRAS_ROUTINES_PATH: pathlib.Path = (
    REPO_ROOT / "benchmarks" / "history_harness" / "extras_routines.toml"
)

VALID_SCOPES: tuple[str, ...] = ("star", "binary", "astero")
SCOPE_RANK: dict[str, int] = {
    scope: idx for idx, scope in enumerate(VALID_SCOPES)
}

# Every procedure pointer declared in star_data/public/star_data_procedures.inc
# (MESA 26.4.1, 88 pointers).
STAR_DATA_PROCEDURE_HOOKS: tuple[str, ...] = (
    "star:finish_relax_step",
    "star:finished_relax",
    "star:how_many_extra_profile_header_items",
    "star:data_for_extra_profile_header_items",
    "star:how_many_extra_history_header_items",
    "star:data_for_extra_history_header_items",
    "star:extras_startup",
    "star:extras_check_model",
    "star:extras_start_step",
    "star:extras_finish_step",
    "star:extras_after_evolve",
    "star:other_remove_surface",
    "star:other_adjust_mdot",
    "star:other_j_for_adjust_J_lost",
    "star:other_after_solver_setmatrix",
    "star:other_after_struct_burn_mix",
    "star:other_before_struct_burn_mix",
    "star:other_wind",
    "star:other_accreting_state",
    "star:other_D_mix",
    "star:other_am_mixing",
    "star:other_momentum_implicit",
    "star:other_momentum",
    "star:other_pressure",
    "star:other_energy",
    "star:other_diffusion_coefficients",
    "star:other_energy_implicit",
    "star:other_eval_fp_ft",
    "star:other_eval_i_rot",
    "star:other_torque",
    "star:other_torque_implicit",
    "star:other_brunt",
    "star:other_brunt_smoothing",
    "star:other_build_initial_model",
    "star:other_cgrav",
    "star:other_mesh_delta_coeff_factor",
    "star:other_alpha_mlt",
    "star:other_opacity_factor",
    "star:other_diffusion_factor",
    "star:other_eps_grav",
    "star:other_rsp_linear_analysis",
    "star:other_rsp_build_model",
    "star:other_gradr_factor",
    "star:other_overshooting_scheme",
    "star:other_solver_monitor",
    "star:other_neu",
    "star:other_net_get",
    "star:other_split_burn",
    "star:other_adjust_mlt_gradT_fraction",
    "star:other_mlt_results",
    "star:other_after_set_mixing_info",
    "star:other_diffusion",
    "star:other_screening",
    "star:other_rate_get",
    "star:other_net_derivs",
    "star:other_surface_PT",
    "star:other_close_gaps",
    "star:other_kap_get",
    "star:other_kap_get_op_mono",
    "star:other_pgstar_plots_info",
    "star:how_many_other_mesh_fcns",
    "star:other_mesh_fcn_data",
    "star:other_write_pulsation_info",
    "star:other_get_pulsation_info",
    "star:other_photo_write",
    "star:other_photo_read",
    "star:other_new_generation",
    "star:other_set_current_to_old",
    "star:other_set_pgstar_controls",
    "star:other_astero_freq_corr",
    "star:other_timestep_limit",
    "star:how_many_extra_history_columns",
    "star:data_for_extra_history_columns",
    "star:how_many_extra_profile_columns",
    "star:data_for_extra_profile_columns",
    "star:how_many_binary_history_columns",
    "star:data_for_binary_history_columns",
    "star:how_many_extra_binary_history_columns",
    "star:data_for_extra_binary_history_columns",
    "star:other_export_pulse_data",
    "star:other_get_pulse_data",
    "star:other_edit_pulse_data",
    "star:binary_other_torque_implicit",
    "star:binary_other_torque",
    "star:binary_other_fp_ft",
    "star:binary_other_irot",
    "star:binary_deformation_switch_fraction",
    "star:binary_get_roche_potential",
)

# Star entry points and microphysics/step-work hooks outside procedures.inc.
STAR_EXTRA_HOOKS: tuple[str, ...] = (
    "star:extras_controls",
    "star:set_op_mono_factors",
    "star:set_rate_factors",
    "star:other_eos_frac",
    "star:other_eos_component",
    "star:other_eos_results",
    "star:other_elect_cond_opacity",
    "star:other_compton_opacity",
    "star:other_radiative_opacity",
)

# Every procedure pointer declared in binary/public/binary_data.inc (36).
BINARY_DATA_PROCEDURE_HOOKS: tuple[str, ...] = (
    "binary:other_rlo_mdot",
    "binary:other_check_implicit_rlo",
    "binary:other_implicit_function_to_solve",
    "binary:other_tsync",
    "binary:other_sync_spin_to_orbit",
    "binary:other_mdot_edd",
    "binary:other_adjust_mdots",
    "binary:other_accreted_material_j",
    "binary:other_jdot_mb",
    "binary:other_jdot_gr",
    "binary:other_jdot_ml",
    "binary:other_extra_jdot",
    "binary:other_jdot_ls",
    "binary:other_jdot_missing_wind",
    "binary:other_binary_wind_transfer",
    "binary:other_edot_tidal",
    "binary:other_edot_enhance",
    "binary:other_extra_edot",
    "binary:other_e2",
    "binary:other_pgbinary_plots_info",
    "binary:other_tidal_deformation_switch_function",
    "binary:other_CE_init",
    "binary:other_CE_rlo_mdot",
    "binary:other_CE_binary_evolve_step",
    "binary:other_CE_binary_finish_step",
    "binary:extras_binary_startup",
    "binary:extras_binary_start_step",
    "binary:extras_binary_check_model",
    "binary:extras_binary_finish_step",
    "binary:extras_binary_after_evolve",
    "binary:how_many_extra_binary_history_columns",
    "binary:data_for_extra_binary_history_columns",
    "binary:how_many_extra_binary_history_header_items",
    "binary:data_for_extra_binary_history_header_items",
    "binary:other_binary_photo_write",
    "binary:other_binary_photo_read",
)

BINARY_EXTRA_HOOKS: tuple[str, ...] = ("binary:extras_binary_controls",)

# Every hook declared in astero/public/astero_def.f90 (astero_other_procs +
# star_astero_procs, 13 pointers).
ASTERO_DEF_HOOKS: tuple[str, ...] = (
    "astero:other_after_get_chi2",
    "astero:other_adipls_mode_info",
    "astero:set_constraint_value",
    "astero:set_param",
    "astero:extras_startup",
    "astero:extras_controls",
    "astero:extras_check_model",
    "astero:extras_finish_step",
    "astero:extras_after_evolve",
    "astero:how_many_extra_history_columns",
    "astero:data_for_extra_history_columns",
    "astero:how_many_extra_profile_columns",
    "astero:data_for_extra_profile_columns",
)

# Maps (suite, file, token) from benchmarks/history_harness/extras_routines.toml
# to the corresponding canonical hook row(s) in hooks.toml.
_EXTRAS_ROLE_MAP: dict[tuple[str, str, str], tuple[str, ...]] = {
    ("astero", "run_star_extras.f90", "extras_after_evolve"): (
        "astero:extras_after_evolve",
    ),
    ("astero", "run_star_extras.f90", "extras_check_model"): (
        "astero:extras_check_model",
    ),
    ("astero", "run_star_extras.f90", "extras_startup"): (
        "astero:extras_startup",
    ),
    ("astero", "run_star_extras.f90", "my_other_adipls_mode_info"): (
        "astero:other_adipls_mode_info",
    ),
    ("astero", "run_star_extras.f90", "set_constraint_value"): (
        "astero:set_constraint_value",
    ),
    ("astero", "run_star_extras.f90", "set_param"): ("astero:set_param",),
    ("binary", "run_binary_extras.f90", "check_model"): (
        "binary:extras_binary_check_model",
    ),
    ("binary", "run_binary_extras.f90", "extra_binary_history_columns"): (
        "binary:how_many_extra_binary_history_columns",
        "binary:data_for_extra_binary_history_columns",
    ),
    ("binary", "run_binary_extras.f90", "extras_binary_after_evolve"): (
        "binary:extras_binary_after_evolve",
    ),
    ("binary", "run_binary_extras.f90", "extras_binary_startup"): (
        "binary:extras_binary_startup",
    ),
    ("binary", "run_binary_extras.f90", "finish_step"): (
        "binary:extras_binary_finish_step",
    ),
    ("binary", "run_star_extras.f90", "extra_star_history_columns"): (
        "star:how_many_extra_history_columns",
        "star:data_for_extra_history_columns",
    ),
    ("binary", "run_star_extras.f90", "other_wind_msun_yr"): (
        "star:extras_controls",
        "star:other_wind",
    ),
    ("star", "run_star_extras.f90", "compute_pmax_history_columns"): (
        "star:data_for_extra_history_columns",
    ),
    ("star", "run_star_extras.f90", "extra_history_columns"): (
        "star:how_many_extra_history_columns",
        "star:data_for_extra_history_columns",
    ),
    ("star", "run_star_extras.f90", "extra_history_header_items"): (
        "star:how_many_extra_history_header_items",
        "star:data_for_extra_history_header_items",
    ),
    ("star", "run_star_extras.f90", "extra_profile_columns"): (
        "star:how_many_extra_profile_columns",
        "star:data_for_extra_profile_columns",
    ),
    ("star", "run_star_extras.f90", "extra_profile_header_items"): (
        "star:how_many_extra_profile_header_items",
        "star:data_for_extra_profile_header_items",
    ),
    ("star", "run_star_extras.f90", "extras_after_evolve"): (
        "star:extras_after_evolve",
    ),
    ("star", "run_star_extras.f90", "extras_check_model"): (
        "star:extras_check_model",
    ),
    ("star", "run_star_extras.f90", "extras_controls"): (
        "star:extras_controls",
    ),
    ("star", "run_star_extras.f90", "extras_finish_step"): (
        "star:extras_finish_step",
    ),
    ("star", "run_star_extras.f90", "extras_start_step"): (
        "star:extras_start_step",
    ),
    ("star", "run_star_extras.f90", "extras_startup"): ("star:extras_startup",),
    ("star", "run_star_extras.f90", "other_adjust_mdot"): (
        "star:other_adjust_mdot",
    ),
    ("star", "run_star_extras.f90", "other_adjust_mlt_gradt_fraction_peclet"): (
        "star:other_adjust_mlt_gradT_fraction",
    ),
    ("star", "run_star_extras.f90", "other_alpha_mlt"): (
        "star:other_alpha_mlt",
    ),
    ("star", "run_star_extras.f90", "other_before_struct_burn_mix"): (
        "star:other_before_struct_burn_mix",
    ),
    ("star", "run_star_extras.f90", "other_build_initial_model"): (
        "star:other_build_initial_model",
    ),
    ("star", "run_star_extras.f90", "other_cgrav"): ("star:other_cgrav",),
    ("star", "run_star_extras.f90", "other_kap_get"): ("star:other_kap_get",),
    ("star", "run_star_extras.f90", "other_mesh_delta_coeff_factor"): (
        "star:other_mesh_delta_coeff_factor",
    ),
    ("star", "run_star_extras.f90", "other_mesh_functions"): (
        "star:how_many_other_mesh_fcns",
        "star:other_mesh_fcn_data",
    ),
    ("star", "run_star_extras.f90", "other_overshooting_scheme"): (
        "star:other_overshooting_scheme",
    ),
    ("star", "run_star_extras.f90", "other_photo_read"): (
        "star:other_photo_read",
    ),
    ("star", "run_star_extras.f90", "other_photo_write"): (
        "star:other_photo_write",
    ),
    ("star", "run_star_extras.f90", "other_rate_get"): ("star:other_rate_get",),
    ("star", "run_star_extras.f90", "other_rsp_build_model"): (
        "star:other_rsp_build_model",
    ),
    ("star", "run_star_extras.f90", "other_rsp_linear_analysis"): (
        "star:other_rsp_linear_analysis",
    ),
    ("star", "run_star_extras.f90", "other_screening"): (
        "star:other_screening",
    ),
    ("star", "run_star_extras.f90", "other_surface_pt"): (
        "star:other_surface_PT",
    ),
    ("star", "run_star_extras.f90", "other_timestep_limit"): (
        "star:other_timestep_limit",
    ),
    ("star", "run_star_extras.f90", "other_torque"): ("star:other_torque",),
    ("star", "run_star_extras.f90", "other_wind"): ("star:other_wind",),
    ("star", "run_star_extras.f90", "set_op_mono_factors"): (
        "star:set_op_mono_factors",
    ),
}

_PROC_DECL_RE = re.compile(r"^\s*procedure\b[^:]*::\s*(.+?)\s*$", re.IGNORECASE)


def _extract_inc_procedure_names(path: pathlib.Path) -> list[str]:
    """Parse bare procedure-pointer names from a MESA ``.inc`` include file."""
    names: list[str] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    idx = 0
    while idx < len(lines):
        raw = lines[idx].split("!", 1)[0].rstrip()
        if "procedure" not in raw.lower():
            idx += 1
            continue
        joined = raw
        while joined.endswith("&") and idx + 1 < len(lines):
            idx += 1
            cont = lines[idx].split("!", 1)[0].strip()
            joined = f"{joined[:-1].rstrip()} {cont}"
        match = _PROC_DECL_RE.match(joined)
        if match:
            rhs = match.group(1)
            for item in rhs.split(","):
                bare = item.split("=>", 1)[0].strip()
                if bare:
                    names.append(bare)
        idx += 1
    return names


def test_hooks_fragment_passes_cli_and_check_migration_map(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``hooks.toml`` passes ``check_migration_map`` and CLI ``map check``."""
    report = check.check_migration_map(REAL_MAP_DIR, REPO_ROOT)
    assert report.ok, report.errors
    assert not report.errors

    argv = [
        "map",
        "check",
        "--map-dir",
        str(REAL_MAP_DIR),
        "--repo-root",
        str(REPO_ROOT),
        "--json",
    ]
    mesa_env = os.environ.get("MESA_DIR")
    if mesa_env:
        mesa_candidate = pathlib.Path(mesa_env)
        if (mesa_candidate / "star_data" / "public").is_dir():
            argv.extend(["--mesa-dir", str(mesa_candidate)])

    rc = cli.main(argv)
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert not payload["errors"]
    assert payload["counts_by_kind"]["hook"] >= 126


def test_hooks_have_valid_scopes_and_unique_bare_names() -> None:
    """Every hook row uses a valid scope prefix with unique bare names."""
    loaded = store.load_migration_map(REAL_MAP_DIR)
    hook_rows = loaded.by_kind(schema.EntryKind.HOOK)
    assert hook_rows

    seed_rows = [
        row
        for row in hook_rows
        if row.identity_key in check.M0_SEED_IDENTITY_KEYS
    ]
    assert len(seed_rows) == 1
    assert seed_rows[0].mesa_name == "extras_startup"

    scoped_rows = [
        row
        for row in hook_rows
        if row.identity_key not in check.M0_SEED_IDENTITY_KEYS
    ]

    seen_by_scope: dict[str, set[str]] = {
        scope: set() for scope in VALID_SCOPES
    }
    sort_keys: list[tuple[int, str]] = []

    for row in scoped_rows:
        assert ":" in row.mesa_name, (
            f"hook {row.mesa_name!r} missing <scope>: prefix"
        )
        scope, bare = row.mesa_name.split(":", 1)
        assert scope in VALID_SCOPES, (
            f"unexpected hook scope {scope!r} in {row.mesa_name!r}"
        )
        assert bare and ":" not in bare, (
            f"invalid bare hook name in {row.mesa_name!r}"
        )
        bare_key = bare.lower()
        assert bare_key not in seen_by_scope[scope], (
            f"duplicate bare hook {bare!r} under scope {scope!r}"
        )
        seen_by_scope[scope].add(bare_key)
        sort_keys.append((SCOPE_RANK[scope], row.mesa_name.lower()))

        if row.status in schema.RUST_REQUIRED_STATUSES:
            assert row.rust_target, f"{row.mesa_name} missing rust_target"
            assert row.transform, f"{row.mesa_name} missing transform"
        if row.status in schema.ISSUES_REQUIRED_STATUSES:
            assert row.issues, f"{row.mesa_name} missing issues"

    assert sort_keys == sorted(sort_keys), (
        "hooks.toml rows must be sorted star:, then binary:, then astero:"
    )

    raw_text = HOOKS_TOML_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in raw_text, "unexpected em-dash in hooks.toml"


def test_extras_routines_hooks_map_to_implemented_rows() -> None:
    """Every hook in ``extras_routines.toml`` maps to a live Rust target."""
    loaded = store.load_migration_map(REAL_MAP_DIR)
    by_name: dict[str, schema.MigrationEntry] = {
        entry.mesa_name.lower(): entry
        for entry in loaded.by_kind(schema.EntryKind.HOOK)
    }

    with EXTRAS_ROUTINES_PATH.open("rb") as handle:
        data = tomllib.load(handle)
    cases = data.get("cases", [])
    assert cases, "extras_routines.toml yielded no cases"

    checked_hooks: set[str] = set()
    for case in cases:
        suite = str(case["suite"])
        for routine in case.get("routines", []):
            rfile = str(routine["file"])
            rname = str(routine["name"])
            rrole = str(routine["role"])

            keys_to_check: list[tuple[str, str, str]] = []
            if (suite, rfile, rrole) in _EXTRAS_ROLE_MAP:
                keys_to_check.append((suite, rfile, rrole))
            if (suite, rfile, rname) in _EXTRAS_ROLE_MAP:
                keys_to_check.append((suite, rfile, rname))

            for map_key in keys_to_check:
                for target_hook in _EXTRAS_ROLE_MAP[map_key]:
                    entry = by_name.get(target_hook.lower())
                    assert entry is not None, (
                        f"missing hook row {target_hook!r} for "
                        f"{suite}/{rfile} ({rname}, role={rrole})"
                    )
                    assert entry.status in {
                        schema.MigrationStatus.PORTED,
                        schema.MigrationStatus.PARTIAL,
                    }, (
                        f"exercised hook {target_hook!r} has status "
                        f"{entry.status.value!r}"
                    )
                    assert entry.rust_target, (
                        f"exercised hook {target_hook!r} has empty rust_target"
                    )
                    assert entry.transform, (
                        f"exercised hook {target_hook!r} has empty transform"
                    )
                    checked_hooks.add(target_hook)

    expected_exercised = {
        hook for hooks in _EXTRAS_ROLE_MAP.values() for hook in hooks
    }
    assert checked_hooks == expected_exercised


def test_hooks_coverage_and_optional_full_mesa_sync() -> None:
    """``hooks.toml`` covers every MESA 26.4.1 star, binary, and astero hook."""
    loaded = store.load_migration_map(REAL_MAP_DIR)
    hook_rows = [
        row
        for row in loaded.by_kind(schema.EntryKind.HOOK)
        if row.identity_key not in check.M0_SEED_IDENTITY_KEYS
    ]
    assert len(hook_rows) == 147, (
        f"expected 147 scoped hook rows, got {len(hook_rows)}"
    )

    by_name = {row.mesa_name.lower(): row for row in hook_rows}
    r8_landed = (
        "star:set_rate_factors",
        "binary:extras_binary_start_step",
        "astero:extras_controls",
        "astero:extras_startup",
        "astero:how_many_extra_history_columns",
        "astero:data_for_extra_history_columns",
    )
    for name in r8_landed:
        row = by_name[name]
        assert row.status == schema.MigrationStatus.PORTED, name
        assert not row.issues, (name, row.issues)

    closed_issues = {"#522", "#1820", "#1915", "#1921", "#1922"}
    unwired_rows = [
        row
        for row in hook_rows
        if row.status
        in {
            schema.MigrationStatus.PARTIAL,
            schema.MigrationStatus.UNIMPLEMENTED,
        }
    ]
    assert len(unwired_rows) == 23
    for row in unwired_rows:
        assert "#2010" in row.issues, (row.mesa_name, row.issues)
        assert not (set(row.issues) & closed_issues), (
            row.mesa_name,
            row.issues,
        )
    for row in hook_rows:
        assert not (set(row.issues) & closed_issues), (
            row.mesa_name,
            row.issues,
        )

    present = set(by_name)
    expected_all = (
        STAR_DATA_PROCEDURE_HOOKS
        + STAR_EXTRA_HOOKS
        + BINARY_DATA_PROCEDURE_HOOKS
        + BINARY_EXTRA_HOOKS
        + ASTERO_DEF_HOOKS
    )
    missing = [name for name in expected_all if name.lower() not in present]
    assert not missing, f"missing expected MESA hook rows: {missing}"

    mesa_env = os.environ.get("MESA_DIR")
    if mesa_env:
        mesa_root = pathlib.Path(mesa_env)
        star_inc = (
            mesa_root / "star_data" / "public" / "star_data_procedures.inc"
        )
        bin_inc = mesa_root / "binary" / "public" / "binary_data.inc"
        if star_inc.is_file() and bin_inc.is_file():
            star_procs = _extract_inc_procedure_names(star_inc)
            bin_procs = _extract_inc_procedure_names(bin_inc)
            assert len(star_procs) >= 88
            assert len(bin_procs) >= 36
            missing_star = [
                f"star:{name}"
                for name in star_procs
                if f"star:{name}".lower() not in present
            ]
            missing_bin = [
                f"binary:{name}"
                for name in bin_procs
                if f"binary:{name}".lower() not in present
            ]
            assert not missing_star, (
                f"star_data_procedures.inc hooks absent: {missing_star}"
            )
            assert not missing_bin, (
                f"binary_data.inc hooks absent: {missing_bin}"
            )


def test_hooks_toml_python_name_matches_hook_registry() -> None:
    """Every ``hooks.toml`` row matches ``HOOK_REGISTRY``."""
    raw = tomllib.loads(HOOKS_TOML_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = raw["rows"]
    implemented_statuses = frozenset(
        {"ported", "partial", "inert_unless_enabled"}
    )
    seen_implemented: set[str] = set()
    for row in rows:
        mesa_name = str(row["mesa_name"])
        status = str(row.get("status", ""))
        py_name = str(row.get("python_name", ""))
        if status in implemented_statuses:
            seen_implemented.add(mesa_name)
            assert mesa_name in HOOK_REGISTRY, (
                f"missing HOOK_REGISTRY entry for {mesa_name}"
            )
            _, expected = HOOK_REGISTRY[mesa_name]
            assert py_name == expected, (
                f"{mesa_name}: python_name {py_name!r} != {expected!r}"
            )
        else:
            assert py_name == "", (
                f"{mesa_name} ({status}): expected empty python_name, "
                f"got {py_name!r}"
            )
    assert seen_implemented == set(HOOK_REGISTRY.keys())
