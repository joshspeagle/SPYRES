# SPDX-License-Identifier: GPL-3.0-or-later
"""Dual-language (Rust + Python) skeleton generator for MESA extras files.

Consumes :mod:`spyres.migrate.extras_analyzer` and the TOML migration-map
fragments (``hooks.toml``, ``fields.toml``, ``fields_star.toml``, and
``controls*.toml``) to emit non-silently-translated Rust trait skeletons and
pure-Python handler stubs for a MESA ``work`` or ``test_suite`` case directory.

All Rust trait signatures, crate-root imports, and Python stub templates live
in one centralized registry inside this module so downstream trait freezes
(``X5``) and the Python extras API (``X5p``, ``#2003``) update a single place.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import sys
from collections.abc import Sequence
from typing import NoReturn

from spyres.migrate import _fortran_scan as scan
from spyres.migrate import extras_analyzer, store

ACCESSOR_TRACKING_ISSUE = "#1832"
UNMAPPED_LIFECYCLE_ISSUE = "#2015"
INDEX_CONVENTION_ISSUE = "#2246"
VALID_LANGS: tuple[str, ...] = ("both", "rust", "python")

# Star fields whose Rust/Python accessors return 0-based indices where MESA
# uses 1-based indexing (#2246). Keys are lowercase ``mesa_key`` values
# matching ``benchmarks/migration_map/fields_star.toml``.
ZERO_BASED_INDEX_FIELDS: dict[str, str] = {
    "star:i_lnd": "0-based solver slot (MESA is 1-based)",
    "star:i_lnt": "0-based solver slot (MESA is 1-based)",
    "star:i_lnr": "0-based solver slot (MESA is 1-based)",
    "star:i_lum": "0-based solver slot (MESA is 1-based)",
    "star:i_equl": "0-based solver slot (MESA is 1-based)",
    "star:i_dv_dt": "0-based solver slot (MESA is 1-based)",
    "star:i_du_dt": "0-based solver slot (MESA is 1-based)",
    "star:i_dlnd_dt": "0-based solver slot (MESA is 1-based)",
    "star:i_dlne_dt": "0-based solver slot (MESA is 1-based)",
    "star:i_alpha_rti": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_dalpha_rti_dt": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_w": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_detrb_dt": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_dj_rot_dt": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_dlnr_dt": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_equ_hp": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_equ_w_div_wc": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_hp": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_j_rot": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_u": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_v": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:i_w_div_wc": (
        "0-based optional solver slot; None when disabled (MESA is 1-based)"
    ),
    "star:co_core_k": (
        "0-based zone index (kbdy - 1); None when absent (MESA is 1-based)"
    ),
    "star:fe_core_k": (
        "0-based zone index (kbdy - 1); None when absent (MESA is 1-based)"
    ),
    "star:he_core_k": (
        "0-based zone index (kbdy - 1); None when absent (MESA is 1-based)"
    ),
    "star:neutron_rich_core_k": (
        "0-based zone index (kbdy - 1); None when absent (MESA is 1-based)"
    ),
    "star:one_core_k": (
        "0-based zone index (kbdy - 1); None when absent (MESA is 1-based)"
    ),
    "star:conv_bdy_loc": "0-based cell indices (I64Vec) (MESA is 1-based)",
    "star:mix_bdy_loc": "0-based cell indices (I64Vec) (MESA is 1-based)",
    "star:k_const_mass": "0-based zone index; 0 when unset (MESA is 1-based)",
    "star:net_iso": (
        "0-based species indices keyed by 1-based chem_id; "
        "-1 when absent (MESA is 1-based with 0 sentinel)"
    ),
}

_RUST_KEYWORDS: frozenset[str] = frozenset(
    {
        "as",
        "async",
        "await",
        "break",
        "const",
        "continue",
        "crate",
        "dyn",
        "else",
        "enum",
        "extern",
        "false",
        "fn",
        "for",
        "if",
        "impl",
        "in",
        "let",
        "loop",
        "match",
        "mod",
        "move",
        "mut",
        "pub",
        "ref",
        "return",
        "self",
        "static",
        "struct",
        "super",
        "trait",
        "true",
        "type",
        "unsafe",
        "use",
        "where",
        "while",
    }
)


@dataclasses.dataclass(frozen=True, slots=True)
class RustTraitSpec:
    """Centralized metadata for one target Rust extras trait."""

    scope: str
    trait_name: str
    trait_path: str
    struct_suffix: str
    source_relpath: str
    base_imports: tuple[str, ...]
    required_methods: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class RustHookTemplate:
    """Centralized signature template for one Rust trait hook method."""

    scope: str
    method_name: str
    signature: str
    params_sig: str
    return_type: str
    extra_imports: tuple[str, ...] = ()
    python_params: str = "*args: object, **kwargs: object"
    python_return: str = "object"


# Single centralized template registry for Rust traits and hook signatures.
# Prefer crate-root re-exports (spyres_star::*, spyres_binary::*,
# spyres_astero::*) so module reorganizations do not break generated stubs.
RUST_TRAIT_SPECS: dict[str, RustTraitSpec] = {
    "star": RustTraitSpec(
        scope="star",
        trait_name="StarExtras",
        trait_path="spyres_star::StarExtras",
        struct_suffix="StarExtras",
        source_relpath="crates/spyres-star/src/inlist/runner/extras_traits.rs",
        base_imports=("use spyres_star::StarExtras;",),
    ),
    "binary": RustTraitSpec(
        scope="binary",
        trait_name="BinaryExtras",
        trait_path="spyres_binary::BinaryExtras",
        struct_suffix="BinaryExtras",
        source_relpath="crates/spyres-binary/src/step/extras.rs",
        base_imports=("use spyres_binary::BinaryExtras;",),
    ),
    "astero": RustTraitSpec(
        scope="astero",
        trait_name="AsteroCaseHooks",
        trait_path="spyres_astero::AsteroCaseHooks",
        struct_suffix="AsteroHooks",
        source_relpath="crates/spyres-astero/src/search/driver/hooks.rs",
        base_imports=("use spyres_astero::AsteroCaseHooks;",),
        required_methods=("set_param", "set_constraint_value"),
    ),
}

_STAR_MOD = "use spyres_star::StarModel;"
_STAR_ERR = "use spyres_star::StarError;"
_STAR_DIR = "use spyres_star::ExtrasDirective;"
_INLIST = "use spyres_star::InlistBundle;"
_BIN_SYS = "use spyres_binary::BinarySystem;"
_BIN_ACT = "use spyres_binary::BinaryExtrasAction;"
_AST_CTRL = "use spyres_astero::AsteroSearchControls;"
_STD_PATH = "use std::path::Path;"

_PY_STAR_DIR = "str | dict[str, object] | tuple[str, object] | None"
_PY_BIN_ACT = "str | dict[str, object] | tuple[str, object] | None"
_PY_UPDATES = "dict[str, object] | None"
_PY_COLS = "list[tuple[str, float]]"
_PY_COLS_OPT = "list[tuple[str, float]] | None"
_PY_PROF_COLS_OPT = "list[tuple[str, list[float]]] | None"
_PY_HANDLE_OPT = "object | None"

RUST_TRAIT_METHODS: dict[tuple[str, str], RustHookTemplate] = {
    # --- StarExtras direct lifecycle & physics hooks ---
    ("star", "extras_controls"): RustHookTemplate(
        scope="star",
        method_name="extras_controls",
        signature=(
            "fn extras_controls(&mut self, model: &mut StarModel)"
            " -> Result<(), StarError>"
        ),
        params_sig="&mut self, model: &mut StarModel",
        return_type="Result<(), StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return=_PY_UPDATES,
    ),
    ("star", "extras_startup"): RustHookTemplate(
        scope="star",
        method_name="extras_startup",
        signature=(
            "fn extras_startup(&mut self, _m: &mut StarModel, _r: bool)"
            " -> Result<(), StarError>"
        ),
        params_sig="&mut self, _m: &mut StarModel, _r: bool",
        return_type="Result<(), StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object, restart: bool",
        python_return=_PY_UPDATES,
    ),
    ("star", "set_rate_factors"): RustHookTemplate(
        scope="star",
        method_name="set_rate_factors",
        signature=(
            "fn set_rate_factors(&mut self, model: &mut StarModel,"
            " net_info: &spyres_star::NetGeneralInfo) -> Result<(), StarError>"
        ),
        params_sig=(
            "&mut self, model: &mut StarModel,"
            " net_info: &spyres_star::NetGeneralInfo"
        ),
        return_type="Result<(), StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object, net_info: object",
        python_return="dict[str, float] | Sequence[float]",
    ),
    ("star", "extras_start_step"): RustHookTemplate(
        scope="star",
        method_name="extras_start_step",
        signature=(
            "fn extras_start_step(&mut self, _m: &mut StarModel)"
            " -> ExtrasDirective"
        ),
        params_sig="&mut self, _m: &mut StarModel",
        return_type="ExtrasDirective",
        extra_imports=(_STAR_MOD, _STAR_DIR),
        python_params="self, model: object",
        python_return=_PY_STAR_DIR,
    ),
    ("star", "extras_check_model"): RustHookTemplate(
        scope="star",
        method_name="extras_check_model",
        signature=(
            "fn extras_check_model(&mut self, _m: &mut StarModel)"
            " -> ExtrasDirective"
        ),
        params_sig="&mut self, _m: &mut StarModel",
        return_type="ExtrasDirective",
        extra_imports=(_STAR_MOD, _STAR_DIR),
        python_params="self, model: object",
        python_return=_PY_STAR_DIR,
    ),
    ("star", "extras_finish_step"): RustHookTemplate(
        scope="star",
        method_name="extras_finish_step",
        signature=(
            "fn extras_finish_step(&mut self, _m: &mut StarModel)"
            " -> ExtrasDirective"
        ),
        params_sig="&mut self, _m: &mut StarModel",
        return_type="ExtrasDirective",
        extra_imports=(_STAR_MOD, _STAR_DIR),
        python_params="self, model: object",
        python_return=_PY_STAR_DIR,
    ),
    ("star", "extras_after_evolve"): RustHookTemplate(
        scope="star",
        method_name="extras_after_evolve",
        signature=(
            "fn extras_after_evolve(&mut self, _m: &mut StarModel)"
            " -> Result<(), StarError>"
        ),
        params_sig="&mut self, _m: &mut StarModel",
        return_type="Result<(), StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return="None",
    ),
    ("star", "other_new_generation"): RustHookTemplate(
        scope="star",
        method_name="other_new_generation",
        signature=(
            "fn other_new_generation(&mut self, _m: &mut StarModel)"
            " -> Result<(), StarError>"
        ),
        params_sig="&mut self, _m: &mut StarModel",
        return_type="Result<(), StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return="None",
    ),
    ("star", "other_set_current_to_old"): RustHookTemplate(
        scope="star",
        method_name="other_set_current_to_old",
        signature="fn other_set_current_to_old(&mut self, _m: &mut StarModel)",
        params_sig="&mut self, _m: &mut StarModel",
        return_type="()",
        extra_imports=(_STAR_MOD,),
        python_params="self, model: object",
        python_return="None",
    ),
    ("star", "other_timestep_limit"): RustHookTemplate(
        scope="star",
        method_name="other_timestep_limit",
        signature=(
            "fn other_timestep_limit(&mut self, _m: &mut StarModel,"
            " _skip_hard_limit: bool, _dt: f64) -> (ExtrasDirective, f64)"
        ),
        params_sig=(
            "&mut self, _m: &mut StarModel, _skip_hard_limit: bool, _dt: f64"
        ),
        return_type="(ExtrasDirective, f64)",
        extra_imports=(_STAR_MOD, _STAR_DIR),
        python_params="self, model: object, skip_hard_limit: bool, dt: float",
        python_return=(
            "float | str | dict[str, object] | tuple[str, object] | None"
        ),
    ),
    ("star", "finish_relax_step"): RustHookTemplate(
        scope="star",
        method_name="finish_relax_step",
        signature=(
            "fn finish_relax_step(&mut self, _m: &mut StarModel)"
            " -> ExtrasDirective"
        ),
        params_sig="&mut self, _m: &mut StarModel",
        return_type="ExtrasDirective",
        extra_imports=(_STAR_MOD, _STAR_DIR),
        python_params="self, model: object",
        python_return=_PY_STAR_DIR,
    ),
    ("star", "finished_relax"): RustHookTemplate(
        scope="star",
        method_name="finished_relax",
        signature="fn finished_relax(&mut self, _m: &mut StarModel)",
        params_sig="&mut self, _m: &mut StarModel",
        return_type="()",
        extra_imports=(_STAR_MOD,),
        python_params="self, model: object",
        python_return="None",
    ),
    ("star", "other_wind"): RustHookTemplate(
        scope="star",
        method_name="other_wind",
        signature=(
            "fn other_wind(&self, _m: &StarModel, _l: f64, _ms: f64,"
            " _r: f64, _t: f64) -> Result<Option<f64>, StarError>"
        ),
        params_sig="&self, _m: &StarModel, _l: f64, _ms: f64, _r: f64, _t: f64",
        return_type="Result<Option<f64>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params=(
            "self, model: object, l_surf: float, m_surf: float,"
            " r_surf: float, t_surf: float"
        ),
        python_return="float | None",
    ),
    ("star", "other_adjust_mdot"): RustHookTemplate(
        scope="star",
        method_name="other_adjust_mdot",
        signature=(
            "fn other_adjust_mdot(&mut self, _m: &mut StarModel,"
            " _current_mdot: f64) -> Result<Option<f64>, StarError>"
        ),
        params_sig="&mut self, _m: &mut StarModel, _current_mdot: f64",
        return_type="Result<Option<f64>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object, current_mdot: float",
        python_return="float | dict[str, object] | None",
    ),
    ("star", "other_torque"): RustHookTemplate(
        scope="star",
        method_name="other_torque",
        signature="fn other_torque(&self, _m: &StarModel) -> Option<Vec<f64>>",
        params_sig="&self, _m: &StarModel",
        return_type="Option<Vec<f64>>",
        extra_imports=(_STAR_MOD,),
        python_params="self, model: object",
        python_return="list[float] | None",
    ),
    ("star", "other_torque_implicit"): RustHookTemplate(
        scope="star",
        method_name="other_torque_implicit",
        signature=(
            "fn other_torque_implicit(&mut self, _m: &mut StarModel)"
            " -> Result<(), StarError>"
        ),
        params_sig="&mut self, _m: &mut StarModel",
        return_type="Result<(), StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return="None",
    ),
    ("star", "other_remove_surface"): RustHookTemplate(
        scope="star",
        method_name="other_remove_surface",
        signature=(
            "fn other_remove_surface(&mut self, m: &mut StarModel)"
            " -> Result<usize, StarError>"
        ),
        params_sig="&mut self, m: &mut StarModel",
        return_type="Result<usize, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return="int",
    ),
    ("star", "other_pressure"): RustHookTemplate(
        scope="star",
        method_name="other_pressure",
        signature=(
            "fn other_pressure(&mut self, m: &mut StarModel)"
            " -> Result<(), StarError>"
        ),
        params_sig="&mut self, m: &mut StarModel",
        return_type="Result<(), StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return="None",
    ),
    ("star", "other_energy"): RustHookTemplate(
        scope="star",
        method_name="other_energy",
        signature="fn other_energy(&self, _m: &StarModel) -> Option<Vec<f64>>",
        params_sig="&self, _m: &StarModel",
        return_type="Option<Vec<f64>>",
        extra_imports=(_STAR_MOD,),
        python_params="self, model: object",
        python_return="list[float] | None",
    ),
    ("star", "other_build_initial_model"): RustHookTemplate(
        scope="star",
        method_name="other_build_initial_model",
        signature=(
            "fn other_build_initial_model(&mut self, _model: &mut StarModel,"
            " _bundle: &InlistBundle) -> Result<bool, StarError>"
        ),
        params_sig="&mut self, _model: &mut StarModel, _bundle: &InlistBundle",
        return_type="Result<bool, StarError>",
        extra_imports=(_STAR_MOD, _INLIST, _STAR_ERR),
        python_params="self, model: object, bundle: object",
        python_return="object | None",
    ),
    ("star", "other_rsp_build_model"): RustHookTemplate(
        scope="star",
        method_name="other_rsp_build_model",
        signature=(
            "fn other_rsp_build_model(&mut self, _model: &mut StarModel,"
            " _bundle: &InlistBundle)"
            " -> Result<Option<RspBuildOutcome>, StarError>"
        ),
        params_sig="&mut self, _model: &mut StarModel, _bundle: &InlistBundle",
        return_type="Result<Option<RspBuildOutcome>, StarError>",
        extra_imports=(
            _STAR_MOD,
            _INLIST,
            "use spyres_star::RspBuildOutcome;",
            _STAR_ERR,
        ),
        python_params="self, model: object, bundle: object",
        python_return="int | str | tuple[str, str] | None",
    ),
    ("star", "other_rsp_linear_analysis"): RustHookTemplate(
        scope="star",
        method_name="other_rsp_linear_analysis",
        signature=(
            "fn other_rsp_linear_analysis(&mut self, _model: &mut StarModel,"
            " _chem: &spyres_star::RspChemCache, _log_dir: Option<&Path>)"
            " -> Result<bool, StarError>"
        ),
        params_sig=(
            "&mut self, _model: &mut StarModel,"
            " _chem: &spyres_star::RspChemCache, _log_dir: Option<&Path>"
        ),
        return_type="Result<bool, StarError>",
        extra_imports=(_STAR_MOD, _STD_PATH, _STAR_ERR),
        python_params="self, model: object, chem: object, log_dir: object",
        python_return="bool | dict[str, object] | None",
    ),
    ("star", "extra_history_columns"): RustHookTemplate(
        scope="star",
        method_name="extra_history_columns",
        signature=(
            "fn extra_history_columns(&self, _m: &StarModel)"
            " -> Result<Vec<(String, f64)>, StarError>"
        ),
        params_sig="&self, _m: &StarModel",
        return_type="Result<Vec<(String, f64)>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return=_PY_COLS,
    ),
    ("star", "extra_profile_columns"): RustHookTemplate(
        scope="star",
        method_name="extra_profile_columns",
        signature=(
            "fn extra_profile_columns(&self, _m: &StarModel)"
            " -> Result<Vec<(String, Vec<f64>)>, StarError>"
        ),
        params_sig="&self, _m: &StarModel",
        return_type="Result<Vec<(String, Vec<f64>)>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return=_PY_PROF_COLS_OPT,
    ),
    ("star", "extra_history_header_items"): RustHookTemplate(
        scope="star",
        method_name="extra_history_header_items",
        signature=(
            "fn extra_history_header_items(&self, _m: &StarModel)"
            " -> Result<Vec<(String, f64)>, StarError>"
        ),
        params_sig="&self, _m: &StarModel",
        return_type="Result<Vec<(String, f64)>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return=_PY_COLS_OPT,
    ),
    ("star", "extra_profile_header_items"): RustHookTemplate(
        scope="star",
        method_name="extra_profile_header_items",
        signature=(
            "fn extra_profile_header_items(&self, _m: &StarModel)"
            " -> Result<Vec<(String, f64)>, StarError>"
        ),
        params_sig="&self, _m: &StarModel",
        return_type="Result<Vec<(String, f64)>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return=_PY_COLS_OPT,
    ),
    ("star", "other_photo_write"): RustHookTemplate(
        scope="star",
        method_name="other_photo_write",
        signature=(
            "fn other_photo_write(&self, _m: &StarModel)"
            " -> Result<Vec<Vec<u8>>, StarError>"
        ),
        params_sig="&self, _m: &StarModel",
        return_type="Result<Vec<Vec<u8>>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return="list[bytes] | None",
    ),
    ("star", "other_photo_read"): RustHookTemplate(
        scope="star",
        method_name="other_photo_read",
        signature=(
            "fn other_photo_read(&mut self, _m: &mut StarModel,"
            " records: &[Vec<u8>]) -> Result<(), StarError>"
        ),
        params_sig="&mut self, _m: &mut StarModel, records: &[Vec<u8>]",
        return_type="Result<(), StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object, records: object",
        python_return=_PY_UPDATES,
    ),
    # --- StarExtras handle-getter hooks ---
    ("star", "other_overshooting_scheme_handle"): RustHookTemplate(
        scope="star",
        method_name="other_overshooting_scheme_handle",
        signature=(
            "fn other_overshooting_scheme_handle(&self)"
            " -> Option<spyres_star::state::aux_hooks::"
            "OtherOvershootingSchemeHandle>"
        ),
        params_sig="&self",
        return_type=(
            "Option<spyres_star::state::aux_hooks::"
            "OtherOvershootingSchemeHandle>"
        ),
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_adjust_mlt_gradt_fraction_handle"): RustHookTemplate(
        scope="star",
        method_name="other_adjust_mlt_gradt_fraction_handle",
        signature=(
            "fn other_adjust_mlt_gradt_fraction_handle(&self)"
            " -> Option<spyres_star::state::aux_hooks::"
            "OtherAdjustMltGradtFractionHandle>"
        ),
        params_sig="&self",
        return_type=(
            "Option<spyres_star::state::aux_hooks::"
            "OtherAdjustMltGradtFractionHandle>"
        ),
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_cgrav_handle"): RustHookTemplate(
        scope="star",
        method_name="other_cgrav_handle",
        signature=(
            "fn other_cgrav_handle(&self)"
            " -> Option<spyres_star::state::aux_hooks::StarModelHookHandle>"
        ),
        params_sig="&self",
        return_type="Option<spyres_star::state::aux_hooks::StarModelHookHandle>",
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_alpha_mlt_handle"): RustHookTemplate(
        scope="star",
        method_name="other_alpha_mlt_handle",
        signature=(
            "fn other_alpha_mlt_handle(&self)"
            " -> Option<spyres_star::state::aux_hooks::StarModelHookHandle>"
        ),
        params_sig="&self",
        return_type="Option<spyres_star::state::aux_hooks::StarModelHookHandle>",
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_before_struct_burn_mix_handle"): RustHookTemplate(
        scope="star",
        method_name="other_before_struct_burn_mix_handle",
        signature=(
            "fn other_before_struct_burn_mix_handle(&self)"
            " -> Option<spyres_star::state::aux_hooks::"
            "OtherBeforeStructBurnMixHandle>"
        ),
        params_sig="&self",
        return_type=(
            "Option<spyres_star::state::aux_hooks::"
            "OtherBeforeStructBurnMixHandle>"
        ),
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_close_gaps_handle"): RustHookTemplate(
        scope="star",
        method_name="other_close_gaps_handle",
        signature=(
            "fn other_close_gaps_handle(&self)"
            " -> Option<spyres_star::state::aux_hooks::OtherCloseGapsHandle>"
        ),
        params_sig="&self",
        return_type=(
            "Option<spyres_star::state::aux_hooks::OtherCloseGapsHandle>"
        ),
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_kap_get_handle"): RustHookTemplate(
        scope="star",
        method_name="other_kap_get_handle",
        signature=(
            "fn other_kap_get_handle(&self)"
            " -> Option<spyres_star::micro::other_hooks::OtherKapGetHandle>"
        ),
        params_sig="&self",
        return_type=(
            "Option<spyres_star::micro::other_hooks::OtherKapGetHandle>"
        ),
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_mesh_delta_coeff_factor_handle"): RustHookTemplate(
        scope="star",
        method_name="other_mesh_delta_coeff_factor_handle",
        signature=(
            "fn other_mesh_delta_coeff_factor_handle(&self)"
            " -> Option<spyres_star::OtherMeshDeltaCoeffFactorHandle>"
        ),
        params_sig="&self",
        return_type="Option<spyres_star::OtherMeshDeltaCoeffFactorHandle>",
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_mesh_functions_handle"): RustHookTemplate(
        scope="star",
        method_name="other_mesh_functions_handle",
        signature=(
            "fn other_mesh_functions_handle(&self)"
            " -> Option<spyres_star::OtherMeshFunctionsHandle>"
        ),
        params_sig="&self",
        return_type="Option<spyres_star::OtherMeshFunctionsHandle>",
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_rate_get_handle"): RustHookTemplate(
        scope="star",
        method_name="other_rate_get_handle",
        signature=(
            "fn other_rate_get_handle(&self)"
            " -> Option<spyres_star::micro::other_hooks::OtherRateGetHandle>"
        ),
        params_sig="&self",
        return_type=(
            "Option<spyres_star::micro::other_hooks::OtherRateGetHandle>"
        ),
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_screening_handle"): RustHookTemplate(
        scope="star",
        method_name="other_screening_handle",
        signature=(
            "fn other_screening_handle(&self)"
            " -> Option<spyres_star::micro::other_hooks::OtherScreeningHandle>"
        ),
        params_sig="&self",
        return_type=(
            "Option<spyres_star::micro::other_hooks::OtherScreeningHandle>"
        ),
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_surface_pt_handle"): RustHookTemplate(
        scope="star",
        method_name="other_surface_pt_handle",
        signature=(
            "fn other_surface_pt_handle(&self)"
            " -> Option<spyres_star::state::aux_hooks::OtherSurfacePtHandle>"
        ),
        params_sig="&self",
        return_type=(
            "Option<spyres_star::state::aux_hooks::OtherSurfacePtHandle>"
        ),
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "other_eval_fp_ft_handle"): RustHookTemplate(
        scope="star",
        method_name="other_eval_fp_ft_handle",
        signature=(
            "fn other_eval_fp_ft_handle(&self)"
            " -> Option<spyres_star::state::aux_hooks::OtherEvalFpFtHandle>"
        ),
        params_sig="&self",
        return_type=(
            "Option<spyres_star::state::aux_hooks::OtherEvalFpFtHandle>"
        ),
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    ("star", "set_op_mono_factors_handle"): RustHookTemplate(
        scope="star",
        method_name="set_op_mono_factors_handle",
        signature=(
            "fn set_op_mono_factors_handle(&self)"
            " -> Option<spyres_star::micro::other_hooks::"
            "SetOpMonoFactorsHandle>"
        ),
        params_sig="&self",
        return_type=(
            "Option<spyres_star::micro::other_hooks::SetOpMonoFactorsHandle>"
        ),
        python_params="self",
        python_return=_PY_HANDLE_OPT,
    ),
    # --- BinaryExtras hooks ---
    ("binary", "startup"): RustHookTemplate(
        scope="binary",
        method_name="startup",
        signature=(
            "fn startup(&mut self, _bin: &mut BinarySystem, _restart: bool)"
            " -> BinaryExtrasAction"
        ),
        params_sig="&mut self, _bin: &mut BinarySystem, _restart: bool",
        return_type="BinaryExtrasAction",
        extra_imports=(_BIN_SYS, _BIN_ACT),
        python_params="self, binary_system: object, restart: bool",
        python_return=_PY_BIN_ACT,
    ),
    ("binary", "start_step"): RustHookTemplate(
        scope="binary",
        method_name="start_step",
        signature=(
            "fn start_step(&mut self, _bin: &mut BinarySystem)"
            " -> Result<BinaryExtrasAction, StarError>"
        ),
        params_sig="&mut self, _bin: &mut BinarySystem",
        return_type="Result<BinaryExtrasAction, StarError>",
        extra_imports=(_BIN_SYS, _BIN_ACT, _STAR_ERR),
        python_params="self, binary_system: object",
        python_return=_PY_BIN_ACT,
    ),
    ("binary", "check_model"): RustHookTemplate(
        scope="binary",
        method_name="check_model",
        signature=(
            "fn check_model(&mut self, _bin: &mut BinarySystem)"
            " -> BinaryExtrasAction"
        ),
        params_sig="&mut self, _bin: &mut BinarySystem",
        return_type="BinaryExtrasAction",
        extra_imports=(_BIN_SYS, _BIN_ACT),
        python_params="self, binary_system: object",
        python_return=_PY_BIN_ACT,
    ),
    ("binary", "finish_step"): RustHookTemplate(
        scope="binary",
        method_name="finish_step",
        signature=(
            "fn finish_step(&mut self, _bin: &mut BinarySystem)"
            " -> BinaryExtrasAction"
        ),
        params_sig="&mut self, _bin: &mut BinarySystem",
        return_type="BinaryExtrasAction",
        extra_imports=(_BIN_SYS, _BIN_ACT),
        python_params="self, binary_system: object",
        python_return=_PY_BIN_ACT,
    ),
    ("binary", "after_evolve"): RustHookTemplate(
        scope="binary",
        method_name="after_evolve",
        signature=(
            "fn after_evolve(&mut self, _bin: &mut BinarySystem)"
            " -> Result<(), StarError>"
        ),
        params_sig="&mut self, _bin: &mut BinarySystem",
        return_type="Result<(), StarError>",
        extra_imports=(_BIN_SYS, _STAR_ERR),
        python_params="self, binary_system: object",
        python_return="None",
    ),
    ("binary", "extra_binary_history_columns"): RustHookTemplate(
        scope="binary",
        method_name="extra_binary_history_columns",
        signature=(
            "fn extra_binary_history_columns(&self, _bin: &BinarySystem)"
            " -> Vec<(String, f64)>"
        ),
        params_sig="&self, _bin: &BinarySystem",
        return_type="Vec<(String, f64)>",
        extra_imports=(_BIN_SYS,),
        python_params="self, binary_system: object",
        python_return=_PY_COLS,
    ),
    ("binary", "extra_binary_history_header_items"): RustHookTemplate(
        scope="binary",
        method_name="extra_binary_history_header_items",
        signature=(
            "fn extra_binary_history_header_items(&self, _bin: &BinarySystem)"
            " -> Vec<(String, f64)>"
        ),
        params_sig="&self, _bin: &BinarySystem",
        return_type="Vec<(String, f64)>",
        extra_imports=(_BIN_SYS,),
        python_params="self, binary_system: object",
        python_return=_PY_COLS,
    ),
    ("binary", "other_wind_msun_yr"): RustHookTemplate(
        scope="binary",
        method_name="other_wind_msun_yr",
        signature=(
            "fn other_wind_msun_yr(&mut self, _star: &StarModel,"
            " _star_idx: usize, _ignore_rlof_flag: bool)"
            " -> Result<Option<f64>, StarError>"
        ),
        params_sig=(
            "&mut self, _star: &StarModel, _star_idx: usize,"
            " _ignore_rlof_flag: bool"
        ),
        return_type="Result<Option<f64>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params=(
            "self, star: object, star_idx: int, ignore_rlof_flag: bool"
        ),
        python_return="float | None",
    ),
    # --- AsteroCaseHooks ---
    ("astero", "set_param"): RustHookTemplate(
        scope="astero",
        method_name="set_param",
        signature=(
            "fn set_param(&mut self, bundle: &mut InlistBundle,"
            " ctrl: &spyres_astero::AsteroSearchControls,"
            " name: &str, val: f64) -> Result<(), StarError>"
        ),
        params_sig=(
            "&mut self, bundle: &mut InlistBundle,"
            " ctrl: &spyres_astero::AsteroSearchControls,"
            " name: &str, val: f64"
        ),
        return_type="Result<(), StarError>",
        extra_imports=(_INLIST, _STAR_ERR),
        python_params=(
            "self, bundle: object, ctrl: object, name: str, val: float"
        ),
        python_return=_PY_UPDATES,
    ),
    ("astero", "set_constraint_value"): RustHookTemplate(
        scope="astero",
        method_name="set_constraint_value",
        signature=(
            "fn set_constraint_value(&mut self, model: &StarModel,"
            " ctrl: &spyres_astero::AsteroSearchControls, name: &str)"
            " -> Result<f64, StarError>"
        ),
        params_sig=(
            "&mut self, model: &StarModel,"
            " ctrl: &spyres_astero::AsteroSearchControls, name: &str"
        ),
        return_type="Result<f64, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object, ctrl: object, name: str",
        python_return="float | str",
    ),
    ("astero", "extras_controls"): RustHookTemplate(
        scope="astero",
        method_name="extras_controls",
        signature=(
            "fn extras_controls(&mut self, _bundle: &mut InlistBundle,"
            " _ctrl: &spyres_astero::AsteroSearchControls)"
            " -> Result<(), StarError>"
        ),
        params_sig=(
            "&mut self, _bundle: &mut InlistBundle,"
            " _ctrl: &spyres_astero::AsteroSearchControls"
        ),
        return_type="Result<(), StarError>",
        extra_imports=(_INLIST, _STAR_ERR),
        python_params="self, bundle: object, ctrl: object",
        python_return=_PY_UPDATES,
    ),
    ("astero", "extras_startup"): RustHookTemplate(
        scope="astero",
        method_name="extras_startup",
        signature=(
            "fn extras_startup(&mut self, _model: &mut StarModel,"
            " _restart: bool) -> Result<(), StarError>"
        ),
        params_sig="&mut self, _model: &mut StarModel, _restart: bool",
        return_type="Result<(), StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object, restart: bool",
        python_return=_PY_UPDATES,
    ),
    ("astero", "extras_check_model"): RustHookTemplate(
        scope="astero",
        method_name="extras_check_model",
        signature=(
            "fn extras_check_model(&mut self, _model: &mut StarModel)"
            " -> ExtrasDirective"
        ),
        params_sig="&mut self, _model: &mut StarModel",
        return_type="ExtrasDirective",
        extra_imports=(_STAR_MOD, _STAR_DIR),
        python_params="self, model: object",
        python_return=_PY_STAR_DIR,
    ),
    ("astero", "extras_finish_step"): RustHookTemplate(
        scope="astero",
        method_name="extras_finish_step",
        signature=(
            "fn extras_finish_step(&mut self, _model: &mut StarModel)"
            " -> ExtrasDirective"
        ),
        params_sig="&mut self, _model: &mut StarModel",
        return_type="ExtrasDirective",
        extra_imports=(_STAR_MOD, _STAR_DIR),
        python_params="self, model: object",
        python_return=_PY_STAR_DIR,
    ),
    ("astero", "extras_after_evolve"): RustHookTemplate(
        scope="astero",
        method_name="extras_after_evolve",
        signature=(
            "fn extras_after_evolve(&mut self, _model: &StarModel,"
            " _best_chi2: f64) -> Result<Option<String>, StarError>"
        ),
        params_sig="&mut self, _model: &StarModel, _best_chi2: f64",
        return_type="Result<Option<String>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object, best_chi2: float",
        python_return="str | dict[str, object] | None",
    ),
    ("astero", "extra_history_columns"): RustHookTemplate(
        scope="astero",
        method_name="extra_history_columns",
        signature=(
            "fn extra_history_columns(&self, _model: &StarModel)"
            " -> Result<Vec<(String, f64)>, StarError>"
        ),
        params_sig="&self, _model: &StarModel",
        return_type="Result<Vec<(String, f64)>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return=_PY_COLS,
    ),
    ("astero", "extra_profile_columns"): RustHookTemplate(
        scope="astero",
        method_name="extra_profile_columns",
        signature=(
            "fn extra_profile_columns(&self, _model: &StarModel)"
            " -> Result<Vec<(String, Vec<f64>)>, StarError>"
        ),
        params_sig="&self, _model: &StarModel",
        return_type="Result<Vec<(String, Vec<f64>)>, StarError>",
        extra_imports=(_STAR_MOD, _STAR_ERR),
        python_params="self, model: object",
        python_return="list[tuple[str, list[float]]]",
    ),
}

# Mapping from MESA "<scope>:<hook_name>" to canonical Rust trait method name
# in RUST_TRAIT_METHODS (handles combined pairs and handle getters).
MESA_HOOK_TO_TRAIT_METHOD: dict[str, tuple[str, str]] = {
    "star:extras_controls": ("star", "extras_controls"),
    "star:extras_startup": ("star", "extras_startup"),
    "star:set_rate_factors": ("star", "set_rate_factors"),
    "star:extras_start_step": ("star", "extras_start_step"),
    "star:extras_check_model": ("star", "extras_check_model"),
    "star:extras_finish_step": ("star", "extras_finish_step"),
    "star:extras_after_evolve": ("star", "extras_after_evolve"),
    "star:other_new_generation": ("star", "other_new_generation"),
    "star:other_set_current_to_old": ("star", "other_set_current_to_old"),
    "star:other_timestep_limit": ("star", "other_timestep_limit"),
    "star:finish_relax_step": ("star", "finish_relax_step"),
    "star:finished_relax": ("star", "finished_relax"),
    "star:other_wind": ("star", "other_wind"),
    "star:other_adjust_mdot": ("star", "other_adjust_mdot"),
    "star:other_torque": ("star", "other_torque"),
    "star:other_torque_implicit": ("star", "other_torque_implicit"),
    "star:other_remove_surface": ("star", "other_remove_surface"),
    "star:other_pressure": ("star", "other_pressure"),
    "star:other_energy": ("star", "other_energy"),
    "star:other_build_initial_model": ("star", "other_build_initial_model"),
    "star:other_rsp_build_model": ("star", "other_rsp_build_model"),
    "star:other_rsp_linear_analysis": ("star", "other_rsp_linear_analysis"),
    "star:how_many_extra_history_columns": ("star", "extra_history_columns"),
    "star:data_for_extra_history_columns": ("star", "extra_history_columns"),
    "star:how_many_extra_profile_columns": ("star", "extra_profile_columns"),
    "star:data_for_extra_profile_columns": ("star", "extra_profile_columns"),
    "star:how_many_extra_history_header_items": (
        "star",
        "extra_history_header_items",
    ),
    "star:data_for_extra_history_header_items": (
        "star",
        "extra_history_header_items",
    ),
    "star:how_many_extra_profile_header_items": (
        "star",
        "extra_profile_header_items",
    ),
    "star:data_for_extra_profile_header_items": (
        "star",
        "extra_profile_header_items",
    ),
    "star:other_photo_write": ("star", "other_photo_write"),
    "star:other_photo_read": ("star", "other_photo_read"),
    "star:other_overshooting_scheme": (
        "star",
        "other_overshooting_scheme_handle",
    ),
    "star:other_adjust_mlt_gradt_fraction": (
        "star",
        "other_adjust_mlt_gradt_fraction_handle",
    ),
    "star:other_cgrav": ("star", "other_cgrav_handle"),
    "star:other_alpha_mlt": ("star", "other_alpha_mlt_handle"),
    "star:other_before_struct_burn_mix": (
        "star",
        "other_before_struct_burn_mix_handle",
    ),
    "star:other_close_gaps": ("star", "other_close_gaps_handle"),
    "star:other_kap_get": ("star", "other_kap_get_handle"),
    "star:other_mesh_delta_coeff_factor": (
        "star",
        "other_mesh_delta_coeff_factor_handle",
    ),
    "star:how_many_other_mesh_fcns": ("star", "other_mesh_functions_handle"),
    "star:other_mesh_fcn_data": ("star", "other_mesh_functions_handle"),
    "star:other_rate_get": ("star", "other_rate_get_handle"),
    "star:other_screening": ("star", "other_screening_handle"),
    "star:other_surface_pt": ("star", "other_surface_pt_handle"),
    "star:other_eval_fp_ft": ("star", "other_eval_fp_ft_handle"),
    "star:set_op_mono_factors": ("star", "set_op_mono_factors_handle"),
    "binary:extras_binary_startup": ("binary", "startup"),
    "binary:extras_binary_start_step": ("binary", "start_step"),
    "binary:extras_binary_check_model": ("binary", "check_model"),
    "binary:extras_binary_finish_step": ("binary", "finish_step"),
    "binary:extras_binary_after_evolve": ("binary", "after_evolve"),
    "binary:how_many_extra_binary_history_columns": (
        "binary",
        "extra_binary_history_columns",
    ),
    "binary:data_for_extra_binary_history_columns": (
        "binary",
        "extra_binary_history_columns",
    ),
    "binary:how_many_extra_binary_history_header_items": (
        "binary",
        "extra_binary_history_header_items",
    ),
    "binary:data_for_extra_binary_history_header_items": (
        "binary",
        "extra_binary_history_header_items",
    ),
    "astero:set_param": ("astero", "set_param"),
    "astero:set_constraint_value": ("astero", "set_constraint_value"),
    "astero:extras_controls": ("astero", "extras_controls"),
    "astero:extras_startup": ("astero", "extras_startup"),
    "astero:extras_check_model": ("astero", "extras_check_model"),
    "astero:extras_finish_step": ("astero", "extras_finish_step"),
    "astero:extras_after_evolve": ("astero", "extras_after_evolve"),
    "astero:how_many_extra_history_columns": (
        "astero",
        "extra_history_columns",
    ),
    "astero:data_for_extra_history_columns": (
        "astero",
        "extra_history_columns",
    ),
    "astero:how_many_extra_profile_columns": (
        "astero",
        "extra_profile_columns",
    ),
    "astero:data_for_extra_profile_columns": (
        "astero",
        "extra_profile_columns",
    ),
}

PYTHON_HEADER_TEMPLATE = (
    "# SPDX-License-Identifier: GPL-3.0-or-later\n"
    '"""Generated SPYRES Python extras skeleton for {case_label}.\n\n'
    "Source suite: ``{suite}``. No Fortran logic is translated silently;\n"
    "every hook stub and unbuilt field accessor raises "
    "``NotImplementedError``\n"
    "citing its upstream source location and tracking issue.\n"
    '"""\n\n'
    "from __future__ import annotations\n"
)


@dataclasses.dataclass(frozen=True, slots=True)
class SkeletonHookRecord:
    """Resolved hook binding or override emitted into a skeleton."""

    mesa_key: str
    scope: str
    source_file: str
    rel_file: str
    line: int
    end_line: int
    target_routine: str
    status: str
    rust_target: str
    issues: tuple[str, ...]
    trait_method: str | None
    fortran_lines: tuple[tuple[str, int, str], ...]

    @property
    def citation(self) -> str:
        """Return ``<rel_file>:<line>`` source location citation."""
        return f"{self.rel_file}:{self.line}"


@dataclasses.dataclass(frozen=True, slots=True)
class SkeletonFieldRecord:
    """Resolved ``s%``/``b%`` field access emitted into a skeleton."""

    mesa_key: str
    scope: str
    field_name: str
    access: str
    map_kind: str
    status: str
    rust_target: str
    python_name: str
    rel_file: str
    line: int

    @property
    def citation(self) -> str:
        """Return ``<rel_file>:<line>`` source location citation."""
        return f"{self.rel_file}:{self.line}"


@dataclasses.dataclass(frozen=True, slots=True)
class SkeletonResult:
    """Generated Rust and Python skeleton artifacts and summary counts."""

    suite: str
    case_name: str
    case_dir: str
    out_dir: str
    rust_path: str | None
    python_path: str | None
    rust_code: str | None
    python_code: str | None
    hook_count: int
    trait_hook_count: int
    inherent_hook_count: int
    field_count: int
    mapped_rust_fields: int
    mapped_python_fields: int
    rust_field_traps: int
    python_field_traps: int

    def to_dict(self) -> dict[str, object]:
        """Serialize summary metadata into a JSON-compatible dictionary."""
        return {
            "suite": self.suite,
            "case_name": self.case_name,
            "case_dir": self.case_dir,
            "out_dir": self.out_dir,
            "rust_path": self.rust_path,
            "python_path": self.python_path,
            "hook_count": self.hook_count,
            "trait_hook_count": self.trait_hook_count,
            "inherent_hook_count": self.inherent_hook_count,
            "field_count": self.field_count,
            "mapped_rust_fields": self.mapped_rust_fields,
            "mapped_python_fields": self.mapped_python_fields,
            "rust_field_traps": self.rust_field_traps,
            "python_field_traps": self.python_field_traps,
        }


def sanitize_snake_ident(raw: str, *, prefix: str = "case_") -> str:
    """Convert a case or field name into a safe snake_case identifier."""
    cleaned = raw.lower().replace(".", "p")
    cleaned = re.sub(r"[^a-z0-9_]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "item"
    if cleaned[0].isdigit() or cleaned in _RUST_KEYWORDS:
        cleaned = f"{prefix}{cleaned}"
    return cleaned


def sanitize_camel_ident(raw: str, *, prefix: str = "Case") -> str:
    """Convert a case name into a safe UpperCamelCase Rust/Python identifier."""
    cleaned = raw.replace(".", "p").replace("-", "_")
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", cleaned) if p]
    if not parts:
        return prefix
    out = "".join(p[0].upper() + p[1:] for p in parts)
    if out[0].isdigit():
        out = f"{prefix}{out}"
    return out


def _escape_rust_str(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _escape_py_str(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _rel_fortran_path(
    case_path: pathlib.Path,
    file_path_str: str,
    fallback_file: str,
) -> str:
    if not file_path_str or file_path_str.startswith("<"):
        return f"src/{fallback_file}"
    raw_path = pathlib.Path(file_path_str)
    try:
        return raw_path.resolve().relative_to(case_path.resolve()).as_posix()
    except ValueError:
        if raw_path.parent.name == "src":
            return f"src/{raw_path.name}"
        return raw_path.name or f"src/{fallback_file}"


def _locate_field_first_sites(
    located: Sequence[scan.LocatedLine],
    case_path: pathlib.Path,
    fallback_file: str,
) -> dict[tuple[str, str], tuple[str, int]]:
    statements, star_vars_by_rt, binary_vars_by_rt = scan.collect_statements(
        located
    )
    _bindings, accesses = scan.extract_accesses_and_bindings(
        statements, star_vars_by_rt, binary_vars_by_rt
    )
    binary_vars_all: set[str] = set().union(*binary_vars_by_rt.values())
    first_sites: dict[tuple[str, str], tuple[str, int]] = {}
    for acc in accesses:
        rel_file = _rel_fortran_path(case_path, acc.file, fallback_file)
        if (
            acc.root in binary_vars_all
            and len(acc.segments) >= 2
            and acc.segments[0].lower()
            in extras_analyzer.BINARY_STAR_ALIAS_FIELDS
        ):
            key = ("star", "%".join(s.lower() for s in acc.segments[1:]))
            first_sites.setdefault(key, (rel_file, acc.line))
            alias_key = ("binary", acc.segments[0].lower())
            first_sites.setdefault(alias_key, (rel_file, acc.line))
        else:
            scope = "binary" if acc.root in binary_vars_all else "star"
            key = (scope, "%".join(s.lower() for s in acc.segments))
            first_sites.setdefault(key, (rel_file, acc.line))
    return first_sites


def _infer_suite_for_dir(case_dir: pathlib.Path) -> str:
    src_dir = case_dir / "src"
    if (src_dir / "run_binary_extras.f90").is_file():
        return "binary"
    if "astero" in case_dir.parts:
        return "astero"
    star_path = src_dir / "run_star_extras.f90"
    if star_path.is_file():
        text = star_path.read_text(encoding="utf-8", errors="replace")
        if "set_star_astero_procs.inc" in text:
            return "astero"
    return "star"


def _collect_file_hooks(
    file_report: extras_analyzer.ExtrasFileReport,
    raw_routines: dict[str, tuple[scan.LocatedLine, ...]],
    case_path: pathlib.Path,
) -> list[SkeletonHookRecord]:
    records: dict[str, SkeletonHookRecord] = {}

    def _build_record(
        *,
        mesa_key: str,
        scope: str,
        target_routine: str,
        status: str,
        rust_target: str,
        issues: tuple[str, ...],
        bind_file: str,
        bind_line: int,
    ) -> SkeletonHookRecord:
        target_low = target_routine.lower()
        rt_lines = raw_routines.get(target_low, ())
        if rt_lines:
            rel_file = _rel_fortran_path(
                case_path, rt_lines[0][0], file_report.file_name
            )
            line_no = rt_lines[0][1]
            end_line = rt_lines[-1][1]
            located_body = tuple(
                (
                    _rel_fortran_path(case_path, loc[0], file_report.file_name),
                    loc[1],
                    loc[2].rstrip("\r"),
                )
                for loc in rt_lines
            )
        else:
            rel_file = _rel_fortran_path(
                case_path, bind_file, file_report.file_name
            )
            line_no = bind_line if bind_line > 0 else 1
            end_line = line_no
            located_body = ()
        mapped_trait = MESA_HOOK_TO_TRAIT_METHOD.get(mesa_key.lower())
        trait_method = mapped_trait[1] if mapped_trait is not None else None
        return SkeletonHookRecord(
            mesa_key=mesa_key,
            scope=scope,
            source_file=file_report.file_name,
            rel_file=rel_file,
            line=line_no,
            end_line=end_line,
            target_routine=target_routine,
            status=status,
            rust_target=rust_target,
            issues=issues,
            trait_method=trait_method,
            fortran_lines=located_body,
        )

    for hook in file_report.other_hooks:
        records[hook.mesa_key.lower()] = _build_record(
            mesa_key=hook.mesa_key,
            scope=hook.scope,
            target_routine=hook.target_routine,
            status=hook.status,
            rust_target=hook.rust_target,
            issues=hook.issues,
            bind_file=hook.source_file,
            bind_line=hook.line,
        )
    for ovr in file_report.lifecycle_overrides:
        key_low = ovr.mesa_key.lower()
        if key_low in records:
            continue
        records[key_low] = _build_record(
            mesa_key=ovr.mesa_key,
            scope=ovr.scope,
            target_routine=ovr.target_routine,
            status=ovr.status,
            rust_target=ovr.rust_target,
            issues=ovr.issues,
            bind_file=ovr.source_file,
            bind_line=1,
        )
    return [records[k] for k in sorted(records)]


def _collect_file_fields(
    file_report: extras_analyzer.ExtrasFileReport,
    first_sites: dict[tuple[str, str], tuple[str, int]],
) -> list[SkeletonFieldRecord]:
    out: list[SkeletonFieldRecord] = []
    for fld in file_report.field_accesses:
        site = first_sites.get((fld.scope, fld.field_name.lower()))
        if site is None:
            for (sc, raw_name), cand in sorted(first_sites.items()):
                if sc == fld.scope and raw_name.startswith(
                    f"{fld.field_name.lower()}%"
                ):
                    site = cand
                    break
        rel_file, line_no = (
            site
            if site is not None
            else (
                f"src/{file_report.file_name}",
                1,
            )
        )
        out.append(
            SkeletonFieldRecord(
                mesa_key=fld.mesa_key,
                scope=fld.scope,
                field_name=fld.field_name,
                access=fld.access.value,
                map_kind=fld.map_kind,
                status=fld.status,
                rust_target=fld.rust_target,
                python_name=fld.python_name,
                rel_file=rel_file,
                line=line_no,
            )
        )
    return out


def _primary_scope_for_file(suite: str, file_name: str) -> str:
    if file_name == "run_binary_extras.f90":
        return "binary"
    if suite == "astero":
        return "astero"
    return "star"


def _emit_fortran_comments(
    lines: list[str],
    prefix: str,
    hooks: Sequence[SkeletonHookRecord],
) -> None:
    for hook in hooks:
        issue_note = (
            f" issues={', '.join(hook.issues)}"
            if hook.issues
            else (
                f" issues={UNMAPPED_LIFECYCLE_ISSUE}"
                if hook.status == "unmapped"
                else ""
            )
        )
        lines.append(
            f"{prefix} Upstream: {hook.rel_file}:{hook.line}-{hook.end_line}"
            f" ({hook.mesa_key} -> {hook.target_routine},"
            f" status={hook.status}{issue_note})"
        )
        if hook.rust_target:
            lines.append(f"{prefix} Map target: {hook.rust_target}")
        if hook.fortran_lines:
            lines.append(f"{prefix} Verbatim Fortran body:")
            for rfile, lno, raw_ln in hook.fortran_lines:
                lines.append(f"{prefix}   {rfile}:{lno} | {raw_ln}".rstrip())
        else:
            lines.append(
                f"{prefix} (No enclosing routine body extracted; check"
                f" {hook.citation})"
            )


def _zero_based_index_warning(fld: SkeletonFieldRecord) -> str | None:
    """Return a warning message for 0-based index-valued fields (#2246)."""
    detail = ZERO_BASED_INDEX_FIELDS.get(fld.mesa_key.lower())
    if detail is None:
        return None
    return (
        f"WARNING ({INDEX_CONVENTION_ISSUE}): {fld.mesa_key} returns {detail}"
    )


def _render_rust_file_section(
    *,
    case_name: str,
    file_name: str,
    primary_scope: str,
    hooks: Sequence[SkeletonHookRecord],
    fields: Sequence[SkeletonFieldRecord],
    imports: set[str],
) -> tuple[list[str], int, int, int, int]:
    trait_spec = RUST_TRAIT_SPECS[primary_scope]
    struct_name = f"{sanitize_camel_ident(case_name)}{trait_spec.struct_suffix}"
    for imp in trait_spec.base_imports:
        imports.add(imp)

    grouped_trait: dict[str, list[SkeletonHookRecord]] = {}
    inherent_hooks: list[SkeletonHookRecord] = []
    extra_trait_hooks: dict[str, dict[str, list[SkeletonHookRecord]]] = {}
    trait_hook_count = 0
    for hook in hooks:
        mapped = MESA_HOOK_TO_TRAIT_METHOD.get(hook.mesa_key.lower())
        if mapped is not None and mapped[0] == primary_scope:
            grouped_trait.setdefault(mapped[1], []).append(hook)
            trait_hook_count += 1
        elif mapped is not None:
            extra_trait_hooks.setdefault(mapped[0], {}).setdefault(
                mapped[1], []
            ).append(hook)
            trait_hook_count += 1
        else:
            inherent_hooks.append(hook)

    for req_method in trait_spec.required_methods:
        grouped_trait.setdefault(req_method, [])

    lines: list[str] = [
        f"// --- Source: src/{file_name} (scope: {primary_scope}) ---",
        "#[derive(Debug, Default, Clone, Copy)]",
        f"pub struct {struct_name};",
        "",
        f"impl {trait_spec.trait_name} for {struct_name} {{",
    ]
    for method_name in sorted(grouped_trait):
        tmpl = RUST_TRAIT_METHODS[(primary_scope, method_name)]
        for imp in tmpl.extra_imports:
            imports.add(imp)
        hook_group = grouped_trait[method_name]
        if hook_group:
            _emit_fortran_comments(lines, "    //", hook_group)
            cite = ", ".join(h.citation for h in hook_group)
            keys = ", ".join(h.mesa_key for h in hook_group)
            todo_msg = _escape_rust_str(
                f"Port {keys} from {cite} ({ACCESSOR_TRACKING_ISSUE})"
            )
        else:
            lines.append(
                f"    // Required by {trait_spec.trait_name}; not customized"
                f" in src/{file_name}"
            )
            todo_msg = _escape_rust_str(
                f"Implement required {trait_spec.trait_name}::{method_name}"
                f" for src/{file_name} ({ACCESSOR_TRACKING_ISSUE})"
            )
        lines.append("    #[allow(unused_variables)]")
        lines.append(f"    {tmpl.signature} {{")
        lines.append(f'        todo!("{todo_msg}")')
        lines.append("    }")
        lines.append("")
    lines.append("}")

    for alt_scope in sorted(extra_trait_hooks):
        alt_spec = RUST_TRAIT_SPECS[alt_scope]
        alt_struct = (
            f"{sanitize_camel_ident(case_name)}{alt_spec.struct_suffix}"
        )
        for imp in alt_spec.base_imports:
            imports.add(imp)
        lines.extend(
            [
                "",
                "#[derive(Debug, Default, Clone, Copy)]",
                f"pub struct {alt_struct};",
                "",
                f"impl {alt_spec.trait_name} for {alt_struct} {{",
            ]
        )
        for method_name in sorted(extra_trait_hooks[alt_scope]):
            tmpl = RUST_TRAIT_METHODS[(alt_scope, method_name)]
            for imp in tmpl.extra_imports:
                imports.add(imp)
            hook_group = extra_trait_hooks[alt_scope][method_name]
            _emit_fortran_comments(lines, "    //", hook_group)
            cite = ", ".join(h.citation for h in hook_group)
            keys = ", ".join(h.mesa_key for h in hook_group)
            todo_msg = _escape_rust_str(
                f"Port {keys} from {cite} ({ACCESSOR_TRACKING_ISSUE})"
            )
            lines.append("    #[allow(unused_variables)]")
            lines.append(f"    {tmpl.signature} {{")
            lines.append(f'        todo!("{todo_msg}")')
            lines.append("    }")
            lines.append("")
        lines.append("}")

    mapped_rust_fields = 0
    rust_field_traps = 0
    field_trap_methods: list[tuple[str, str, SkeletonFieldRecord]] = []
    mapped_field_comments: list[str] = []
    for fld in fields:
        warn = _zero_based_index_warning(fld)
        if fld.rust_target:
            mapped_rust_fields += 1
            mapped_field_comments.append(
                f"    //   {fld.mesa_key} ({fld.access}, {fld.citation}):"
                f" {fld.rust_target} [{fld.status}]"
            )
            if warn is not None:
                mapped_field_comments.append(f"    //   {warn}")
        else:
            rust_field_traps += 1
            fn_name = (
                f"_field_{sanitize_snake_ident(fld.mesa_key, prefix='f_')}"
            )
            field_trap_methods.append((fn_name, fld.mesa_key, fld))

    if inherent_hooks or field_trap_methods or mapped_field_comments:
        lines.extend(["", f"impl {struct_name} {{"])
        if mapped_field_comments:
            lines.append("    // Mapped field/control references:")
            lines.extend(mapped_field_comments)
        used_names: set[str] = set()
        for hook in inherent_hooks:
            _emit_fortran_comments(lines, "    //", [hook])
            fn_name = (
                f"pending_{sanitize_snake_ident(hook.mesa_key, prefix='h_')}"
            )
            while fn_name in used_names:
                fn_name = f"{fn_name}_alt"
            used_names.add(fn_name)
            issue_tag = (
                UNMAPPED_LIFECYCLE_ISSUE
                if hook.status == "unmapped"
                else ACCESSOR_TRACKING_ISSUE
            )
            todo_msg = _escape_rust_str(
                f"Port {hook.mesa_key} from {hook.citation} ({issue_tag})"
            )
            lines.append("    #[allow(dead_code)]")
            lines.append(f"    pub fn {fn_name}(&mut self) -> ! {{")
            lines.append(f'        todo!("{todo_msg}")')
            lines.append("    }")
            lines.append("")
        for fn_name, mesa_key, fld in field_trap_methods:
            while fn_name in used_names:
                fn_name = f"{fn_name}_alt"
            used_names.add(fn_name)
            todo_msg = _escape_rust_str(
                f"No Rust accessor for {mesa_key} at {fld.citation}"
                f" ({ACCESSOR_TRACKING_ISSUE})"
            )
            warn = _zero_based_index_warning(fld)
            if warn is not None:
                lines.append(f"    // {warn}")
            lines.append("    #[allow(dead_code)]")
            lines.append(f"    pub fn {fn_name}(&self) -> ! {{")
            lines.append(f'        todo!("{todo_msg}")')
            lines.append("    }")
        lines.append("}")

    return (
        lines,
        trait_hook_count,
        len(inherent_hooks),
        mapped_rust_fields,
        rust_field_traps,
    )


def _render_python_file_section(
    *,
    case_name: str,
    file_name: str,
    primary_scope: str,
    hooks: Sequence[SkeletonHookRecord],
    fields: Sequence[SkeletonFieldRecord],
    imports: set[str],
) -> tuple[list[str], int, int]:
    trait_spec = RUST_TRAIT_SPECS[primary_scope]
    cls_name = f"{sanitize_camel_ident(case_name)}{trait_spec.struct_suffix}"

    grouped_trait: dict[str, list[SkeletonHookRecord]] = {}
    inherent_hooks: list[SkeletonHookRecord] = []
    extra_trait_hooks: dict[str, dict[str, list[SkeletonHookRecord]]] = {}
    for hook in hooks:
        mapped = MESA_HOOK_TO_TRAIT_METHOD.get(hook.mesa_key.lower())
        if mapped is not None and mapped[0] == primary_scope:
            grouped_trait.setdefault(mapped[1], []).append(hook)
        elif mapped is not None:
            extra_trait_hooks.setdefault(mapped[0], {}).setdefault(
                mapped[1], []
            ).append(hook)
        else:
            inherent_hooks.append(hook)

    for req_method in trait_spec.required_methods:
        grouped_trait.setdefault(req_method, [])

    lines: list[str] = [
        "",
        f"# --- Source: src/{file_name} (scope: {primary_scope}) ---",
        f"class {cls_name}:",
        f'    """Skeleton handler for ``src/{file_name}``."""',
        "",
    ]
    used_names: set[str] = set()
    emitted_methods = 0

    for method_name in sorted(grouped_trait):
        tmpl = RUST_TRAIT_METHODS[(primary_scope, method_name)]
        if "Sequence[" in tmpl.python_return:
            imports.add("from collections.abc import Sequence")
        hook_group = grouped_trait[method_name]
        if hook_group:
            _emit_fortran_comments(lines, "    #", hook_group)
            cite = ", ".join(h.citation for h in hook_group)
            keys = ", ".join(h.mesa_key for h in hook_group)
            msg = _escape_py_str(
                f"Port {keys} from {cite} ({ACCESSOR_TRACKING_ISSUE})"
            )
        else:
            lines.append(
                f"    # Required by {trait_spec.trait_name}; not customized"
                f" in src/{file_name}"
            )
            msg = _escape_py_str(
                f"Implement required {trait_spec.trait_name}::{method_name}"
                f" for src/{file_name} ({ACCESSOR_TRACKING_ISSUE})"
            )
        used_names.add(tmpl.method_name)
        lines.append(
            f"    def {tmpl.method_name}({tmpl.python_params})"
            f" -> {tmpl.python_return}:"
        )
        lines.append(f'        raise NotImplementedError("{msg}")')
        lines.append("")
        emitted_methods += 1

    for hook in inherent_hooks:
        fn_name = sanitize_snake_ident(
            hook.mesa_key.split(":", 1)[-1], prefix="hook_"
        )
        while fn_name in used_names:
            fn_name = f"{fn_name}_alt"
        used_names.add(fn_name)
        _emit_fortran_comments(lines, "    #", [hook])
        issue_tag = (
            UNMAPPED_LIFECYCLE_ISSUE
            if hook.status == "unmapped"
            else ACCESSOR_TRACKING_ISSUE
        )
        msg = _escape_py_str(
            f"Port {hook.mesa_key} from {hook.citation} ({issue_tag})"
        )
        lines.append(
            f"    def {fn_name}(self, *args: object, **kwargs: object)"
            " -> object:"
        )
        lines.append(f'        raise NotImplementedError("{msg}")')
        lines.append("")
        emitted_methods += 1

    mapped_py = 0
    py_traps = 0
    mapped_entries: list[str] = []
    for fld in fields:
        warn = _zero_based_index_warning(fld)
        if fld.python_name:
            mapped_py += 1
            mapped_entries.append(
                f"    #   {fld.mesa_key} ({fld.access}, {fld.citation}):"
                f" {fld.python_name} [{fld.status}]"
            )
            if warn is not None:
                mapped_entries.append(f"    #   {warn}")
        else:
            py_traps += 1
            imports.add("from typing import NoReturn")
            fn_name = (
                f"_field_{sanitize_snake_ident(fld.mesa_key, prefix='f_')}"
            )
            while fn_name in used_names:
                fn_name = f"{fn_name}_alt"
            used_names.add(fn_name)
            msg = _escape_py_str(
                f"No Python accessor for {fld.mesa_key} at {fld.citation}"
                f" ({ACCESSOR_TRACKING_ISSUE})"
            )
            if warn is not None:
                lines.append(f"    # {warn}")
            lines.append(f"    def {fn_name}(self) -> NoReturn:")
            lines.append(f'        raise NotImplementedError("{msg}")')
            lines.append("")
            emitted_methods += 1

    if mapped_entries:
        lines.append("    # Mapped Python field/control references:")
        lines.extend(mapped_entries)
    if emitted_methods == 0:
        lines.append("    # No custom hooks or unmapped field traps detected.")
        lines.append("    pass")
    lines.append("")

    for alt_scope in sorted(extra_trait_hooks):
        alt_spec = RUST_TRAIT_SPECS[alt_scope]
        alt_cls = f"{sanitize_camel_ident(case_name)}{alt_spec.struct_suffix}"
        lines.extend(
            [
                f"class {alt_cls}:",
                f'    """Cross-scope skeleton handler for ``src/{file_name}``'
                f' (``{alt_scope}``)."""',
                "",
            ]
        )
        for method_name in sorted(extra_trait_hooks[alt_scope]):
            tmpl = RUST_TRAIT_METHODS[(alt_scope, method_name)]
            if "Sequence[" in tmpl.python_return:
                imports.add("from collections.abc import Sequence")
            hook_group = extra_trait_hooks[alt_scope][method_name]
            _emit_fortran_comments(lines, "    #", hook_group)
            cite = ", ".join(h.citation for h in hook_group)
            keys = ", ".join(h.mesa_key for h in hook_group)
            msg = _escape_py_str(
                f"Port {keys} from {cite} ({ACCESSOR_TRACKING_ISSUE})"
            )
            lines.append(
                f"    def {tmpl.method_name}({tmpl.python_params})"
                f" -> {tmpl.python_return}:"
            )
            lines.append(f'        raise NotImplementedError("{msg}")')
            lines.append("")

    return lines, mapped_py, py_traps


def generate_extras_skeleton(
    case_dir: pathlib.Path | str,
    *,
    suite: str | None = None,
    lang: str = "both",
    out_dir: pathlib.Path | str | None = None,
    mesa_dir: pathlib.Path | str | None = None,
    map_dir: pathlib.Path | str | None = None,
    repo_root: pathlib.Path | str | None = None,
    migration_map: store.MigrationMap | None = None,
    require_template: bool = True,
    write_files: bool = True,
) -> SkeletonResult:
    """Generate Rust and/or Python extras skeletons for one MESA case dir.

    Args:
        case_dir: MESA ``work`` or ``test_suite`` case directory.
        suite: Optional suite name (``"star"``, ``"binary"``, or ``"astero"``).
        lang: Target language (``"both"``, ``"rust"``, or ``"python"``).
        out_dir: Output dir (defaults to ``<case_dir>/spyres_extras``).
        mesa_dir: Optional MESA root for template/skeleton comparison.
        map_dir: Optional migration-map TOML directory.
        repo_root: Optional repository root for default migration map lookup.
        migration_map: Optional preloaded :class:`store.MigrationMap`.
        require_template: Fail with ``FileNotFoundError`` when no MESA root
            matches unless ``False``.
        write_files: Write ``extras_skeleton.{rs,py}`` to ``out_dir`` when
            ``True``.

    Returns:
        :class:`SkeletonResult` with generated code, paths, and counts.

    Raises:
        ValueError: If ``lang`` or ``suite`` is invalid.
        FileNotFoundError: If ``case_dir`` is missing or required templates
            are absent.
    """
    if lang not in VALID_LANGS:
        raise ValueError(
            f"invalid lang {lang!r}; expected one of {VALID_LANGS}"
        )
    case_path = pathlib.Path(case_dir).resolve()
    if not case_path.is_dir():
        raise FileNotFoundError(f"Case directory not found: {case_path}")
    eff_suite = suite or _infer_suite_for_dir(case_path)
    case_name = case_path.name
    case_label = f"{eff_suite}/{case_name}"
    dest_dir = (
        pathlib.Path(out_dir).resolve()
        if out_dir is not None
        else case_path / "spyres_extras"
    )

    report = extras_analyzer.analyze_case(
        eff_suite,
        case_path,
        mesa_dir=mesa_dir,
        map_dir=map_dir,
        repo_root=repo_root,
        migration_map=migration_map,
        require_template=require_template,
    )

    rust_imports: set[str] = set()
    py_imports: set[str] = set()
    rust_sections: list[str] = []
    py_sections: list[str] = []

    hook_count = 0
    trait_hook_count = 0
    inherent_hook_count = 0
    field_count = 0
    mapped_rust_fields = 0
    mapped_python_fields = 0
    rust_field_traps = 0
    python_field_traps = 0

    for file_report in report.files:
        fpath = case_path / "src" / file_report.file_name
        located = scan.inline_includes(fpath, (case_path / "src",))
        raw_routines = scan.locate_routines(
            located,
            file_report.file_name,
            include_comments_and_blanks=True,
        )
        first_sites = _locate_field_first_sites(
            located, case_path, file_report.file_name
        )
        hooks = _collect_file_hooks(file_report, raw_routines, case_path)
        fields = _collect_file_fields(file_report, first_sites)
        primary_scope = _primary_scope_for_file(
            eff_suite, file_report.file_name
        )

        hook_count += len(hooks)
        field_count += len(fields)

        if lang in ("both", "rust"):
            rs_lines, n_trait, n_inh, n_mr, n_tr = _render_rust_file_section(
                case_name=case_name,
                file_name=file_report.file_name,
                primary_scope=primary_scope,
                hooks=hooks,
                fields=fields,
                imports=rust_imports,
            )
            rust_sections.extend(rs_lines)
            rust_sections.append("")
            trait_hook_count += n_trait
            inherent_hook_count += n_inh
            mapped_rust_fields += n_mr
            rust_field_traps += n_tr

        if lang in ("both", "python"):
            py_lines, n_mp, n_tp = _render_python_file_section(
                case_name=case_name,
                file_name=file_report.file_name,
                primary_scope=primary_scope,
                hooks=hooks,
                fields=fields,
                imports=py_imports,
            )
            py_sections.extend(py_lines)
            mapped_python_fields += n_mp
            python_field_traps += n_tp

    rust_code: str | None = None
    python_code: str | None = None
    rust_path_str: str | None = None
    python_path_str: str | None = None

    if lang in ("both", "rust"):
        header = [
            "// SPDX-License-Identifier: GPL-3.0-or-later",
            f"// Generated SPYRES Rust extras skeleton for {case_label}.",
            "// No Fortran logic is translated silently; every stub uses",
            f"// todo!() citing upstream file:line"
            f" ({ACCESSOR_TRACKING_ISSUE}).",
            "",
        ]
        if rust_imports:
            header.extend(sorted(rust_imports))
            header.append("")
        rust_code = "\n".join(header + rust_sections).rstrip() + "\n"
        if write_files:
            dest_dir.mkdir(parents=True, exist_ok=True)
            rs_path = dest_dir / "extras_skeleton.rs"
            rs_path.write_text(rust_code, encoding="utf-8")
            rust_path_str = str(rs_path)

    if lang in ("both", "python"):
        py_header = PYTHON_HEADER_TEMPLATE.format(
            case_label=case_label, suite=eff_suite
        )
        if py_imports:
            py_header += "\n" + "\n".join(sorted(py_imports)) + "\n"
        python_code = "\n".join([py_header, *py_sections]).rstrip() + "\n"
        if write_files:
            dest_dir.mkdir(parents=True, exist_ok=True)
            py_path = dest_dir / "extras_skeleton.py"
            py_path.write_text(python_code, encoding="utf-8")
            python_path_str = str(py_path)

    return SkeletonResult(
        suite=eff_suite,
        case_name=case_name,
        case_dir=str(case_path),
        out_dir=str(dest_dir),
        rust_path=rust_path_str,
        python_path=python_path_str,
        rust_code=rust_code,
        python_code=python_code,
        hook_count=hook_count,
        trait_hook_count=trait_hook_count,
        inherent_hook_count=inherent_hook_count,
        field_count=field_count,
        mapped_rust_fields=mapped_rust_fields,
        mapped_python_fields=mapped_python_fields,
        rust_field_traps=rust_field_traps,
        python_field_traps=python_field_traps,
    )


class _ExtrasArgParser(argparse.ArgumentParser):
    """ArgumentParser mapping ``spyres extras`` usage errors to exit 1."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def build_parser(prog: str = "spyres extras") -> argparse.ArgumentParser:
    """Construct the ``argparse.ArgumentParser`` for ``spyres extras``."""
    parser = _ExtrasArgParser(
        prog=prog,
        description="Generate Rust and Python skeletons from MESA extras.",
    )
    sub = parser.add_subparsers(dest="extras_command")
    p_skel = sub.add_parser(
        "skeleton",
        help="Emit Rust and/or Python extras skeletons for a MESA case dir.",
    )
    p_skel.add_argument(
        "work_dir",
        type=pathlib.Path,
        help="MESA work or test_suite case directory containing src/.",
    )
    p_skel.add_argument(
        "--lang",
        choices=VALID_LANGS,
        default="both",
        help="Target skeleton language(s) (default: both).",
    )
    p_skel.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Output directory (defaults to <work_dir>/spyres_extras).",
    )
    p_skel.add_argument(
        "--suite",
        choices=("star", "binary", "astero"),
        default=None,
        help="MESA suite context (auto-detected when omitted).",
    )
    p_skel.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Optional MESA 26.4.1 root for template/skeleton comparison.",
    )
    p_skel.add_argument(
        "--map-dir",
        type=pathlib.Path,
        default=None,
        help="Migration map TOML directory.",
    )
    p_skel.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=None,
        help="Repository root for default migration map lookup.",
    )
    p_skel.add_argument(
        "--allow-missing-template",
        action="store_true",
        help="Emit skeletons even when no MESA template root is available.",
    )
    p_skel.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON summary metadata on stdout.",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    prog: str = "spyres extras",
) -> int:
    """Run the ``spyres extras`` CLI entrypoint."""
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    if args.extras_command != "skeleton":
        parser.print_help(sys.stderr)
        return 1
    try:
        result = generate_extras_skeleton(
            args.work_dir,
            suite=args.suite,
            lang=args.lang,
            out_dir=args.out,
            mesa_dir=args.mesa_dir,
            map_dir=args.map_dir,
            repo_root=args.repo_root,
            require_template=not args.allow_missing_template,
        )
    except (OSError, ValueError, store.MigrationLoadError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        print(
            f"Generated extras skeleton for {result.suite}/{result.case_name}"
            f" in {result.out_dir}"
        )
        print(
            f"  hooks: total={result.hook_count}"
            f" (trait={result.trait_hook_count},"
            f" inherent={result.inherent_hook_count})"
        )
        print(
            f"  fields: total={result.field_count},"
            f" rust_mapped={result.mapped_rust_fields},"
            f" rust_traps={result.rust_field_traps},"
            f" py_mapped={result.mapped_python_fields},"
            f" py_traps={result.python_field_traps}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ACCESSOR_TRACKING_ISSUE",
    "INDEX_CONVENTION_ISSUE",
    "MESA_HOOK_TO_TRAIT_METHOD",
    "PYTHON_HEADER_TEMPLATE",
    "RUST_TRAIT_METHODS",
    "RUST_TRAIT_SPECS",
    "UNMAPPED_LIFECYCLE_ISSUE",
    "VALID_LANGS",
    "ZERO_BASED_INDEX_FIELDS",
    "RustHookTemplate",
    "RustTraitSpec",
    "SkeletonFieldRecord",
    "SkeletonHookRecord",
    "SkeletonResult",
    "build_parser",
    "generate_extras_skeleton",
    "main",
    "sanitize_camel_ident",
    "sanitize_snake_ident",
]
