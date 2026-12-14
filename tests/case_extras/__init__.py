# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream MESA `run_star_extras.f90` and `run_binary_extras.f90` dispatch
for test suites and the history harness (`#148`).

Dispatch inspects normalized Fortran source text inside `<case_dir>/src/` so
relocating or renaming a case directory never changes which extras handler is
attached.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
from typing import Any

from tests.case_extras import (
    astero_extras,
    binary_extras,
    routine_diff,
    rsp_extras,
    star_extras,
)

_INCLUDE_RE = re.compile(r'include\s+[\'"]([^\'"]+)[\'"]', re.IGNORECASE)


def load_fortran_source(case_dir: pathlib.Path, rel_name: str) -> str:
    """Read `<case_dir>/src/<rel_name>` and inline local `src/*.inc` files.

    Args:
        case_dir: Upstream MESA case directory root.
        rel_name: Relative filename inside `<case_dir>/src/`.

    Returns:
        Concatenated Fortran source text, or `""` when the file is absent.
    """
    src_dir = case_dir / "src"
    target = src_dir / rel_name
    if not target.is_file():
        return ""
    raw = target.read_text(encoding="utf-8", errors="replace")
    parts = [raw]
    for inc_name in _INCLUDE_RE.findall(raw):
        inc_path = src_dir / inc_name
        if inc_path.is_file():
            parts.append(inc_path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


def normalize_fortran(text: str) -> str:
    """Strip Fortran comments and normalize whitespace and casing.

    Args:
        text: Raw Fortran source string.

    Returns:
        Lowercased, whitespace-collapsed string without `!` comments.
    """
    lines: list[str] = []
    for line in text.splitlines():
        code = line.split("!", 1)[0].strip()
        if code:
            lines.append(code.lower())
    return re.sub(r"\s+", " ", " ".join(lines))


def source_sha256(normalized_text: str) -> str:
    """Return the SHA-256 hex digest of normalized Fortran text."""
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def extras_source_digest(case_dir: pathlib.Path | str) -> str:
    """Return the SHA-256 of a case's normalized upstream extras sources.

    Args:
        case_dir: Path to the case directory on disk.

    Returns:
        Hex digest over normalized `run_star_extras.f90` and
        `run_binary_extras.f90` (an absent file contributes an empty string).
    """
    root = pathlib.Path(case_dir)
    texts = []
    for rel_name in ("run_star_extras.f90", "run_binary_extras.f90"):
        raw = load_fortran_source(root, rel_name)
        texts.append(normalize_fortran(raw) if raw else "")
    return source_sha256("\x00".join(texts))


# Digests of extras sources that were read and contain no case logic: every
# routine returns `keep_going`, reports zero extra columns, or calls only the
# shared `test_suite_startup` / `test_suite_after_evolve` timing helpers.
STOCK_EXTRAS_DIGESTS: frozenset[str] = frozenset(
    {
        # star/test_suite/1.3M_ms_high_Z/src/run_star_extras.f90:1-155 and 12
        # cases with identical normalized text.
        "4b7b570f3a144678fa67d368b2c5b485ad89e03f9b43abe8575c1635939c1a5a",
        # star/test_suite/make_zams/src/run_star_extras.f90:1-166,
        # make_zams_low_mass, and make_zams_ultra_high_mass (adds no-op
        # extras_start_step = 0).
        "506d0aac408f309287ac27f7bc3ca449cb309f7ce73379c95e348ac4228c7902",
        # star/test_suite/high_z/src/run_star_extras.f90:1-157 (unused local
        # real(dp) :: Mass in extras_after_evolve).
        "cee123d06d0473df8468de41c0b53c508ca76ecbb347e8ae08e00caa640ec426",
        # star/test_suite/7M_prems_to_AGB/src/run_star_extras.f90:1-158 (unused
        # local character(len=strlen) :: test in extras_after_evolve).
        "809c0bcd009192cf71888bd476fb2dc94f77e1a190c914ba2b37dba790032faf",
        # star/test_suite/wd_c_core_ignition/src/run_star_extras.f90:1-154
        # (duplicate ierr = 0 before test_suite_after_evolve).
        "ac62d4397d7617eb25e31531a0e81b981c27965a32c5a09430e9084db5639ddc",
        # star/test_suite/16M_conv_premix/src/run_star_extras.f90:1-157 and
        # 16M_predictive_mix (unused use chem_def in extras_finish_step).
        "dc0c5abaf8ce92977981d709bc64664c21ec2f5fe5ba74ab443bd14b681c61fe",
        # star/test_suite/custom_colors/src/run_star_extras.f90:1-256 (standard
        # template with dead `if (.false. .and. ...)` example block and zero
        # extra columns or header items).
        "5b83f1aa177d576018f1e32c7c068439fd4ff4066a1a70c5f83b1dc4865bb175",
        # binary/test_suite/evolve_both_stars/src/run_binary_extras.f90 and 2
        # cases with identical normalized text.
        "f4e8cb4d5f84304947b6a817879063dc65c04cacca90bba857f07fd50020e440",
    }
)


# Star handlers that have been run through `PyStarExtrasAdapter` on their own
# case without failing on state the adapter does not provide. A handler not
# listed here is written but cannot run yet because its hooks require an
# unported engine or `StarExtras` capability:
# - `#154` (relaxation & custom `t_xtra1` hooks):
#   `RelaxCompositionJEntropyStarExtras` is adapter-served (`initial_mass`
#   handoff in `extras_controls`, 5-file `.dat` export in `extras_finish_step`,
#   and `t_xtra1` custom termination strings via `#579` at
#   `:141, 144, 340`; optional stages 1-2 skip under `MESA_SKIP_OPTIONAL=t`
#   with `standard_create_input.mod`/`standard_relaxed.mod`).
# - `#155` (per-cell drag/burn diagnostics; per-cell `other_alpha_mlt` and
#   `burn_num_iters` are now adapter-served via `#231`):
#   `PreMs12MCoreCollapseStarExtras`, `PreMs20MCoreCollapseStarExtras`
#   (`20M_pre_ms_to_core_collapse` and `zams_to_cc_80`), and
#   `SplitBurnBigNetStarExtras` are graduated below, as is
#   `MakePreCcsn13bvnStarExtras` (`dvdt_drag` / `FdotV_drag_energy` at
#   `make_pre_ccsn_13bvn:151, 187-188` are recorded by the equations and
#   exposed by `extras_py.rs`; its `extras_finish_step` sets `mass_change`
#   through the `updates` dict).
# - `#159` (rotation-distortion hooks): `PpisnStarExtras` (`other_kap_get` at
#   `:136`, `other_eval_fp_ft` at `:135`, `other_before_struct_burn_mix` at
#   `:134`, plus `#152`/`#154`/`#231`).
# - `#161` (opacity/surface-PT/other-physics hooks): `ConductiveFlameStarExtras`
#   is adapter-served (`other_surface_PT` at `:211` through the
#   `other_surface_pt` hook, custom `t_xtra1` `'flame reached halfway point'`
#   at `:488-489` via `#579`; `other_photo_read`/`write` at
#   `:214-215` run only on a restart, where `extras_startup` raises).
#   `MsOpMonoStarExtras` is adapter-served: its `a06.140` check (`:50-65`)
#   reads `op_mono_data_path`, which `extras_py.rs` exposes after a blank
#   path has taken `$MESA_OP_MONO_DATA_PATH` (`run_star_support.f90:407-417`),
#   and its `dlnkap_dlnd`/`dlnkap_dlnT` profile columns (`:164-189`) read
#   `opacity`, `d_opacity_dlnd` and `d_opacity_dlnt`; the `'mombarg'` opacity
#   it exercises is ported (`#286`). `RadiativeLevitationStarExtras` is
#   adapter-served: its `set_op_mono_factors` (`:39-59, 89`) runs through the
#   engine's `set_op_mono_factors` hook, its `a06.140` check (`:62-101`) reads
#   `op_mono_data_path`, and the `'hu'` opacity and radiative accelerations
#   the case exercises are ported (`#286`).
#   `OtherPhysicsHooksStarExtras` is adapter-served: `other_kap_get` (`:63`),
#   `other_screening` (`:72`) and `other_rate_get` (`:75`) run through the
#   engine hooks; the EOS, gap and pressure hooks of `:65-81` are declared
#   inert (its class docstring).
# - `#162` (pulse export & simplex calibration):
#   `SimplexSolarCalibrationStarExtras` is adapter-served for
#   `other_mesh_functions` (`inlist_solar`; `star_simplex_procs` at `:55-59`
#   remains `#162`).
# - `#231` (custom termination codes & photo hooks): `C13PocketStarExtras`,
#   `PisnStarExtras`, and `WdAicStarExtras` are adapter-served via
#   `#579` (custom `t_xtra1` strings at `c13_pocket:416-417, 442-443`
#   and `pisn:225-229`; `t_xtra1..4` at `wd_aic:146-171`). Their
#   `other_photo_read` (`c13_pocket:100-101`, `pisn:59, 241-255`) runs only
#   on a restart, where `extras_startup` raises; `pisn`'s
#   `other_remove_surface` (`:56, 65-77`) is installed but never reached
#   because `use_other_remove_surface` stays `.false.` (`:57` is commented
#   out and no `pisn` inlist sets it), and `extras_controls` raises if it is
#   enabled.
# - `#172` (CCSN/STELLA + relax controls): `CcsnIIpStarExtras` is
#   adapter-served: its `extras_start_step` control changes (`max_timestep`,
#   `turn_off_rti`, `adjust_delta_lgL`, `adjust_v_center`, `:877-948`) and
#   the part-1 `cumulative_energy_error` reset (`:481-482`) are returned as
#   updates that `extras_py.rs` applies, and `extras_finish_step` stops the
#   stage when the shock reaches `stop_m` (`:952-985`). The composition
#   edits in `extras_startup` (`smooth_xa_by_boxcar_mass`, `set_nico_mass`,
#   `:453-479`) and `restore_nico_mass` at termination (`:972, 986-997`) are
#   served as `xa` updates, and part-5 `write_stella_data` writes STELLA input
#   files (`mesa.abn`/`mesa.hyd`,
#   `star/test_suite/ccsn_IIp/src/stella/stella.inc:2-646`). Part 5 with
#   `add_csm` (`x_ctrl(19) > 0`, `:616-733`) still raises (`#154`).
#
# Attaching an unserved handler stops a run that otherwise takes steps, so
# `resolve_case_extras` leaves it detached and the case stays `unported` (it
# runs with default no-op hooks and never counts as a pass, `#148`).
ADAPTER_SERVED_STAR_HANDLERS: frozenset[str] = frozenset(
    {
        "AccretedMaterialJStarExtras",
        "AdjustNetStarExtras",
        "C13PocketStarExtras",
        "CarbonKhStarExtras",
        "CburnInwardStarExtras",
        "CcsnIIpStarExtras",
        "CepheidBlueLoopStarExtras",
        "CheckPulseAtmStarExtras",
        "CheckRedoStarExtras",
        "ConductiveFlameStarExtras",
        "ConserveAngularMomentumStarExtras",
        "ConvCoreCpmStarExtras",
        "DiffusionSmoothnessStarExtras",
        "Dynamo15MStarExtras",
        "ExtendedConvectivePenetrationStarExtras",
        "GyreInMesaStarExtras",
        "Hb2MStarExtras",
        "HighRotDarkeningStarExtras",
        "HighRotation20MZ2m2StarExtras",
        "HotCoolWindStarExtras",
        "HseRiemannStarExtras",
        "LowZStarExtras",
        "MagneticBrakingStarExtras",
        "MakeCoWdStarExtras",
        "MakeEnvStarExtras",
        "MakeONeWdStarExtras",
        "MakePreCcsn13bvnStarExtras",
        "MakeSdbStarExtras",
        "MsOpMonoStarExtras",
        "NeutronStarEnvStarExtras",
        "OtherPhysicsHooksStarExtras",
        "PisnStarExtras",
        "PpisnStarExtras",
        "RadiativeLevitationStarExtras",
        "PreMs12MCoreCollapseStarExtras",
        "PreMs1MToWdStarExtras",
        "PreMs20MCoreCollapseStarExtras",
        "RCrBStarExtras",
        "RelaxCompositionJEntropyStarExtras",
        "RspGyreExtras",
        "SemiconvectionStarExtras",
        "SimplexSolarCalibrationStarExtras",
        "SplitBurnBigNetStarExtras",
        "TTauGradrStarExtras",
        "Thermohaline1MStarExtras",
        "TzoStarExtras",
        "WdAccSmallDmStarExtras",
        "WdAicStarExtras",
        "WdCool06MStarExtras",
        "WdDiffusionStarExtras",
        "WdNovaBurstStarExtras",
    }
)

# Binary handlers whose snapshot keys are supplied by `build_binary_snapshot`
# (`crates/spyres-py/src/extras_py.rs`). All 5 custom binary handlers in the
# MESA 26.4.1 manifest are now adapter-served (`#148`).
ADAPTER_SERVED_BINARY_HANDLERS: frozenset[str] = frozenset(
    {
        "DoubleBhBinaryExtras",
        "JdotGrCheckBinaryExtras",
        "JdotLsCheckBinaryExtras",
        "JdotMlCheckBinaryExtras",
        "WindFedBhHmxbBinaryExtras",
    }
)


# Roles a handler may declare in `upstream_routines` for an upstream routine it
# does not execute: "output" (writes only terminal output, files or columns
# that no comparison reads), "restart" (photo read and the extra-info storage
# it restores; the harness never restarts from a photo) and "inert"
# (has no effect for any inlist the case runs: dead branches, unused
# constants, or logic disabled by the case's inlists). Any other value names
# the handler method that implements the routine.
NON_EXECUTED_ROUTINE_ROLES: frozenset[str] = frozenset(
    {"output", "restart", "inert"}
)


def uncovered_routines(
    suite: str, case_dir: pathlib.Path | str, handler: Any
) -> tuple[str, ...]:
    """Return the case's custom upstream routines the handler does not declare.

    Args:
        suite: Suite identifier (`"star"`, `"binary"`, or `"astero"`).
        case_dir: Path to the case directory on disk.
        handler: Attached handler; its `upstream_routines` mapping declares,
            for each upstream routine, the method that implements it or a
            role in `NON_EXECUTED_ROUTINE_ROLES`.

    Returns:
        Sorted names of routines that `routine_diff.custom_routines` finds
        in the case and the handler does not declare.
    """
    declared = getattr(handler, "upstream_routines", {})
    custom = {
        name
        for names in routine_diff.custom_routines(suite, case_dir).values()
        for name in names
    }
    return tuple(sorted(custom - set(declared)))


def classify_case_extras(suite: str, case_dir: pathlib.Path | str) -> str:
    """Classify a case's upstream extras sources.

    Args:
        suite: Suite identifier (`"star"`, `"binary"`, or `"astero"`).
        case_dir: Path to the case directory on disk.

    Returns:
        `"ported"` when `resolve_case_extras` attaches a handler, `"stock"`
        when the normalized sources equal a reviewed no-logic template, and
        `"unported"` otherwise. An unported case runs with default no-op
        hooks, so its upstream extras logic is not executed. A case whose
        handler is written but not in `ADAPTER_SERVED_STAR_HANDLERS` or
        `ADAPTER_SERVED_BINARY_HANDLERS` is `"unported"`, as is one whose
        attached handler lists `unported_routines` or leaves a custom
        upstream routine undeclared (`uncovered_routines`).
    """
    handler = resolve_case_extras(suite, case_dir)
    if handler is not None:
        # An attached handler that still skips routines with case logic
        # (for example an astero case's `extras_after_evolve`) is unported.
        if getattr(handler, "unported_routines", ()):
            return "unported"
        # Every routine that differs from the template or the testhub
        # skeleton must be declared implemented, output-only, restart-only
        # or inert, or the case did not run what upstream runs.
        if uncovered_routines(suite, case_dir, handler):
            return "unported"
        return "ported"
    if extras_source_digest(case_dir) in STOCK_EXTRAS_DIGESTS:
        return "stock"
    return "unported"


def resolve_case_extras(suite: str, case_dir: pathlib.Path | str) -> Any:
    """Resolve the test-side extras handler to attach to a run.

    Args:
        suite: Suite identifier (`"star"`, `"binary"`, or `"astero"`).
        case_dir: Path to the case directory on disk.

    Returns:
        Python extras object implementing `StarExtras` or `BinaryExtras`
        callbacks or an astero case's `set_param`, or `None` when the
        upstream source uses default no-op hooks or its handler cannot run
        through the adapter yet (see `ADAPTER_SERVED_STAR_HANDLERS` and
        `ADAPTER_SERVED_BINARY_HANDLERS`).
    """
    handler = match_case_extras(suite, case_dir)
    if handler is None:
        return None
    if (
        suite == "star"
        and not isinstance(handler, rsp_extras.RspPeriodLimitExtras)
        and type(handler).__name__ not in ADAPTER_SERVED_STAR_HANDLERS
    ):
        return None
    if (
        suite == "binary"
        and type(handler).__name__ not in ADAPTER_SERVED_BINARY_HANDLERS
    ):
        return None
    return handler


def match_case_extras(suite: str, case_dir: pathlib.Path | str) -> Any:
    """Match the handler written for a case, whether or not it can run.

    Args:
        suite: Suite identifier (`"star"`, `"binary"`, or `"astero"`).
        case_dir: Path to the case directory on disk.

    Returns:
        The handler object matched from the upstream Fortran source, or
        `None` when no handler is written for it. Use `resolve_case_extras`
        for the handler to attach to a run.
    """
    root = pathlib.Path(case_dir)
    if suite == "star":
        raw_star = load_fortran_source(root, "run_star_extras.f90")
        if not raw_star:
            return None
        norm_star = normalize_fortran(raw_star)
        rsp_handler = rsp_extras.match_rsp_extras(norm_star)
        if rsp_handler is not None:
            return rsp_handler
        return star_extras.match_star_extras(norm_star)
    if suite == "binary":
        raw_bin = load_fortran_source(root, "run_binary_extras.f90")
        if not raw_bin:
            return None
        raw_star = load_fortran_source(root, "run_star_extras.f90")
        norm_bin = normalize_fortran(raw_bin)
        norm_star = normalize_fortran(raw_star) if raw_star else ""
        return binary_extras.match_binary_extras(norm_bin, norm_star)
    if suite == "astero":
        raw_star = load_fortran_source(root, "run_star_extras.f90")
        if not raw_star:
            return None
        return astero_extras.match_astero_extras(
            normalize_fortran(raw_star), source_sha256
        )
    return None
