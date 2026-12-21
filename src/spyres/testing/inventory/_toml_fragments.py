# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared TOML fragment partition tables, merger engine, and output checks."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any

from spyres.testing.inventory import _port_parsers, port_manifest

STAR_SUBAREA_STEMS: tuple[str, ...] = (
    "star",
    "star__solver",
    "star__init",
    "star__step",
    "star__io",
    "star__rsp",
)

STAR_UPSTREAM_SUBAREA: dict[str, frozenset[str]] = {
    "star__solver": frozenset(
        {
            "star/private/star_solver.f90",
            "star/private/solver_support.f90",
            "star/private/star_bcyclic.f90",
            "star/private/hydro_alpha_rti_eqns.f90",
            "star/private/hydro_chem_eqns.f90",
            "star/private/hydro_energy.f90",
            "star/private/hydro_eqns.f90",
            "star/private/hydro_momentum.f90",
            "star/private/hydro_riemann.f90",
            "star/private/hydro_temperature.f90",
            "star/private/hydro_vars.f90",
            "star/private/tdc_hydro.f90",
            "star/private/tdc_hydro_support.f90",
            "star/private/eps_grav.f90",
            "star/private/brunt.f90",
            "star/private/auto_diff_support.f90",
            "star/private/micro.f90",
            "star/private/atm_support.f90",
            "star/private/eos_support.f90",
            "star/private/kap_support.f90",
            "star/private/net.f90",
            "star/private/neu.f90",
            "star/private/ionization_potentials.f90",
            "star/private/mod_typical_charge.f90",
            "star/private/turb_support.f90",
        }
    ),
    "star__init": frozenset(
        {
            "star/job/run_star_support.f90",
            "star/private/init.f90",
            "star/private/init_model.f90",
            "star/private/pre_ms_model.f90",
            "star/private/create_initial_model.f90",
            "star/private/relax.f90",
            "star/private/set_flags.f90",
            "star/private/remove_shells.f90",
            "star/private/adjust_mass.f90",
            "star/private/adjust_net.f90",
            "star/private/adjust_xyz.f90",
            "star/private/adjust_mesh.f90",
            "star/private/adjust_mesh_split_merge.f90",
            "star/private/adjust_mesh_support.f90",
            "star/private/mesh_adjust.f90",
            "star/private/mesh_functions.f90",
            "star/private/mesh_plan.f90",
            "star/private/mass_utils.f90",
            "star/private/eps_mdot.f90",
        }
    ),
    "star__step": frozenset(
        {
            "star/private/evolve.f90",
            "star/private/evolve_support.f90",
            "star/private/struct_burn_mix.f90",
            "star/private/timestep.f90",
            "star/private/do_one_utils.f90",
            "star/private/mix_info.f90",
            "star/private/conv_premix.f90",
            "star/private/overshoot.f90",
            "star/private/overshoot_exp.f90",
            "star/private/overshoot_step.f90",
            "star/private/overshoot_utils.f90",
            "star/private/predictive_mix.f90",
            "star/private/turb_info.f90",
            "star/private/diffusion.f90",
            "star/private/diffusion_procs.f90",
            "star/private/diffusion_support.f90",
            "star/private/element_diffusion.f90",
            "star/private/paquette_coeffs.f90",
            "star/private/phase_separation.f90",
            "star/private/winds.f90",
            "star/private/hydro_rotation.f90",
            "star/private/rotation_mix_info.f90",
            "star/private/solve_omega_mix.f90",
            "star/private/magnetic_diffusion.f90",
            "star/private/gravity_darkening.f90",
            "star/private/starspots.f90",
        }
    ),
    "star__io": frozenset(
        {
            "star/job/other_extras.f90",
            "star/job/run_star.f90",
            "star/private/ctrls_io.f90",
            "star/private/star_job_ctrls_io.f90",
            "star/private/history.f90",
            "star/private/history_specs.f90",
            "star/private/star_history_def.f90",
            "star/private/profile.f90",
            "star/private/profile_getval.f90",
            "star/private/star_profile_def.f90",
            "star/private/photo_in.f90",
            "star/private/photo_out.f90",
            "star/private/read_model.f90",
            "star/private/write_model.f90",
            "star/private/report.f90",
        }
    ),
    "star__rsp": frozenset(
        {
            "star/other/other_rsp_build_model.f90",
            "star/other/other_rsp_linear_analysis.f90",
            "star/private/hydro_rsp2.f90",
            "star/private/hydro_rsp2_support.f90",
            "star/private/pulse.f90",
            "star/private/pulse_cafein.f90",
            "star/private/pulse_fgong.f90",
            "star/private/pulse_gr1d.f90",
            "star/private/pulse_gsm.f90",
            "star/private/pulse_gyre.f90",
            "star/private/pulse_osc.f90",
            "star/private/pulse_saio.f90",
            "star/private/pulse_utils.f90",
            "star/private/rsp.f90",
            "star/private/rsp_build.f90",
            "star/private/rsp_def.f90",
            "star/private/rsp_eval_eos_and_kap.f90",
            "star/private/rsp_lina.f90",
            "star/private/rsp_relax_env.f90",
            "star/private/rsp_step.f90",
        }
    ),
}

STAR_TEST_DIR_TO_SUBAREA: dict[str, str] = {
    "core": "star",
    "hydro_solver": "star__solver",
    "micro": "star__solver",
    "init_relax": "star__init",
    "mesh_mass": "star__init",
    "evolve_timestep": "star__step",
    "mix_diffusion": "star__step",
    "rotation_winds_extras": "star__step",
    "controls_io": "star__io",
    "history_numerics_mode_test": "star__io",
    "step_trace_env": "star__io",
    "stepdump_env": "star__io",
    "multi_stars_stepdump_id": "star__io",
    "rsp": "star__rsp",
    "pulse": "star__rsp",
}

RUNNER_STAR_TEST_TO_SUBAREA: dict[str, str] = {
    "multi_stars_stepdump_id/main.rs": "star__io",
    "stepdump_env/main.rs": "star__io",
    "runner_rsp/rsp_parity.rs": "star__rsp",
    "runner_star_suite/star_module_hex.rs": "star",
    "runner_star_suite/relax_inlist_integration.rs": "star__init",
    "runner_star_suite/relax_quick_passes.rs": "star__init",
    "runner_star_suite/io_controls_299.rs": "star__io",
    "runner_star_suite/mesa_logs_roundtrip.rs": "star__io",
    "runner_star_suite/stage_handoff_reload.rs": "star__step",
    "runner_star_suite/stage_stepper_counters.rs": "star__step",
    "runner_star_suite/extras_profile_header.rs": "star__step",
    "runner_star_suite/other_overshoot_hook.rs": "star__step",
}

STAR_SRC_DIR_TO_SUBAREA: dict[str, str] = {
    "solver": "star__solver",
    "hydro": "star__solver",
    "micro": "star__solver",
    "init": "star__init",
    "mesh": "star__init",
    "evolve": "star__step",
    "mix": "star__step",
    "diffusion": "star__step",
    "winds": "star__step",
    "rotation": "star__step",
    "controls": "star__io",
    "inlist": "star__io",
    "io": "star__io",
    "rsp": "star__rsp",
    "pulse": "star__rsp",
    "state": "star",
}

STAR_UNIT_TEST_OVERRIDES: dict[str, str] = {
    "controls_op_mono": "star__solver",
    "core_hydro_evolve": "star__solver",
    "core_ad": "star__solver",
    "core_mesh_winds": "star__init",
    "time_primary": "star__step",
    "inlist_inventory": "star",
    "inlist_runner": "star",
}

STAR_UNIT_TEST_PREFIXES: tuple[tuple[str, str], ...] = (
    ("solver_", "star__solver"),
    ("hydro_", "star__solver"),
    ("micro_", "star__solver"),
    ("fidelity1_", "star__solver"),
    ("init_", "star__init"),
    ("mesh_", "star__init"),
    ("evolve_", "star__step"),
    ("mix_", "star__step"),
    ("diffusion_", "star__step"),
    ("rotation_", "star__step"),
    ("controls_", "star__io"),
    ("inlist_", "star__io"),
    ("io_", "star__io"),
    ("rsp_", "star__rsp"),
    ("pulse_", "star__rsp"),
)

CRATE_TO_MODULE: dict[str, str] = {
    "spyres-adipls": "adipls",
    "spyres-astero": "astero",
    "spyres-atm": "atm",
    "spyres-autodiff": "auto_diff",
    "spyres-bench": "tooling",
    "spyres-binary": "binary",
    "spyres-chem": "chem",
    "spyres-colors": "colors",
    "spyres-const": "const",
    "spyres-crlibm-sys": "tooling",
    "spyres-data": "tooling",
    "spyres-eos": "eos",
    "spyres-gyre": "gyre",
    "spyres-interp1d": "interp_1d",
    "spyres-interp2d": "interp_2d",
    "spyres-ionization": "ionization",
    "spyres-kap": "kap",
    "spyres-math": "math",
    "spyres-mtx": "mtx",
    "spyres-net": "net",
    "spyres-neu": "neu",
    "spyres-num": "num",
    "spyres-py": "tooling",
    "spyres-rates": "rates",
    "spyres-replay": "tooling",
    "spyres-replay-state": "tooling",
    "spyres-runner": "tooling",
    "spyres-schema": "tooling",
    "spyres-star": "star",
    "spyres-stella": "stella",
    "spyres-testing": "tooling",
    "spyres-turb": "turb",
    "spyres-utils": "utils",
}

UPSTREAM_FRAGMENT_STEMS: frozenset[str] = (
    frozenset(port_manifest.MODULE_ORDER) - {"star"}
) | frozenset(STAR_SUBAREA_STEMS)

VALID_FRAGMENT_STEMS: frozenset[str] = UPSTREAM_FRAGMENT_STEMS | frozenset(
    {"tooling"}
)


def _assert_disjoint_subareas() -> None:
    seen: dict[str, str] = {}
    for stem, paths in STAR_UPSTREAM_SUBAREA.items():
        for up in paths:
            if up in seen:
                raise RuntimeError(
                    f"duplicate star upstream path {up!r} in {seen[up]} and "
                    f"{stem}"
                )
            seen[up] = stem


_assert_disjoint_subareas()


def stem_module(stem: str) -> str:
    """Return the canonical module name owning fragment ``stem``."""
    return "star" if stem.startswith("star__") else stem


def star_upstream_subarea(upstream_path: str) -> str:
    """Return the ``star*`` fragment stem owning ``upstream_path``."""
    matched = [
        stem
        for stem, paths in STAR_UPSTREAM_SUBAREA.items()
        if upstream_path in paths
    ]
    if len(matched) > 1:
        raise ValueError(
            f"{upstream_path}: matches multiple sub-areas {matched}"
        )
    if matched:
        return matched[0]
    return "star"


def upstream_fragment_stem(
    upstream_path: str, module: str | None = None
) -> str:
    """Resolve the fragment stem for an upstream MESA relative path."""
    classified = _port_parsers.classify_upstream_relpath(upstream_path)
    if classified is None:
        raise ValueError(
            f"{upstream_path}: upstream path has no module classification"
        )
    if module is not None and module != classified:
        raise ValueError(
            f"{upstream_path}: module {module!r} != classified {classified!r}"
        )
    if classified == "star":
        return star_upstream_subarea(upstream_path)
    return classified


def star_path_subarea(relpath: str) -> str:
    """Resolve the ``star*`` fragment stem for a SPYRES test or source path."""
    norm = relpath.replace("\\", "/")
    tests_prefix = "crates/spyres-star/tests/"
    unit_prefix = "crates/spyres-star/src/unit_tests/"
    src_prefix = "crates/spyres-star/src/"

    runner_tests_prefix = "crates/spyres-runner/tests/"
    if norm.startswith(runner_tests_prefix):
        rest = norm[len(runner_tests_prefix) :]
        if rest in RUNNER_STAR_TEST_TO_SUBAREA:
            return RUNNER_STAR_TEST_TO_SUBAREA[rest]

    if norm.startswith(tests_prefix):
        rest = norm[len(tests_prefix) :]
        subdir = rest.split("/", 1)[0]
        if subdir not in STAR_TEST_DIR_TO_SUBAREA:
            raise ValueError(
                f"{norm}: unregistered crates/spyres-star/tests/{subdir}/ "
                "directory; add it to STAR_TEST_DIR_TO_SUBAREA"
            )
        return STAR_TEST_DIR_TO_SUBAREA[subdir]

    if norm.startswith(unit_prefix):
        stem = pathlib.PurePosixPath(norm).stem
        if stem in STAR_UNIT_TEST_OVERRIDES:
            return STAR_UNIT_TEST_OVERRIDES[stem]
        for prefix, subarea in STAR_UNIT_TEST_PREFIXES:
            if stem.startswith(prefix):
                return subarea
        return "star"

    if norm.startswith(src_prefix):
        rest = norm[len(src_prefix) :]
        if "/" in rest:
            subdir = rest.split("/", 1)[0]
            if subdir not in STAR_SRC_DIR_TO_SUBAREA:
                raise ValueError(
                    f"{norm}: unregistered crates/spyres-star/src/{subdir}/ "
                    "directory; add it to STAR_SRC_DIR_TO_SUBAREA"
                )
            return STAR_SRC_DIR_TO_SUBAREA[subdir]
        return "star"

    if norm.startswith("tests/") and norm.endswith(".py"):
        return "star"

    raise ValueError(f"{norm}: cannot resolve star sub-area for path")


def crate_module(crate: str) -> str:
    """Return the canonical module owning Cargo package ``crate``."""
    if crate not in CRATE_TO_MODULE:
        raise ValueError(f"unknown Cargo crate {crate!r} in CRATE_TO_MODULE")
    return CRATE_TO_MODULE[crate]


def validate_star_test_dirs(repo_root: pathlib.Path) -> None:
    """Fail if any directory with ``.rs`` tests lacks a sub-area mapping."""
    tests_root = repo_root / "crates" / "spyres-star" / "tests"
    if not tests_root.is_dir():
        return
    for child in sorted(tests_root.iterdir()):
        if not child.is_dir() or child.name in STAR_TEST_DIR_TO_SUBAREA:
            continue
        if any(child.rglob("*.rs")):
            raise ValueError(
                f"crates/spyres-star/tests/{child.name}: unregistered star "
                "test directory; add it to STAR_TEST_DIR_TO_SUBAREA"
            )


def resolve_fragment_dir(
    path: pathlib.Path,
    monolith_name: str,
    *,
    require_metadata: bool = False,
) -> pathlib.Path | None:
    """Resolve a fragment directory from ``path`` or its sibling directory.

    Rule order:
    1. If ``path`` is a directory, resolve it directly (requiring
       ``_metadata.toml`` when ``require_metadata`` is true).
    2. Else if ``path.name == monolith_name`` and the sibling fragment
       directory ``path.parent / path.stem`` exists, resolve that directory so
       local monolith files never shadow fragments.
    3. Otherwise return ``None``.

    Raises:
        FileNotFoundError: If a resolved fragment directory lacks
            ``_metadata.toml`` when ``require_metadata`` is true.
    """
    candidate: pathlib.Path | None = None
    if path.is_dir():
        candidate = path
    elif path.name == monolith_name:
        frag_dir = path.parent / path.stem
        if frag_dir.is_dir():
            candidate = frag_dir
    if candidate is None:
        return None
    if require_metadata and not (candidate / "_metadata.toml").is_file():
        raise FileNotFoundError(candidate / "_metadata.toml")
    return candidate


def iter_fragment_toml_files(
    frag_dir: pathlib.Path,
    *,
    metadata_filename: str | None = None,
) -> list[pathlib.Path]:
    """Return sorted data fragment ``*.toml`` files under ``frag_dir``."""
    if not frag_dir.is_dir():
        raise FileNotFoundError(frag_dir)
    out: list[pathlib.Path] = []
    for child in sorted(frag_dir.iterdir()):
        if child.is_dir() or child.suffix != ".toml":
            raise ValueError(
                f"{child}: unexpected non-TOML entry in fragment directory"
            )
        if metadata_filename is not None and child.name == metadata_filename:
            continue
        out.append(child)
    return out


def load_registry_source[RegistryT](
    path: pathlib.Path,
    monolith_name: str,
    *,
    require_metadata: bool,
    parse_dir: Callable[[pathlib.Path], RegistryT],
    parse_file: Callable[[pathlib.Path], RegistryT],
    missing_default: Callable[[], RegistryT] | None = None,
) -> RegistryT:
    """Load a registry using fragment-first resolution with file fallback."""
    frag_dir = resolve_fragment_dir(
        path, monolith_name, require_metadata=require_metadata
    )
    if frag_dir is not None:
        return parse_dir(frag_dir)
    if path.is_file():
        return parse_file(path)
    if missing_default is not None:
        return missing_default()
    raise FileNotFoundError(path)


def has_registry_source(
    path: pathlib.Path,
    monolith_name: str,
    *,
    require_metadata: bool,
) -> bool:
    """Return whether a fragment directory or file resolves for ``path``."""
    return (
        resolve_fragment_dir(
            path, monolith_name, require_metadata=require_metadata
        )
        is not None
        or path.is_file()
    )


def _display_rel(path: pathlib.Path, repo_root: pathlib.Path) -> str:
    """Return a clean repo-relative POSIX label for status messages."""
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def check_generated_outputs(
    outputs: Mapping[pathlib.Path, str],
    *,
    repo_root: pathlib.Path,
    check: bool,
    stale_paths: Sequence[pathlib.Path] = (),
    quiet: bool = False,
) -> int:
    """Verify byte-identity or write deterministic generated outputs.

    Args:
        outputs: Mapping of destination file paths to full UTF-8 contents.
        repo_root: Repository root used for relative diagnostic messages.
        check: If ``True``, compare disk contents byte-for-byte without
            writing; otherwise create parent directories and write files.
        stale_paths: Obsolete files expected absent in ``--check`` mode and
            unlinked when writing.
        quiet: Suppress informational write notices when writing outputs.

    Returns:
        ``0`` on success, or ``1`` if any file differs or is missing/stale
        in ``--check`` mode.
    """
    bad = False
    for path in sorted(outputs):
        expected = outputs[path]
        rel = _display_rel(path, repo_root)
        if check:
            changed = (
                not path.is_file()
                or path.read_text(encoding="utf-8") != expected
            )
            if changed:
                print(
                    f"ERROR: {rel} differs from regeneration",
                    file=sys.stderr,
                )
                bad = True
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(expected)
            if not quiet:
                print(f"Wrote {rel}")

    for stale in sorted(stale_paths):
        if not stale.exists():
            continue
        rel = _display_rel(stale, repo_root)
        if check:
            print(f"ERROR: unexpected stale fragment {rel}", file=sys.stderr)
            bad = True
        else:
            stale.unlink()
            if not quiet:
                print(f"Removed {rel}")

    return 1 if (check and bad) else 0


@dataclasses.dataclass(frozen=True)
class RegistrySpec[EntryT, MetaT]:
    """Declarative specification for one split TOML registry."""

    name: str
    fragment_dir: pathlib.Path
    target_path: pathlib.Path
    expected_stems: frozenset[str]
    allow_missing_stems: bool
    metadata_filename: str | None
    load_fragment: Callable[[pathlib.Path, Any], list[EntryT]]
    partition_stem: Callable[[EntryT, Any], str]
    entry_key: Callable[[EntryT], Hashable]
    render_fragment: Callable[[Sequence[EntryT], str], str]
    render_merged: Callable[[Sequence[EntryT], MetaT | None], str]
    load_metadata: Callable[[pathlib.Path], MetaT] | None = None
    render_metadata: Callable[[MetaT], str] | None = None
    pre_validate: Callable[[pathlib.Path], None] | None = None
    load_context: Callable[[pathlib.Path], Any] | None = None
    canonicalize_entry: Callable[[EntryT], Any] | None = None
    committed_composite: bool = True


def collect_and_validate_fragments[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    repo_root: pathlib.Path,
) -> tuple[MetaT | None, list[EntryT]]:
    """Load, partition-check, and deduplicate all fragments of ``spec``."""
    if spec.pre_validate is not None:
        spec.pre_validate(repo_root)
    frag_dir = repo_root / spec.fragment_dir
    if not frag_dir.is_dir():
        raise ValueError(
            f"{spec.fragment_dir.as_posix()}: missing fragment directory"
        )

    toml_files: dict[str, pathlib.Path] = {}
    for child in sorted(frag_dir.iterdir()):
        if child.is_dir() or child.suffix != ".toml":
            raise ValueError(
                f"{_display_rel(child, repo_root)}: unexpected non-TOML "
                "entry in fragment directory"
            )
        toml_files[child.stem] = child

    meta: MetaT | None = None
    meta_stem: str | None = None
    if spec.metadata_filename is not None:
        meta_path = frag_dir / spec.metadata_filename
        if not meta_path.is_file():
            raise ValueError(
                f"{_display_rel(meta_path, repo_root)}: missing metadata file"
            )
        if spec.load_metadata is None:
            raise RuntimeError(f"{spec.name}: missing load_metadata handler")
        meta = spec.load_metadata(meta_path)
        meta_stem = meta_path.stem

    present: dict[str, pathlib.Path] = {}
    for stem, path in toml_files.items():
        if meta_stem is not None and stem == meta_stem:
            continue
        if stem not in spec.expected_stems:
            raise ValueError(
                f"{_display_rel(path, repo_root)}: unknown fragment stem "
                f"{stem!r} for {spec.name}"
            )
        present[stem] = path

    if not spec.allow_missing_stems:
        missing = sorted(spec.expected_stems - set(present))
        if missing:
            raise ValueError(
                f"{spec.name}: missing required fragment file(s): {missing}"
            )

    context = spec.load_context(repo_root) if spec.load_context else None
    seen: dict[Hashable, str] = {}
    collected: list[EntryT] = []
    for stem in sorted(present):
        path = present[stem]
        rel = _display_rel(path, repo_root)
        for entry in spec.load_fragment(path, context):
            key = spec.entry_key(entry)
            expected = spec.partition_stem(entry, context)
            if expected != stem:
                raise ValueError(
                    f"{rel}: entry {key!r} belongs in '{expected}.toml', "
                    f"not '{stem}.toml'"
                )
            if key in seen:
                raise ValueError(
                    f"{rel}: duplicate key {key!r} already declared in "
                    f"'{seen[key]}.toml'"
                )
            seen[key] = stem
            collected.append(entry)

    return meta, collected


def render_merged_registry[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    repo_root: pathlib.Path,
) -> str:
    """Load fragments for ``spec`` and render the merged monolith string."""
    loaded = collect_and_validate_fragments(spec, repo_root)
    return spec.render_merged(loaded[1], loaded[0])


def _build_fragment_outputs_with_context[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    repo_root: pathlib.Path,
    entries: Sequence[EntryT],
    metadata: MetaT | None,
) -> tuple[dict[pathlib.Path, str], list[pathlib.Path], Any]:
    if spec.pre_validate is not None:
        spec.pre_validate(repo_root)
    context = spec.load_context(repo_root) if spec.load_context else None
    frag_dir = repo_root / spec.fragment_dir
    grouped: dict[str, list[EntryT]] = {}
    seen: dict[Hashable, str] = {}

    for entry in entries:
        key = spec.entry_key(entry)
        stem = spec.partition_stem(entry, context)
        if stem not in spec.expected_stems:
            raise ValueError(
                f"{spec.name}: resolved invalid stem {stem!r} for {key!r}"
            )
        if key in seen:
            raise ValueError(
                f"{spec.name}: duplicate key {key!r} in split inputs"
            )
        seen[key] = stem
        grouped.setdefault(stem, []).append(entry)

    outputs: dict[pathlib.Path, str] = {}
    if spec.metadata_filename is not None:
        if metadata is None or spec.render_metadata is None:
            raise RuntimeError(f"{spec.name}: metadata handler required")
        outputs[frag_dir / spec.metadata_filename] = spec.render_metadata(
            metadata
        )

    stems = (
        sorted(grouped)
        if spec.allow_missing_stems
        else sorted(spec.expected_stems)
    )
    for stem in stems:
        outputs[frag_dir / f"{stem}.toml"] = spec.render_fragment(
            grouped.get(stem, []), stem
        )

    stale: list[pathlib.Path] = []
    if frag_dir.is_dir():
        for existing in sorted(frag_dir.glob("*.toml")):
            if existing not in outputs:
                stale.append(existing)
    return outputs, stale, context


def build_fragment_outputs[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    repo_root: pathlib.Path,
    entries: Sequence[EntryT],
    metadata: MetaT | None,
) -> tuple[dict[pathlib.Path, str], list[pathlib.Path]]:
    """Build target fragment file contents and obsolete files for deletion."""
    outputs, stale, _ = _build_fragment_outputs_with_context(
        spec, repo_root, entries, metadata
    )
    return outputs, stale


def _is_git_tracked(repo_root: pathlib.Path, relpath: pathlib.Path) -> bool:
    if not (repo_root / ".git").exists():
        return False
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "ls-files",
            "--error-unmatch",
            relpath.as_posix(),
        ],
        check=False,
        capture_output=True,
    )
    return proc.returncode == 0


def check_uncommitted_outputs(
    outputs: Mapping[pathlib.Path, str],
    *,
    repo_root: pathlib.Path,
    check: bool,
    output_dir: pathlib.Path | None = None,
    quiet: bool = False,
) -> int:
    """Validate un-committed renders in ``--check`` mode or write previews."""
    if output_dir is not None:
        out_root = output_dir.resolve()
        targets = {out_root / path.name: text for path, text in outputs.items()}
        rc = check_generated_outputs(
            targets, repo_root=repo_root, check=check, quiet=quiet
        )
        if rc != 0 or not check:
            return rc
    elif not check:
        return check_generated_outputs(
            outputs, repo_root=repo_root, check=False, quiet=quiet
        )
    bad = False
    for path in sorted(outputs):
        if path.suffix == ".json":
            json.loads(outputs[path])
        elif not outputs[path].strip():
            print(
                f"ERROR: empty output for {_display_rel(path, repo_root)}",
                file=sys.stderr,
            )
            bad = True
        try:
            rel = path.resolve().relative_to(repo_root.resolve())
        except ValueError:
            continue
        if _is_git_tracked(repo_root, rel):
            print(
                f"ERROR: {rel.as_posix()} must not be tracked in git",
                file=sys.stderr,
            )
            bad = True
    return 1 if bad else 0


def fragment_snapshot(
    spec: RegistrySpec[Any, Any], repo_root: pathlib.Path
) -> dict[str, str]:
    """Return sorted ``{filename: sha256_hex}`` for fragments of ``spec``."""
    frag_dir = repo_root / spec.fragment_dir
    if not frag_dir.is_dir():
        return {}
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(frag_dir.glob("*.toml"))
    }


def write_stamp_path(
    spec: RegistrySpec[Any, Any], repo_root: pathlib.Path
) -> pathlib.Path:
    """Return the git-ignored write-stamp path next to ``spec.target_path``."""
    return (
        repo_root / spec.target_path.parent / f".{spec.name}.write-stamp.json"
    )


def write_fragment_stamp(
    spec: RegistrySpec[Any, Any], repo_root: pathlib.Path
) -> None:
    """Record current fragment SHA-256 digests after ``--write``/``--split``."""
    stamp_path = write_stamp_path(spec, repo_root)
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "registry": spec.name,
        "fragments": fragment_snapshot(spec, repo_root),
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with stamp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def check_split_source_fresh[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    repo_root: pathlib.Path,
    monolith_meta: MetaT | None,
    monolith_entries: Sequence[EntryT],
) -> None:
    """Refuse ``--split`` if fragments drifted from the last ``--write``.

    When a write stamp exists, compare every fragment file's SHA-256 digest
    against the stamp. When no stamp exists (for example, a pre-existing or
    tracked monolith) and the fragment directory exists, allow splitting only
    if the current fragments already match the monolith semantically.
    """
    stamp_path = write_stamp_path(spec, repo_root)
    if stamp_path.is_file():
        try:
            raw = json.loads(stamp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"{spec.name}: unreadable write stamp "
                f"{_display_rel(stamp_path, repo_root)} ({exc}). "
                "Run --write first or pass --force-from-monolith."
            ) from exc
        recorded = raw.get("fragments") if isinstance(raw, dict) else None
        if not isinstance(recorded, dict) or not all(
            isinstance(k, str) and isinstance(v, str)
            for k, v in recorded.items()
        ):
            raise ValueError(
                f"{spec.name}: invalid write stamp "
                f"{_display_rel(stamp_path, repo_root)}. "
                "Run --write first or pass --force-from-monolith."
            )
        current = fragment_snapshot(spec, repo_root)
        changed = sorted(
            name
            for name in set(current) | set(recorded)
            if current.get(name) != recorded.get(name)
        )
        if changed:
            names = ", ".join(changed)
            raise ValueError(
                f"{spec.name}: fragment(s) changed since last --write "
                f"({names}); refusing to overwrite from stale monolith. "
                "Run --write first or pass --force-from-monolith."
            )
        return

    frag_dir = repo_root / spec.fragment_dir
    if not frag_dir.is_dir():
        return
    try:
        loaded = collect_and_validate_fragments(spec, repo_root)
    except (ValueError, tomllib.TOMLDecodeError, KeyError, TypeError) as exc:
        raise ValueError(
            f"{spec.name}: no write stamp found and fragments failed "
            f"validation ({exc}); refusing to overwrite from monolith. "
            "Run --write first or pass --force-from-monolith."
        ) from exc
    if loaded[0] != monolith_meta or not entries_equivalent(
        spec, loaded[1], monolith_entries
    ):
        raise ValueError(
            f"{spec.name}: no write stamp found and fragments differ from "
            f"{spec.target_path.as_posix()}; refusing to overwrite from "
            "possibly stale monolith. Run --write first or pass "
            "--force-from-monolith."
        )


def merge_registry[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    repo_root: pathlib.Path,
    *,
    check: bool,
    quiet: bool = False,
) -> int:
    """Validate and optionally write merged monolith output for ``spec``."""
    rendered = render_merged_registry(spec, repo_root)
    if check and not spec.committed_composite:
        tomllib.loads(rendered)
        if _is_git_tracked(repo_root, spec.target_path):
            print(
                f"ERROR: {spec.target_path.as_posix()} must not be tracked "
                "in git",
                file=sys.stderr,
            )
            return 1
        return 0
    rc = check_generated_outputs(
        {repo_root / spec.target_path: rendered},
        repo_root=repo_root,
        check=check,
        quiet=quiet,
    )
    if not check and rc == 0:
        write_fragment_stamp(spec, repo_root)
    return rc


def entries_equivalent[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    existing: Sequence[EntryT],
    expected: Sequence[EntryT],
) -> bool:
    """Return whether two parsed fragment record lists match by key."""
    norm = spec.canonicalize_entry
    existing_by_key: dict[Hashable, Any] = {}
    for entry in existing:
        key = spec.entry_key(entry)
        if key in existing_by_key:
            return False
        existing_by_key[key] = entry if norm is None else norm(entry)
    expected_by_key: dict[Hashable, Any] = {}
    for entry in expected:
        key = spec.entry_key(entry)
        if key in expected_by_key:
            return False
        expected_by_key[key] = entry if norm is None else norm(entry)
    return existing_by_key == expected_by_key


def _fragment_is_equivalent[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    path: pathlib.Path,
    expected_text: str,
    context: Any,
    tmp_dir: pathlib.Path,
) -> bool:
    """Return whether ``path`` holds the same parsed records as rendered."""
    if path.read_bytes() == expected_text.encode("utf-8"):
        return True
    tmp_path = tmp_dir / path.name
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(expected_text)
    is_meta = (
        spec.metadata_filename is not None
        and path.name == spec.metadata_filename
    )
    if is_meta:
        if spec.load_metadata is None:
            raise RuntimeError(f"{spec.name}: missing load_metadata handler")
        expected_meta = spec.load_metadata(tmp_path)
        try:
            existing_meta = spec.load_metadata(path)
        except (tomllib.TOMLDecodeError, ValueError, KeyError, TypeError):
            return False
        return bool(existing_meta == expected_meta)
    expected_entries = spec.load_fragment(tmp_path, context)
    try:
        existing_entries = spec.load_fragment(path, context)
    except (tomllib.TOMLDecodeError, ValueError, KeyError, TypeError):
        return False
    return entries_equivalent(spec, existing_entries, expected_entries)


def _drop_empty_stale_fragments[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    stale_paths: Sequence[pathlib.Path],
    context: Any,
) -> list[pathlib.Path]:
    """Keep already-empty stale fragments when empty stems are optional."""
    if not spec.allow_missing_stems:
        return list(stale_paths)
    kept_stale: list[pathlib.Path] = []
    for path in stale_paths:
        try:
            existing = spec.load_fragment(path, context)
        except (tomllib.TOMLDecodeError, ValueError, KeyError, TypeError):
            kept_stale.append(path)
            continue
        if existing:
            kept_stale.append(path)
    return kept_stale


def _drop_unchanged_fragments[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    outputs: Mapping[pathlib.Path, str],
    context: Any,
) -> dict[pathlib.Path, str]:
    """Omit existing fragment files matching their rendered records."""
    kept: dict[pathlib.Path, str] = {}
    with tempfile.TemporaryDirectory() as raw_tmp:
        tmp_dir = pathlib.Path(raw_tmp)
        for path, expected_text in outputs.items():
            if path.is_file() and _fragment_is_equivalent(
                spec, path, expected_text, context, tmp_dir
            ):
                continue
            kept[path] = expected_text
    return kept


def split_registry[EntryT, MetaT](
    spec: RegistrySpec[EntryT, MetaT],
    repo_root: pathlib.Path,
    entries: Sequence[EntryT],
    metadata: MetaT | None,
    *,
    check: bool,
    quiet: bool = False,
) -> int:
    """Write or byte-check fragment files for ``spec`` from ``entries``.

    When ``check`` is ``False``, existing fragment and metadata files whose
    parsed TOML records match the newly rendered output are left untouched
    (bytes and modification time preserved). Strict byte-for-byte comparison
    remains active when ``check`` is ``True``.
    """
    outputs, stale, context = _build_fragment_outputs_with_context(
        spec, repo_root, entries, metadata
    )
    if not check:
        outputs = _drop_unchanged_fragments(spec, outputs, context)
        stale = _drop_empty_stale_fragments(spec, stale, context)
    return check_generated_outputs(
        outputs,
        repo_root=repo_root,
        check=check,
        stale_paths=stale,
        quiet=quiet,
    )
