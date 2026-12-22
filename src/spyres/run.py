# SPDX-License-Identifier: GPL-3.0-or-later
"""User-facing ``spyres run <config_or_work_dir>`` CLI and runtime driver.

Executes ``spyres-config/1`` TOML files (or raw MESA ``26.4.1`` work
directories converted via :func:`spyres.migrate.convert.convert_case`) through
the explicit-path Rust config runners without importing ``spyres.testing``:

- Writes MESA-format ``LOGS/`` (and ``LOGS1/``/``LOGS2/`` for binary runs),
  saved ``.mod`` files, photos, and ``run_record.json`` into the output
  directory.
- Fails closed before step 1 when ``status = "unported_fortran_stub"`` is set
  or when ``language = "rust"`` requests an external crate handler not linked
  into ``spyres._rust``.
- Loads Python ``handler = "pkg.mod:factory"`` extras through
  :func:`spyres.extras.loader.load_handler`, relying on ``spyres._rust``'s
  ``hook_is_active`` probe so only overridden hooks dispatch, and refusing
  unwired overrides loudly.
- Enforces ``[policy]`` (``warn`` vs ``strict``, ``strict_notes``,
  ``acknowledge``, ``quiet_warnings``, ``verbose_notes``) on the emitted
  ``spyres-run-record/1`` payload.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pathlib
import sys
import tempfile
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, TextIO

from spyres._restart import resolve_restart_photo
from spyres.extras.astero import DefaultAsteroWorkExtras
from spyres.extras.loader import (
    SUITE_BASE_CLASSES,
    ExtrasError,
    ExtrasHandler,
    hook_is_active,
    load_handler,
)
from spyres.extras.types import SuiteName
from spyres.migrate import conflict_rules, convert, policy
from spyres.migrate.resolver import ConflictWarning, SourceLocation

ALLOWED_SUITES: frozenset[str] = frozenset({"star", "rsp", "binary", "astero"})
ALLOWED_NUMERICS: frozenset[str] = frozenset({"strict", "fast"})
ALLOWED_EXTRAS_LANGUAGES: frozenset[str] = frozenset({"none", "rust", "python"})
ALLOWED_EXTRAS_STATUSES: frozenset[str] = frozenset(
    {"active", "unported_fortran_stub"}
)

_WIRED_HOOK_METHODS: dict[SuiteName, frozenset[str]] = {
    "star": frozenset(
        {
            "extras_controls",
            "extras_startup",
            "set_rate_factors",
            "extras_start_step",
            "extras_check_model",
            "other_timestep_limit",
            "extras_finish_step",
            "extras_after_evolve",
            "other_cgrav",
            "other_alpha_mlt",
            "other_opacity_factor",
            "other_before_struct_burn_mix",
            "other_screening",
            "other_rate_get",
            "other_kap_get",
            "set_op_mono_factors",
            "other_surface_pt",
            "other_astero_freq_corr",
            "other_diffusion",
            "other_diffusion_coefficients",
            "other_diffusion_factor",
            "other_eps_grav",
            "other_kap_get_op_mono",
            "other_net_derivs",
            "other_net_get",
            "other_wind",
            "other_adjust_mdot",
            "other_torque",
            "other_energy",
            "other_overshooting_scheme",
            "other_adjust_mlt_gradt_fraction",
            "other_mesh_delta_coeff_factor",
            "other_mesh_functions",
            "other_build_initial_model",
            "other_rsp_build_model",
            "other_rsp_linear_analysis",
            "extra_history_columns",
            "extra_profile_columns",
            "other_photo_write",
            "other_photo_read",
            "extra_history_header_items",
            "extra_profile_header_items",
        }
    ),
    "binary": frozenset(
        {
            "extras_binary_startup",
            "extras_binary_start_step",
            "extras_binary_after_evolve",
            "other_wind_msun_yr",
            "check_model",
            "finish_step",
            "extra_binary_history_columns",
        }
    ),
    "astero": frozenset(
        {
            "set_param",
            "set_constraint_value",
            "extras_controls",
            "extras_startup",
            "set_rate_factors",
            "extra_history_columns",
            "extras_after_evolve",
        }
    ),
}

_INFER_SUITE_ORDER: tuple[SuiteName, ...] = ("astero", "binary", "star")


class RunConfigError(ValueError):
    """Raised when configuration loading, extras checks, or execution fail."""


@dataclass(frozen=True)
class LoadedExtras:
    """Validated Python extras binding prepared for a PyO3 config runner."""

    handler_spec: str
    table_name: str
    suite: SuiteName
    handler: ExtrasHandler


@dataclass(frozen=True)
class ResolvedTarget:
    """Resolved TOML path, input root, and output directory for a run."""

    config_path: pathlib.Path
    inputs_base_dir: pathlib.Path
    output_dir: pathlib.Path
    converted: bool


def _read_config_toml(config_path: pathlib.Path) -> dict[str, Any]:
    """Read and parse a ``spyres-config/1`` TOML file."""
    if not config_path.is_file():
        raise RunConfigError(f"config file not found: {config_path}")
    try:
        raw = config_path.read_text(encoding="utf-8")
        data = tomllib.loads(raw)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RunConfigError(
            f"failed to parse config {config_path}: {exc}"
        ) from exc
    return dict(data)


def _format_unported_stub_message(
    config_path: pathlib.Path,
    table_name: str,
    table: Mapping[str, Any],
) -> str:
    """Format the fail-closed refusal for ``unported_fortran_stub``."""
    src = str(table.get("fortran_source") or "<unspecified>")
    raw_hooks = table.get("detected_hooks")
    hooks = [str(h) for h in raw_hooks] if isinstance(raw_hooks, list) else []
    stub = str(table.get("stub_path") or "<none>")
    hooks_text = ", ".join(hooks) if hooks else "<none>"
    return (
        f"{config_path} {table_name}: refusing to run config with unmigrated "
        f"Fortran extras (status='unported_fortran_stub', "
        f"fortran_source={src!r}, detected_hooks=[{hooks_text}], "
        f"stub_path={stub!r}). Generate stubs with "
        "'spyres extras skeleton <work_dir> --lang rust' (recommended) or "
        "'spyres extras skeleton <work_dir> --lang python', implement the "
        "handler, and remove extras.status (or set status='active') before "
        "running."
    )


def _format_missing_rust_handler_message(
    config_path: pathlib.Path,
    table_name: str,
    handler: str,
) -> str:
    """Format the refusal required by ``rust-extras-loading.md`` Section 5."""
    return (
        f"{config_path} {table_name}: cannot run Rust extras handler "
        f"{handler!r} via 'spyres run' because spyres._rust does not load "
        "external Rust crates dynamically. Build your user extras Cargo crate "
        "('cargo build --release') and execute its runner binary against the "
        f"same config file ({config_path}), or change language = 'python' "
        "only when supplying a Python handler ('pkg.mod:factory')."
    )


def _base_hook_methods(base_cls: type[ExtrasHandler]) -> dict[str, object]:
    """Return public hook methods across ``base_cls`` and its base classes."""
    methods: dict[str, object] = {}
    for cls in reversed(base_cls.__mro__):
        if cls is object:
            continue
        for name, attr in vars(cls).items():
            if not name.startswith("_") and callable(attr):
                methods[name] = attr
    return methods


def _overridden_hook_names(
    handler: ExtrasHandler,
    suite: SuiteName,
) -> list[str]:
    """List public hook names active relative to the suite base class."""
    base_cls = SUITE_BASE_CLASSES[suite]
    return [
        name
        for name in sorted(_base_hook_methods(base_cls))
        if hook_is_active(handler, name)
    ]


def _validate_wired_hooks(
    handler: ExtrasHandler,
    suite: SuiteName,
    *,
    adapter_suite: SuiteName,
    config_path: pathlib.Path,
    table_name: str,
    handler_spec: str,
) -> None:
    """Fail closed when a handler overrides hooks absent from PyO3 adapters."""
    overridden = _overridden_hook_names(handler, suite)
    wired = _WIRED_HOOK_METHODS[adapter_suite]
    unwired = [name for name in overridden if name not in wired]
    if unwired:
        joined = ", ".join(unwired)
        raise RunConfigError(
            f"{config_path} {table_name}: Python handler {handler_spec!r} "
            f"overrides hook(s) not wired in spyres._rust for suite "
            f"{adapter_suite!r}: {joined}."
        )


def _iter_extras_tables(
    config_data: Mapping[str, Any],
    config_path: pathlib.Path,
) -> list[tuple[str, Mapping[str, Any]]]:
    """Collect ``[extras]`` and ``[[stages]][i].extras`` tables in order."""
    tables: list[tuple[str, Mapping[str, Any]]] = []
    top = config_data.get("extras")
    if top is not None:
        if not isinstance(top, Mapping):
            raise RunConfigError(
                f"{config_path} [extras]: must be a TOML table, "
                f"got {type(top).__name__}."
            )
        tables.append(("[extras]", top))

    stages = config_data.get("stages", [])
    if not isinstance(stages, list):
        raise RunConfigError(
            f"{config_path}: [[stages]] must be an array of tables."
        )
    for idx, stage in enumerate(stages):
        if not isinstance(stage, Mapping):
            raise RunConfigError(
                f"{config_path}: [[stages]][{idx}] must be a TOML table."
            )
        st_extras = stage.get("extras")
        if st_extras is None:
            continue
        if not isinstance(st_extras, Mapping):
            raise RunConfigError(
                f"{config_path} [[stages]][{idx}].extras: must be a TOML "
                f"table, got {type(st_extras).__name__}."
            )
        tables.append((f"[[stages]][{idx}].extras", st_extras))
    return tables


def _astero_uses_star_extras(config_data: Mapping[str, Any]) -> bool:
    """Return ``True`` when astero enables direct star check-model mode."""
    star_job = config_data.get("star_job")
    if isinstance(star_job, Mapping) and bool(
        star_job.get("astero_just_call_my_extras_check_model", False)
    ):
        return True
    stages = config_data.get("stages", [])
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, Mapping):
                continue
            st_job = stage.get("star_job")
            if isinstance(st_job, Mapping) and bool(
                st_job.get("astero_just_call_my_extras_check_model", False)
            ):
                return True
    return False


def _extract_run_suite(
    config_data: Mapping[str, Any],
    config_path: pathlib.Path,
) -> str:
    """Read and validate ``[run].suite`` from parsed config data."""
    run_tbl = config_data.get("run")
    if not isinstance(run_tbl, Mapping):
        raise RunConfigError(f"{config_path}: missing required [run] table.")
    raw_suite = run_tbl.get("suite")
    if not isinstance(raw_suite, str) or not raw_suite.strip():
        raise RunConfigError(
            f"{config_path}: [run].suite must be a non-empty string."
        )
    suite = raw_suite.strip().lower()
    if suite not in ALLOWED_SUITES:
        allowed = ", ".join(sorted(ALLOWED_SUITES))
        raise RunConfigError(
            f"{config_path}: invalid [run].suite {raw_suite!r}; "
            f"expected one of {allowed}."
        )
    return suite


def _load_python_handler(
    config_path: pathlib.Path,
    table_name: str,
    handler_spec: str,
    *,
    suite: str,
    allow_star_for_astero: bool,
    search_paths: Sequence[pathlib.Path | str],
) -> LoadedExtras:
    """Load and validate one Python ``pkg.mod:factory`` extras handler."""
    expected_suite: SuiteName | None
    if suite == "rsp":
        expected_suite = "star"
    elif suite == "astero" and allow_star_for_astero:
        expected_suite = None
    else:
        expected_suite = suite  # type: ignore[assignment]
    try:
        handler = load_handler(
            handler_spec,
            expected_suite=expected_suite,
            search_paths=search_paths,
            require_astero_callbacks=not allow_star_for_astero,
        )
    except ExtrasError as exc:
        raise RunConfigError(
            f"{config_path} {table_name}: failed to load Python extras "
            f"handler {handler_spec!r}: {exc}"
        ) from exc

    resolved_suite: SuiteName = (
        "star" if suite == "rsp" else suite  # type: ignore[assignment]
    )
    if suite == "astero" and allow_star_for_astero:
        for cand_suite in _INFER_SUITE_ORDER:
            if isinstance(handler, SUITE_BASE_CLASSES[cand_suite]):
                resolved_suite = cand_suite
                break
        if resolved_suite not in ("astero", "star"):
            raise RunConfigError(
                f"{config_path} {table_name}: handler {handler_spec!r} "
                f"returned suite {resolved_suite!r}; astero with "
                "astero_just_call_my_extras_check_model accepts only "
                "AsteroExtras or StarExtras."
            )

    adapter_suite: SuiteName = resolved_suite
    if (
        suite == "astero"
        and allow_star_for_astero
        and resolved_suite == "astero"
        and not hook_is_active(handler, "set_param")
    ):
        adapter_suite = "star"

    _validate_wired_hooks(
        handler,
        resolved_suite,
        adapter_suite=adapter_suite,
        config_path=config_path,
        table_name=table_name,
        handler_spec=handler_spec,
    )
    return LoadedExtras(
        handler_spec=handler_spec,
        table_name=table_name,
        suite=resolved_suite,
        handler=handler,
    )


def validate_config_extras(
    config_data: Mapping[str, Any],
    config_path: pathlib.Path,
    *,
    search_paths: Sequence[pathlib.Path | str] = (),
) -> LoadedExtras | None:
    """Validate ``[extras]`` and ``[[stages]][i].extras`` before step 1.

    Checks ``unported_fortran_stub`` first across all tables, then refuses
    active Rust handlers absent from ``spyres._rust``, then loads and checks
    any Python ``pkg.mod:factory`` handler.

    Args:
        config_data: Parsed ``spyres-config/1`` TOML document.
        config_path: Config file path used in error diagnostics.
        search_paths: Directories temporarily prepended to ``sys.path`` while
            importing Python handlers.

    Returns:
        :class:`LoadedExtras` for a Python handler, or ``None`` when no custom
        extras are enabled.

    Raises:
        RunConfigError: On stub refusal, missing Rust handler, invalid schema,
            conflicting per-stage handlers, or Python loader failure.
    """
    suite = _extract_run_suite(config_data, config_path)
    tables = _iter_extras_tables(config_data, config_path)
    if not tables:
        return None

    # Gate 1: refuse unmigrated Fortran stubs before language/handler checks.
    for table_name, table in tables:
        raw_status = table.get("status")
        if raw_status is None:
            continue
        if not isinstance(raw_status, str):
            raise RunConfigError(
                f"{config_path} {table_name}: status must be a string, "
                f"got {type(raw_status).__name__}."
            )
        status = raw_status.strip().lower()
        if status not in ALLOWED_EXTRAS_STATUSES:
            allowed = ", ".join(sorted(ALLOWED_EXTRAS_STATUSES))
            raise RunConfigError(
                f"{config_path} {table_name}: invalid status {raw_status!r}; "
                f"expected one of {allowed}."
            )
        if status == "unported_fortran_stub":
            raise RunConfigError(
                _format_unported_stub_message(config_path, table_name, table)
            )

    allow_star_for_astero = suite == "astero" and _astero_uses_star_extras(
        config_data
    )
    active_python: list[tuple[str, str]] = []
    for table_name, table in tables:
        raw_lang = table.get("language", "none")
        if not isinstance(raw_lang, str):
            raise RunConfigError(
                f"{config_path} {table_name}: language must be a string, "
                f"got {type(raw_lang).__name__}."
            )
        lang = raw_lang.strip().lower()
        if lang not in ALLOWED_EXTRAS_LANGUAGES:
            allowed = ", ".join(sorted(ALLOWED_EXTRAS_LANGUAGES))
            raise RunConfigError(
                f"{config_path} {table_name}: invalid language {raw_lang!r}; "
                f"expected one of {allowed}."
            )
        raw_handler = table.get("handler")
        handler_spec = ""
        if raw_handler is not None:
            if not isinstance(raw_handler, str):
                raise RunConfigError(
                    f"{config_path} {table_name}: handler must be a string, "
                    f"got {type(raw_handler).__name__}."
                )
            handler_spec = raw_handler.strip()

        if lang == "none":
            if handler_spec:
                raise RunConfigError(
                    f"{config_path} {table_name}: handler {handler_spec!r} "
                    "requires language = 'python' or 'rust', not 'none'."
                )
            continue

        # Gate 2: spyres._rust cannot dynamically load external Rust crates.
        if lang == "rust":
            label = handler_spec or "<unspecified>"
            raise RunConfigError(
                _format_missing_rust_handler_message(
                    config_path, table_name, label
                )
            )

        # Gate 3: Python handler specification required.
        if not handler_spec:
            raise RunConfigError(
                f"{config_path} {table_name}: language = 'python' requires a "
                "non-empty handler = 'pkg.mod:factory'."
            )
        active_python.append((table_name, handler_spec))

    if not active_python:
        return None

    distinct_specs = list(dict.fromkeys(spec for _, spec in active_python))
    if len(distinct_specs) > 1:
        details = ", ".join(f"{tbl}={spec!r}" for tbl, spec in active_python)
        raise RunConfigError(
            f"{config_path}: conflicting active Python extras handlers across "
            f"tables ({details}); supply a single shared handler per run."
        )

    first_table, first_spec = active_python[0]
    return _load_python_handler(
        config_path,
        first_table,
        first_spec,
        suite=suite,
        allow_star_for_astero=allow_star_for_astero,
        search_paths=search_paths,
    )


def _extract_policy_settings(
    config_data: Mapping[str, Any],
    config_path: pathlib.Path,
) -> dict[str, Any]:
    """Validate and extract ``[policy]`` fields from parsed config TOML."""
    raw_policy = config_data.get("policy", {})
    if not isinstance(raw_policy, Mapping):
        raise RunConfigError(
            f"{config_path}: [policy] must be a TOML table, "
            f"got {type(raw_policy).__name__}."
        )
    allowed_keys = {
        "mode",
        "quiet_warnings",
        "verbose_notes",
        "strict_notes",
        "provenance_include_defaults",
        "acknowledge",
    }
    unknown = sorted(set(raw_policy.keys()) - allowed_keys)
    if unknown:
        raise RunConfigError(
            f"{config_path}: unknown [policy] key(s): {', '.join(unknown)}."
        )
    raw_mode = raw_policy.get("mode", "warn")
    if not isinstance(raw_mode, str):
        raise RunConfigError(f"{config_path}: [policy].mode must be a string.")
    mode = raw_mode.strip().lower()
    if mode not in policy.VALID_POLICY_MODES:
        allowed = ", ".join(sorted(policy.VALID_POLICY_MODES))
        raise RunConfigError(
            f"{config_path}: invalid [policy].mode {raw_mode!r}; "
            f"expected one of {allowed}."
        )
    for bkey in (
        "quiet_warnings",
        "verbose_notes",
        "strict_notes",
        "provenance_include_defaults",
    ):
        if bkey in raw_policy and not isinstance(raw_policy[bkey], bool):
            raise RunConfigError(
                f"{config_path}: [policy].{bkey} must be a boolean."
            )
    raw_acks = raw_policy.get("acknowledge", [])
    if not isinstance(raw_acks, list) or not all(
        isinstance(item, str) for item in raw_acks
    ):
        raise RunConfigError(
            f"{config_path}: [policy].acknowledge must be a list of strings."
        )
    try:
        acks = tuple(conflict_rules.validate_acknowledgements(raw_acks))
    except conflict_rules.AcknowledgementValidationError as exc:
        raise RunConfigError(f"{config_path}: {exc}") from exc
    return {
        "mode": mode,
        "quiet_warnings": bool(raw_policy.get("quiet_warnings", False)),
        "verbose_notes": bool(raw_policy.get("verbose_notes", False)),
        "strict_notes": bool(raw_policy.get("strict_notes", False)),
        "provenance_include_defaults": bool(
            raw_policy.get("provenance_include_defaults", False)
        ),
        "acknowledge": acks,
    }


def _finding_dict_to_warning(item: Mapping[str, Any]) -> ConflictWarning:
    """Convert one ``run_record.json`` finding dict into a warning object."""
    raw_sources = item.get("sources", [])
    sources: list[SourceLocation] = []
    if isinstance(raw_sources, list):
        for src in raw_sources:
            if not isinstance(src, Mapping):
                continue
            raw_chain = src.get("include_chain", [])
            chain = (
                tuple(str(c) for c in raw_chain)
                if isinstance(raw_chain, list)
                else ()
            )
            line_val = src.get("line")
            line = line_val if isinstance(line_val, int) else None
            sources.append(
                SourceLocation(
                    file=str(src.get("file", "")),
                    line=line,
                    namelist=str(src.get("namelist", "")),
                    include_chain=chain,
                )
            )
    raw_details = item.get("details", {})
    details = dict(raw_details) if isinstance(raw_details, Mapping) else {}
    return ConflictWarning(
        warning_id=str(item.get("id", "")),
        rule=str(item.get("rule", "")),
        subject=str(item.get("subject", "")),
        warning_class=str(item.get("class", "runtime_write")),
        severity=str(item.get("severity", "warn")),
        stage_id=str(item.get("stage", "")),
        message=str(item.get("message", "")),
        sources=tuple(sources),
        details=details,
    )


def apply_run_policy(
    run_record: dict[str, Any],
    config_policy: Mapping[str, Any],
    *,
    strict_config: bool = False,
    strict_notes: bool = False,
    quiet_warnings: bool = False,
    verbose_notes: bool = False,
    acknowledge: Sequence[str] = (),
    config_path: str | None = None,
    stderr: TextIO | None = None,
) -> tuple[dict[str, Any], int]:
    """Evaluate ``[policy]`` over a ``spyres-run-record/1`` dict.

    Reuses :func:`spyres.migrate.policy.evaluate_resolution_policy` so
    acknowledgement matching, wildcard rejection, and ``CFG-POLICY-001``
    stale-acknowledgement warnings stay identical to ``spyres map resolve``.

    Args:
        run_record: Mutable ``spyres-run-record/1`` payload dict.
        config_policy: Validated ``[policy]`` settings from ``spyres.toml``.
        strict_config: CLI ``--strict-config`` override.
        strict_notes: CLI ``--strict-notes`` override.
        quiet_warnings: CLI ``--quiet-warnings`` override (stderr only).
        verbose_notes: CLI ``--verbose-notes`` override (stderr notes).
        acknowledge: CLI ``--acknowledge`` entries merged with config list.
        config_path: Optional label for ``policy.config_path`` and stale acks.
        stderr: Optional stream for warning summaries (defaults to
            ``sys.stderr``).

    Returns:
        Tuple ``(updated_record, exit_code)``.

    Raises:
        RunConfigError: If any CLI acknowledgement entry is invalid.
    """
    stream = sys.stderr if stderr is None else stderr
    try:
        cli_acks = conflict_rules.validate_acknowledgements(acknowledge)
    except conflict_rules.AcknowledgementValidationError as exc:
        raise RunConfigError(str(exc)) from exc

    merged_acks = list(
        dict.fromkeys([*config_policy.get("acknowledge", ()), *cli_acks])
    )
    eff_strict = strict_config or (
        config_policy.get("mode", "warn") == "strict"
    )
    eff_strict_notes = strict_notes or bool(
        config_policy.get("strict_notes", False)
    )
    eff_quiet = quiet_warnings or bool(
        config_policy.get("quiet_warnings", False)
    )
    eff_verbose_notes = verbose_notes or bool(
        config_policy.get("verbose_notes", False)
    )

    raw_findings = run_record.get("triggered_warnings", [])
    warnings = [
        _finding_dict_to_warning(item)
        for item in raw_findings
        if isinstance(item, Mapping)
    ]
    raw_errors = run_record.get("errors", [])
    errors = [item for item in raw_errors if isinstance(item, Mapping)]
    policy_src = (
        SourceLocation(file=config_path, line=None, namelist="policy")
        if config_path is not None
        else None
    )
    evaluation = policy.evaluate_resolution_policy(
        warnings,
        strict_config=eff_strict,
        strict_notes=eff_strict_notes,
        acknowledged=merged_acks,
        policy_source=policy_src,
        config_path=config_path,
        errors=errors,
    )

    updated = dict(run_record)
    updated["policy"] = {
        "mode": evaluation.mode,
        "strict_config": evaluation.strict_config,
        "strict_notes": evaluation.strict_notes,
        "acknowledged_ids": list(evaluation.acknowledged_ids),
        "config_path": evaluation.config_path,
    }
    updated["triggered_warnings"] = [
        dict(item) for item in evaluation.triggered_warnings
    ]
    updated["warnings_emitted"] = [
        dict(item) for item in evaluation.warnings_emitted
    ]
    updated["warnings_acknowledged"] = [
        dict(item) for item in evaluation.warnings_acknowledged
    ]
    updated["stale_acknowledgements"] = list(evaluation.stale_acknowledgements)
    updated["internal_write_notes"] = [
        dict(item) for item in evaluation.internal_write_notes
    ]
    updated["runtime_overrides"] = [
        dict(item) for item in evaluation.runtime_overrides
    ]

    if not eff_quiet:
        _emit_warning_summary(
            evaluation,
            verbose_notes=eff_verbose_notes,
            stream=stream,
        )
    return updated, evaluation.exit_code


def _emit_warning_summary(
    evaluation: policy.PolicyEvaluation,
    *,
    verbose_notes: bool,
    stream: TextIO,
) -> None:
    """Print a concise grouped warning summary on ``stream``."""
    non_notes = [
        item
        for item in evaluation.warnings_emitted
        if item.get("severity") != "note"
    ]
    if non_notes:
        counts = Counter(
            str(item.get("rule", "CFG-UNKNOWN")) for item in non_notes
        )
        print(
            f"spyres run: {len(non_notes)} unacknowledged warning(s):",
            file=stream,
        )
        for rule, count in sorted(counts.items()):
            sample = next(
                str(item.get("message", ""))
                for item in non_notes
                if str(item.get("rule", "CFG-UNKNOWN")) == rule
            )
            print(f"  {rule} (x{count}): {sample}", file=stream)
    if verbose_notes and evaluation.internal_write_notes:
        print(
            f"spyres run: {len(evaluation.internal_write_notes)} "
            "internal-write note(s) (CFG-RTW-003):",
            file=stream,
        )
        for note in evaluation.internal_write_notes:
            print(
                f"  {note.get('id', 'CFG-RTW-003')}: {note.get('message', '')}",
                file=stream,
            )


def _resolve_target(
    target: pathlib.Path,
    *,
    out_dir: pathlib.Path | None,
    mesa_dir: pathlib.Path | None,
    keep_pgstar: bool,
    suite: str | None,
    skip_optional: bool,
    temp_dir: pathlib.Path | None,
) -> ResolvedTarget:
    """Resolve a ``spyres.toml`` path or raw MESA ``26.4.1`` directory."""
    resolved = target.expanduser().resolve()
    if resolved.is_file():
        return ResolvedTarget(
            config_path=resolved,
            inputs_base_dir=resolved.parent,
            output_dir=(
                out_dir.expanduser().resolve()
                if out_dir is not None
                else resolved.parent
            ),
            converted=False,
        )
    if not resolved.is_dir():
        raise RunConfigError(f"target not found: {resolved}")

    cfg_file = resolved / "spyres.toml"
    if cfg_file.is_file():
        return ResolvedTarget(
            config_path=cfg_file,
            inputs_base_dir=resolved,
            output_dir=(
                out_dir.expanduser().resolve()
                if out_dir is not None
                else resolved
            ),
            converted=False,
        )

    try:
        conv = convert.convert_case(
            resolved,
            mesa_dir=mesa_dir,
            keep_pgstar=keep_pgstar,
            suite=suite,
            skip_optional=skip_optional,
        )
    except (
        convert.ConversionConfigError,
        ValueError,
        OSError,
    ) as exc:
        raise RunConfigError(f"failed to convert {resolved}: {exc}") from exc

    if conv.extras_refusals:
        raise RunConfigError(
            str(convert.UnportedFortranExtrasError(conv.extras_refusals))
        )

    effective_out = (
        out_dir.expanduser().resolve() if out_dir is not None else resolved
    )
    cfg_dir = effective_out if out_dir is not None else temp_dir
    if cfg_dir is None:
        raise RunConfigError("temporary directory required for auto-conversion")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out_cfg = cfg_dir / "spyres.toml"
    out_prov = cfg_dir / "spyres.provenance.toml"
    out_cfg.write_text(conv.config_toml, encoding="utf-8", newline="\n")
    out_prov.write_text(conv.provenance_toml, encoding="utf-8", newline="\n")
    return ResolvedTarget(
        config_path=out_cfg,
        inputs_base_dir=resolved,
        output_dir=effective_out,
        converted=True,
    )


def _resolve_numerics_mode(
    config_data: Mapping[str, Any],
    config_path: pathlib.Path,
    cli_mode: str | None,
) -> str:
    """Resolve effective numerics mode from CLI override or ``[run]``."""
    if cli_mode is not None:
        mode = cli_mode.strip().lower()
    else:
        run_tbl = config_data.get("run", {})
        raw = (
            run_tbl.get("arithmetic", "strict")
            if isinstance(run_tbl, Mapping)
            else "strict"
        )
        if not isinstance(raw, str):
            raise RunConfigError(
                f"{config_path}: [run].arithmetic must be a string."
            )
        mode = raw.strip().lower()
    if mode not in ALLOWED_NUMERICS:
        allowed = ", ".join(sorted(ALLOWED_NUMERICS))
        raise RunConfigError(
            f"{config_path}: invalid numerics mode {mode!r}; "
            f"expected one of {allowed}."
        )
    return mode


def _resolve_threads(
    config_data: Mapping[str, Any],
    config_path: pathlib.Path,
    cli_threads: int | None,
) -> int | None:
    """Resolve optional worker thread cap from CLI override or ``[run]``."""
    raw: object = cli_threads
    if raw is None:
        run_tbl = config_data.get("run", {})
        if isinstance(run_tbl, Mapping):
            raw = run_tbl.get("threads")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise RunConfigError(
            f"{config_path}: threads must be an integer >= 1, got {raw!r}."
        )
    return raw


def _import_rust_module() -> Any:
    """Import ``spyres._rust``, raising a clear error if unavailable."""
    try:
        return importlib.import_module("spyres._rust")
    except ImportError as exc:
        raise RunConfigError(
            f"compiled extension 'spyres._rust' is not available: {exc}"
        ) from exc


def _extract_photo_directory(
    config_data: Mapping[str, Any],
    run_suite: str,
) -> str:
    """Return configured ``photo_directory`` from a ``spyres-config/1`` doc."""
    if run_suite == "binary":
        tbl = config_data.get("binary_controls")
        if isinstance(tbl, Mapping):
            val = tbl.get("photo_directory")
            if isinstance(val, str) and val.strip():
                return val.strip()
        return "photos"
    tbl = config_data.get("controls")
    if isinstance(tbl, Mapping):
        val = tbl.get("photo_directory")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "photos"


def run_config(
    target: pathlib.Path | str,
    *,
    out_dir: pathlib.Path | str | None = None,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = True,
    write_profiles: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    keep_pgstar: bool = False,
    suite: str | None = None,
    mesa_dir: pathlib.Path | str | None = None,
    extras_paths: Sequence[pathlib.Path | str] = (),
    threads: int | None = None,
    restart: pathlib.Path | str | None = None,
    restart_stage: str | None = None,
    strict_config: bool = False,
    strict_notes: bool = False,
    quiet_warnings: bool = False,
    verbose_notes: bool = False,
    acknowledge: Sequence[str] = (),
    stderr: TextIO | None = None,
) -> tuple[dict[str, Any], int]:
    """Execute a ``spyres-config/1`` file or raw MESA ``26.4.1`` work dir.

    Args:
        target: Path to a ``spyres.toml`` file, a directory containing
            ``spyres.toml``, or a raw MESA ``26.4.1`` work directory.
        out_dir: Optional output root directory for ``LOGS/``, photos, saved
            ``.mod`` files, and ``run_record.json``.
        max_steps: Optional per-stage step cap (or total binary step cap).
        skip_optional: Skip optional stages marked ``optional = true``.
        respect_intervals: Honor ``history_interval`` (``False`` forces ``1``).
        write_profiles: Honor ``write_profiles_flag`` (``False`` disables).
        numerics_mode: Optional ``"strict"`` or ``"fast"`` override.
        allow_unsupported_controls: Allow unimplemented upstream MESA keys.
        keep_pgstar: Retain ``[pgstar]`` / ``[pgbinary]`` when auto-converting.
        suite: Optional suite override when auto-converting a raw directory.
        mesa_dir: Optional MESA ``26.4.1`` root when auto-converting.
        extras_paths: Extra module search paths for Python ``pkg.mod:factory``.
        threads: Optional worker thread count override (``RAYON_NUM_THREADS``).
        restart: Optional ``./re`` photo path/name (``""`` picks the latest
            photo in ``photo_directory``, or ``restart_photo`` / ``.restart``).
        restart_stage: Optional explicit stage name or 1-based index for
            multi-stage ``star`` restarts.
        strict_config: Fail with exit code ``1`` on unacknowledged ``warn``.
        strict_notes: Fail with exit code ``1`` on unacknowledged ``note``.
        quiet_warnings: Suppress the stderr warning summary (record unchanged).
        verbose_notes: Print ``CFG-RTW-003`` internal-write notes to stderr.
        acknowledge: Exact ``<rule>`` or ``<rule>:<subject>`` entries.
        stderr: Optional stream for warning summaries.

    Returns:
        Tuple ``(report_dict, exit_code)``.

    Raises:
        RunConfigError: On target, conversion, extras, policy, or engine error.
    """
    out_path = pathlib.Path(out_dir) if out_dir is not None else None
    mesa_path = pathlib.Path(mesa_dir) if mesa_dir is not None else None
    target_path = pathlib.Path(target)
    if max_steps is not None and max_steps < 1:
        raise RunConfigError(f"max_steps must be >= 1, got {max_steps}.")
    if restart_stage is not None and restart is None:
        raise RunConfigError("--restart-stage requires --restart.")

    need_temp = (
        out_path is None
        and target_path.expanduser().resolve().is_dir()
        and not (target_path.expanduser().resolve() / "spyres.toml").is_file()
    )
    ctx: Any = (
        tempfile.TemporaryDirectory(prefix="spyres_run_")
        if need_temp
        else nullcontext(None)
    )
    with ctx as tmp_raw:
        tmp_dir = pathlib.Path(tmp_raw) if tmp_raw is not None else None
        resolved = _resolve_target(
            target_path,
            out_dir=out_path,
            mesa_dir=mesa_path,
            keep_pgstar=keep_pgstar,
            suite=suite,
            skip_optional=skip_optional,
            temp_dir=tmp_dir,
        )
        config_data = _read_config_toml(resolved.config_path)
        run_suite = _extract_run_suite(config_data, resolved.config_path)
        cfg_policy = _extract_policy_settings(config_data, resolved.config_path)
        eff_mode = _resolve_numerics_mode(
            config_data, resolved.config_path, numerics_mode
        )
        eff_threads = _resolve_threads(
            config_data, resolved.config_path, threads
        )
        search_paths: list[pathlib.Path | str] = [
            *extras_paths,
            resolved.config_path.parent,
            resolved.inputs_base_dir,
        ]
        loaded_extras = validate_config_extras(
            config_data,
            resolved.config_path,
            search_paths=search_paths,
        )

        if eff_threads is not None:
            os.environ["RAYON_NUM_THREADS"] = str(eff_threads)

        resolved.output_dir.mkdir(parents=True, exist_ok=True)
        resolved_restart_photo: pathlib.Path | None = None
        if restart is not None:
            if run_suite not in ("star", "rsp", "binary"):
                raise RunConfigError(
                    f"--restart is not supported for suite {run_suite!r}."
                )
            if restart_stage is not None and run_suite not in ("star", "rsp"):
                raise RunConfigError(
                    "--restart-stage is only supported for 'star' and 'rsp' "
                    "runs."
                )
            photo_dir_name = _extract_photo_directory(config_data, run_suite)
            try:
                resolved_restart_photo = resolve_restart_photo(
                    run_suite,
                    str(restart),
                    output_dir=resolved.output_dir,
                    inputs_base_dir=resolved.inputs_base_dir,
                    photo_directory=photo_dir_name,
                )
            except (FileNotFoundError, ValueError) as exc:
                raise RunConfigError(str(exc)) from exc
        rust = _import_rust_module()
        extras_obj = (
            loaded_extras.handler if loaded_extras is not None else None
        )
        restart_photo_arg = (
            str(resolved_restart_photo)
            if resolved_restart_photo is not None
            else None
        )
        try:
            if run_suite in ("star", "rsp"):
                raw_report = rust.run_star_config(
                    str(resolved.config_path),
                    str(resolved.output_dir),
                    max_steps_per_stage=max_steps,
                    skip_optional=skip_optional,
                    respect_intervals=respect_intervals,
                    write_profiles=write_profiles,
                    numerics_mode=eff_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    inputs_base_dir=str(resolved.inputs_base_dir),
                    restart_photo=restart_photo_arg,
                    restart_stage=restart_stage,
                    extras=extras_obj,
                )
            elif run_suite == "binary":
                raw_report = rust.run_binary_config(
                    str(resolved.config_path),
                    str(resolved.output_dir),
                    max_steps=max_steps,
                    respect_intervals=respect_intervals,
                    numerics_mode=eff_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    inputs_base_dir=str(resolved.inputs_base_dir),
                    restart_photo=restart_photo_arg,
                    extras=extras_obj,
                )
            else:
                # Stock astero/work defines set_param and set_constraint_value
                # in astero/work/src/run_star_extras.f90:58-182 (#2088).
                astero_extras = (
                    DefaultAsteroWorkExtras()
                    if extras_obj is None
                    else extras_obj
                )
                raw_report = rust.run_astero_config(
                    str(resolved.config_path),
                    str(resolved.output_dir),
                    max_steps_per_stage=max_steps,
                    skip_optional=skip_optional,
                    respect_intervals=respect_intervals,
                    write_profiles=write_profiles,
                    numerics_mode=eff_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    inputs_base_dir=str(resolved.inputs_base_dir),
                    extras=astero_extras,
                )
        except Exception as exc:
            raise RunConfigError(str(exc)) from exc

        report = dict(raw_report)
        report["suite"] = run_suite
        report["config_path"] = str(resolved.config_path)
        report["output_dir"] = str(resolved.output_dir)
        report["converted"] = resolved.converted
        report["numerics_mode"] = eff_mode
        if resolved_restart_photo is not None:
            report["restart_photo"] = str(resolved_restart_photo)
        if restart_stage is not None:
            report["restart_stage"] = restart_stage

        raw_record_json = report.pop("run_record_json", None)
        record_path_str = report.get("run_record_path")
        policy_exit = 0
        if isinstance(raw_record_json, str):
            run_record = json.loads(raw_record_json)
            updated_record, policy_exit = apply_run_policy(
                run_record,
                cfg_policy,
                strict_config=strict_config,
                strict_notes=strict_notes,
                quiet_warnings=quiet_warnings,
                verbose_notes=verbose_notes,
                acknowledge=acknowledge,
                config_path=str(resolved.config_path),
                stderr=stderr,
            )
            updated_record["extras"] = (
                {
                    "language": "python",
                    "handler": loaded_extras.handler_spec,
                }
                if loaded_extras is not None
                else {"language": "none", "handler": None}
            )
            if isinstance(record_path_str, str) and record_path_str:
                policy.write_run_record(
                    updated_record, pathlib.Path(record_path_str)
                )
            report["policy_mode"] = updated_record["policy"]["mode"]
            report["warning_count"] = len(updated_record["warnings_emitted"])
            report["stale_acknowledgements"] = updated_record[
                "stale_acknowledgements"
            ]

        term = str(report.get("termination_code", ""))
        capped_ok = max_steps is not None and term in (
            "max_steps_cap",
            "MaxStepsCap",
        )
        exit_code = 0 if (bool(report.get("passed", False)) or capped_ok) else 1
        if policy_exit != 0:
            exit_code = policy_exit
        return report, exit_code


def _build_parser() -> argparse.ArgumentParser:
    """Build the ``spyres run`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="spyres run",
        description=(
            "Run a spyres-config/1 TOML file or raw MESA 26.4.1 work directory "
            "natively with provenance tracking."
        ),
    )
    parser.add_argument(
        "target",
        type=pathlib.Path,
        help=(
            "Path to a spyres.toml file, a directory containing spyres.toml, "
            "or a raw MESA 26.4.1 work directory."
        ),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help=(
            "Output directory for LOGS/, photos, saved .mod files, and "
            "run_record.json (defaults to the target directory)."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional per-stage step cap (or total binary step cap).",
    )
    parser.add_argument(
        "--skip-optional",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip stages marked optional = true (default: enabled).",
    )
    parser.add_argument(
        "--respect-intervals",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Honor history_interval (default: enabled; false forces 1).",
    )
    parser.add_argument(
        "--write-profiles",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Honor write_profiles_flag (default: enabled).",
    )
    parser.add_argument(
        "--numerics-mode",
        choices=sorted(ALLOWED_NUMERICS),
        default=None,
        help="Override [run].arithmetic ('strict' or 'fast').",
    )
    parser.add_argument(
        "--allow-unsupported-controls",
        action="store_true",
        help="Allow upstream MESA controls not yet implemented in SPYRES.",
    )
    parser.add_argument(
        "--keep-pgstar",
        action="store_true",
        help="Retain PGSTAR/PGBINARY tables when auto-converting a work dir.",
    )
    parser.add_argument(
        "--suite",
        choices=sorted(ALLOWED_SUITES),
        default=None,
        help="Override detected [run].suite when auto-converting a work dir.",
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Optional MESA 26.4.1 installation root for auto-conversion.",
    )
    parser.add_argument(
        "--extras-path",
        action="append",
        default=[],
        help=(
            "Additional import directory for Python pkg.mod:factory handlers "
            "(repeatable)."
        ),
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override [run].threads via RAYON_NUM_THREADS.",
    )
    parser.add_argument(
        "--restart",
        nargs="?",
        const="",
        default=None,
        metavar="PHOTO",
        help=(
            "Continue from a saved photo (MESA ./re semantics). Omit PHOTO "
            "to select the latest photo in photo_directory (or restart_photo "
            "/ .restart)."
        ),
    )
    parser.add_argument(
        "--restart-stage",
        default=None,
        metavar="STAGE",
        help=(
            "With --restart on a multi-stage star config: stage name or "
            "1-based index to resume."
        ),
    )
    parser.add_argument(
        "--strict-config",
        action="store_true",
        help="Exit 1 on any unacknowledged warn-severity finding.",
    )
    parser.add_argument(
        "--strict-notes",
        action="store_true",
        help="Exit 1 on unacknowledged CFG-RTW-003 note findings.",
    )
    parser.add_argument(
        "--quiet-warnings",
        action="store_true",
        help="Suppress stderr warning banner (run_record.json keeps all).",
    )
    parser.add_argument(
        "--verbose-notes",
        action="store_true",
        help="Print CFG-RTW-003 internal-write notes to stderr.",
    )
    parser.add_argument(
        "--acknowledge",
        action="append",
        default=[],
        help="Acknowledge <rule> or <rule>:<subject> (repeatable).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the execution report dict as JSON on stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``spyres run``.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit status (``0`` on success, ``1`` on failure).
    """
    parser = _build_parser()
    ns = parser.parse_args(argv)
    try:
        report, exit_code = run_config(
            ns.target,
            out_dir=ns.out,
            max_steps=ns.max_steps,
            skip_optional=bool(ns.skip_optional),
            respect_intervals=bool(ns.respect_intervals),
            write_profiles=bool(ns.write_profiles),
            numerics_mode=ns.numerics_mode,
            allow_unsupported_controls=bool(ns.allow_unsupported_controls),
            keep_pgstar=bool(ns.keep_pgstar),
            suite=ns.suite,
            mesa_dir=ns.mesa_dir,
            extras_paths=ns.extras_path,
            threads=ns.threads,
            restart=ns.restart,
            restart_stage=ns.restart_stage,
            strict_config=bool(ns.strict_config),
            strict_notes=bool(ns.strict_notes),
            quiet_warnings=bool(ns.quiet_warnings),
            verbose_notes=bool(ns.verbose_notes),
            acknowledge=ns.acknowledge,
        )
    except RunConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if ns.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        steps = report.get("total_steps", 0)
        term = report.get("termination_code", "unknown")
        rec_path = report.get("run_record_path")
        print(
            f"spyres run ({report.get('suite')}): "
            f"steps={steps}, termination={term}, "
            f"passed={report.get('passed')}, "
            f"output={report.get('output_dir')}"
        )
        if report.get("restart_photo"):
            print(f"restarted from: {report['restart_photo']}")
        if rec_path:
            print(f"run record: {rec_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
