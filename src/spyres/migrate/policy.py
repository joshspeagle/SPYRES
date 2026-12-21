# SPDX-License-Identifier: GPL-3.0-or-later
"""Settings-contract policy enforcement and run-record builder (#1816).

Layers on top of ``spyres.migrate.conflict_rules`` without duplicating
acknowledgement parsing or matching rules:

- Default (``warn``) mode records warnings and exits ``0`` unless an
  ``error``-severity finding or resolution error occurred.
- ``--strict-config`` (or ``[policy] mode = "strict"``) exits ``1`` on any
  unacknowledged ``warn`` finding (including stale-acknowledgement
  ``CFG-POLICY-001`` entries); ``note`` findings remain non-blocking unless
  ``--strict-notes`` (or ``strict_notes = true``) is enabled.
- ``error``-severity findings are never silenced by ``acknowledge``.
- Acknowledged findings remain disclosed in the ``spyres-run-record/1`` JSON
  under ``warnings_acknowledged`` and ``triggered_warnings``.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from spyres.migrate import conflict_rules

if TYPE_CHECKING:
    from spyres.migrate.conflict_rules import ConflictRuleTable
    from spyres.migrate.resolver import (
        ConflictWarning,
        ResolutionResult,
        SourceLocation,
    )

RUN_RECORD_SCHEMA = "spyres-run-record/1"
VALID_POLICY_MODES: frozenset[str] = frozenset({"warn", "strict"})
_ALLOWED_POLICY_KEYS: frozenset[str] = frozenset(
    {
        "mode",
        "acknowledge",
        "quiet_warnings",
        "verbose_notes",
        "strict_notes",
        "provenance_include_defaults",
    }
)


class PolicyConfigError(ValueError):
    """Raised when a policy TOML file is missing or violates schema."""


@dataclass(frozen=True)
class PolicyConfig:
    """Validated ``[policy]`` settings loaded from ``spyres.toml``."""

    mode: str = "warn"
    acknowledge: tuple[str, ...] = ()
    strict_notes: bool = False
    quiet_warnings: bool = False
    provenance_include_defaults: bool = False
    config_path: str | None = None
    policy_source: SourceLocation | None = None


@dataclass(frozen=True)
class PolicyEvaluation:
    """Outcome of applying policy mode and acknowledgements to findings."""

    mode: str
    strict_config: bool
    strict_notes: bool
    acknowledged_ids: tuple[str, ...]
    triggered_warnings: tuple[dict[str, Any], ...]
    warnings_emitted: tuple[dict[str, Any], ...]
    warnings_acknowledged: tuple[dict[str, Any], ...]
    stale_acknowledgements: tuple[str, ...]
    policy_warnings: tuple[ConflictWarning, ...]
    internal_write_notes: tuple[dict[str, Any], ...]
    runtime_overrides: tuple[dict[str, Any], ...]
    blocking_warnings: tuple[dict[str, Any], ...]
    error_warnings: tuple[dict[str, Any], ...]
    exit_code: int
    config_path: str | None = None


def _parse_bool_option(
    policy_tbl: Mapping[str, Any], key: str, config_path: Path
) -> bool:
    if key not in policy_tbl:
        return False
    raw = policy_tbl[key]
    if not isinstance(raw, bool):
        raise PolicyConfigError(
            f"{config_path}: [policy].{key} must be a boolean, "
            f"got {type(raw).__name__}."
        )
    return raw


def load_policy_config(
    config_path: Path,
    *,
    base_dir: Path | None = None,
) -> PolicyConfig:
    """Load and validate ``[policy]`` from a ``spyres-config/1`` TOML file.

    Reuses :func:`spyres.migrate.conflict_rules.load_spyres_config` for
    acknowledgement validation and source-location tracking.

    Args:
        config_path: Path to the ``spyres.toml`` file.
        base_dir: Optional root used to format relative source labels.

    Returns:
        Validated :class:`PolicyConfig`.

    Raises:
        PolicyConfigError: If the file is missing, unreadable, invalid TOML,
            contains an unknown policy mode/key, or uses invalid field types.
        AcknowledgementValidationError: If an ``acknowledge`` pattern is
            wildcarded or malformed.
    """
    from spyres.migrate.resolver import SourceLocation

    target = Path(config_path)
    if not target.is_file():
        raise PolicyConfigError(f"Policy config file not found: {target}")
    try:
        raw_text = target.read_text(encoding="utf-8")
        data = tomllib.loads(raw_text)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PolicyConfigError(
            f"Failed to parse policy config {target}: {exc}"
        ) from exc

    policy_raw = data.get("policy", {})
    if not isinstance(policy_raw, Mapping):
        raise PolicyConfigError(
            f"{target}: [policy] must be a TOML table, "
            f"got {type(policy_raw).__name__}."
        )

    unknown_keys = sorted(set(policy_raw.keys()) - _ALLOWED_POLICY_KEYS)
    if unknown_keys:
        joined = ", ".join(unknown_keys)
        raise PolicyConfigError(f"{target}: unknown [policy] key(s): {joined}.")

    raw_mode = policy_raw.get("mode", "warn")
    if not isinstance(raw_mode, str):
        raise PolicyConfigError(
            f"{target}: [policy].mode must be a string, "
            f"got {type(raw_mode).__name__}."
        )
    mode = raw_mode.strip().lower()
    if mode not in VALID_POLICY_MODES:
        allowed = ", ".join(sorted(VALID_POLICY_MODES))
        raise PolicyConfigError(
            f"{target}: invalid [policy].mode {raw_mode!r}; expected {allowed}."
        )

    raw_acks = policy_raw.get("acknowledge", [])
    if not isinstance(raw_acks, list) or not all(
        isinstance(item, str) for item in raw_acks
    ):
        raise PolicyConfigError(
            f"{target}: [policy].acknowledge must be a list of strings."
        )

    strict_notes = _parse_bool_option(policy_raw, "strict_notes", target)
    quiet_warnings = _parse_bool_option(policy_raw, "quiet_warnings", target)
    include_defaults = _parse_bool_option(
        policy_raw, "provenance_include_defaults", target
    )

    spec = conflict_rules.load_spyres_config(target, base_dir=base_dir)
    if spec is None:
        raise PolicyConfigError(f"Policy config file not found: {target}")

    policy_src = SourceLocation(
        file=spec.rel_path,
        line=spec.acknowledge_line,
        namelist="policy",
    )
    return PolicyConfig(
        mode=mode,
        acknowledge=spec.acknowledge,
        strict_notes=strict_notes,
        quiet_warnings=quiet_warnings,
        provenance_include_defaults=include_defaults,
        config_path=spec.rel_path,
        policy_source=policy_src,
    )


def evaluate_resolution_policy(
    warnings: Sequence[ConflictWarning],
    *,
    strict_config: bool = False,
    strict_notes: bool = False,
    acknowledged: Sequence[str] = (),
    policy_source: SourceLocation | None = None,
    config_path: str | None = None,
    errors: Sequence[Mapping[str, Any]] = (),
    rules: ConflictRuleTable | None = None,
) -> PolicyEvaluation:
    """Apply policy mode and acknowledgements to resolved findings.

    Delegates non-error matching and stale-acknowledgement generation to
    :func:`spyres.migrate.conflict_rules.evaluate_policy` while ensuring
    ``error``-severity findings can never be silenced by ``acknowledge``.

    Args:
        warnings: All resolved warnings (any severity).
        strict_config: Fail with exit code ``1`` on unacknowledged ``warn``.
        strict_notes: Fail with exit code ``1`` on unacknowledged ``note``
            findings (e.g., ``CFG-RTW-003``).
        acknowledged: Exact rule code or ``<rule_code>:<subject>`` entries.
        policy_source: Optional source location attached to stale-ack warnings.
        config_path: Optional label for the active policy TOML file.
        errors: Fatal resolution errors emitted prior to policy evaluation.
        rules: Optional preloaded conflict rule table.

    Returns:
        Structured :class:`PolicyEvaluation` containing exit code and
        full-disclosure warning buckets.
    """
    ack_list = sorted(
        dict.fromkeys(conflict_rules.validate_acknowledgements(acknowledged))
    )
    error_objs = [w for w in warnings if w.severity == "error"]
    non_error_objs = [w for w in warnings if w.severity != "error"]

    _emitted_non_err, acked_list, stale_list, policy_warns = (
        conflict_rules.evaluate_policy(
            non_error_objs,
            acknowledged=ack_list,
            policy_source=policy_source,
            rules=rules,
        )
    )

    error_dicts: list[dict[str, Any]] = []
    for ew in error_objs:
        entry = ew.to_dict()
        entry["acknowledged"] = False
        error_dicts.append(entry)

    # Preserve original warning order in warnings_emitted, then append
    # stale-acknowledgement CFG-POLICY-001 entries (matching evaluate_policy).
    acked_keys = {
        (item["id"], item["rule"], item["severity"]) for item in acked_list
    }
    emitted_all: list[dict[str, Any]] = []
    triggered_all: list[dict[str, Any]] = []
    for w in warnings:
        d = w.to_dict()
        is_acked = (
            w.severity != "error"
            and (w.warning_id, w.rule, w.severity) in acked_keys
        )
        d["acknowledged"] = is_acked
        triggered_all.append(d)
        if not is_acked:
            emitted_all.append(d)

    for pw in policy_warns:
        pd = pw.to_dict()
        pd["acknowledged"] = False
        triggered_all.append(pd)
        emitted_all.append(pd)

    # Keep note-severity items clearly separated from user warnings.
    notes = [d for d in emitted_all if d.get("severity") == "note"]
    rt_overrides = [
        d
        for d in triggered_all
        if d.get("rule") in ("CFG-RTW-001", "CFG-RTW-002")
    ]
    blocking: list[dict[str, Any]] = list(error_dicts)
    for d in emitted_all:
        sev = d.get("severity", "warn")
        if sev == "error":
            continue
        if sev == "note":
            if strict_notes:
                blocking.append(d)
        elif strict_config:
            blocking.append(d)

    mode = "strict" if strict_config else "warn"
    exit_code = 1 if (errors or blocking) else 0
    return PolicyEvaluation(
        mode=mode,
        strict_config=strict_config,
        strict_notes=strict_notes,
        acknowledged_ids=tuple(ack_list),
        triggered_warnings=tuple(triggered_all),
        warnings_emitted=tuple(emitted_all),
        warnings_acknowledged=tuple(acked_list),
        stale_acknowledgements=tuple(stale_list),
        policy_warnings=tuple(policy_warns),
        internal_write_notes=tuple(notes),
        runtime_overrides=tuple(rt_overrides),
        blocking_warnings=tuple(blocking),
        error_warnings=tuple(error_dicts),
        exit_code=exit_code,
        config_path=config_path,
    )


def resolve_effective_policy(
    result: ResolutionResult,
    *,
    workspace_dir: Path | None = None,
    config_path: Path | None = None,
    cli_strict_config: bool = False,
    cli_strict_notes: bool = False,
    cli_acknowledge: Sequence[str] = (),
) -> tuple[PolicyConfig, PolicyEvaluation]:
    """Merge workspace or explicit ``spyres.toml`` with CLI policy flags.

    When ``config_path`` is supplied, its ``[policy]`` table replaces the
    workspace ``spyres.toml`` policy (while CLI flags still override upward).
    Otherwise, ``result.policy_mode`` / ``result.acknowledged`` are used
    together with any boolean policy flags in ``<workspace_dir>/spyres.toml``.
    """
    cli_acks = conflict_rules.validate_acknowledgements(cli_acknowledge)

    base_dir = (
        Path(workspace_dir) if workspace_dir is not None else Path(result.root)
    )
    if base_dir.is_file():
        base_dir = base_dir.parent

    if config_path is not None:
        cfg = load_policy_config(config_path, base_dir=base_dir)
    else:
        workspace_cfg_path = base_dir / "spyres.toml"
        if workspace_cfg_path.is_file():
            cfg = load_policy_config(workspace_cfg_path, base_dir=base_dir)
        else:
            fallback_cfg_path = (
                result.policy_source.file
                if result.policy_source is not None
                else None
            )
            cfg = PolicyConfig(
                mode=result.policy_mode,
                acknowledge=result.acknowledged,
                config_path=fallback_cfg_path,
                policy_source=result.policy_source,
            )

    effective_strict = cli_strict_config or (cfg.mode == "strict")
    effective_strict_notes = cli_strict_notes or cfg.strict_notes
    merged_acks = list(dict.fromkeys([*cfg.acknowledge, *cli_acks]))

    evaluation = evaluate_resolution_policy(
        result.warnings,
        strict_config=effective_strict,
        strict_notes=effective_strict_notes,
        acknowledged=merged_acks,
        policy_source=cfg.policy_source,
        config_path=cfg.config_path,
        errors=result.errors,
    )
    return cfg, evaluation


def build_run_record(
    result: ResolutionResult,
    evaluation: PolicyEvaluation,
    *,
    include_defaults: bool = False,
) -> dict[str, Any]:
    """Build a ``spyres-run-record/1`` dict with full warning disclosure.

    Matches ``docs/design/settings-contract.md`` Section 6: emits
    ``triggered_warnings`` (every fired warning prior to acknowledgement
    filtering), ``warnings_emitted``, ``warnings_acknowledged``,
    ``stale_acknowledgements``, ``internal_write_notes``, ``errors``,
    ``policy``, and ``provenance``.
    """
    record = result.to_run_record_dict(
        include_defaults=include_defaults,
        acknowledged=evaluation.acknowledged_ids,
        policy_mode=evaluation.mode,
    )
    record["schema"] = RUN_RECORD_SCHEMA
    record["policy"] = {
        "mode": evaluation.mode,
        "strict_config": evaluation.strict_config,
        "strict_notes": evaluation.strict_notes,
        "acknowledged_ids": list(evaluation.acknowledged_ids),
        "config_path": evaluation.config_path,
    }
    record["triggered_warnings"] = [
        dict(item) for item in evaluation.triggered_warnings
    ]
    record["warnings_emitted"] = [
        dict(item) for item in evaluation.warnings_emitted
    ]
    record["warnings_acknowledged"] = [
        dict(item) for item in evaluation.warnings_acknowledged
    ]
    record["stale_acknowledgements"] = list(evaluation.stale_acknowledgements)
    record["internal_write_notes"] = [
        dict(item) for item in evaluation.internal_write_notes
    ]
    record["runtime_overrides"] = [
        dict(item) for item in evaluation.runtime_overrides
    ]
    record["errors"] = list(result.errors)
    return record


def write_run_record(record: Mapping[str, Any], output_path: Path) -> Path:
    """Write ``spyres-run-record/1`` JSON deterministically to disk."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    target.write_text(text, encoding="utf-8")
    return target
