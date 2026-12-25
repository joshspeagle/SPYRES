# SPDX-License-Identifier: GPL-3.0-or-later
"""Run-record validation, multi-stage merge, and write-audit gate (#1815).

Operates strictly in pure Python without importing ``spyres._rust`` so CI and
local unit tests execute even when no native extension is installed:

- :func:`merge_stage_run_records` combines per-stage ``spyres-run-record/1``
  payloads with 1-based ``stage_{idx}`` attribution and deterministic digests.
- :func:`verify_run_record_gate` checks shard ``run_record.json`` artifacts
  (preferring higher ``-attempt-N`` retry shards over earlier attempts) against
  the exact 15-key contract in ``spyres.migrate.policy``.
- :func:`check_zero_unrecorded_writes` statically audits ``crates/`` to confirm
  ``FrozenControls`` stays read-only (``Deref`` only, no ``DerefMut``), test
  backdoors remain ``#[cfg(test)]``-scoped, no raw mutable control accessor or
  public ``FrozenControls`` constructor/rebuilder escapes
  ``crates/spyres-schema/src/provenance.rs``, and control structs contain no
  interior-mutability fields.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pathlib
import re
import sys
from collections.abc import Mapping, Sequence
from typing import Any, TypeGuard

from spyres.testing.harness import stage_resets

RUN_RECORD_SCHEMA = "spyres-run-record/1"
RUN_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "spyres_version",
        "mesa_release",
        "strict_numerics",
        "config_digest_sha256",
        "policy",
        "inputs",
        "triggered_warnings",
        "warnings_emitted",
        "warnings_acknowledged",
        "stale_acknowledgements",
        "runtime_overrides",
        "internal_write_notes",
        "errors",
        "provenance",
    }
)
OPTIONAL_RUN_RECORD_KEYS: frozenset[str] = frozenset({"extras"})
_ALLOWED_EXTRAS_LANGUAGES: frozenset[str] = frozenset(
    {"rust", "python", "none"}
)
_EXTRAS_KEYS: frozenset[str] = frozenset({"language", "handler"})
_ALLOWED_POLICY_MODES: frozenset[str] = frozenset({"warn", "strict"})
_ALLOWED_OVERRIDE_RULES: frozenset[str] = frozenset(
    {"CFG-RTW-001", "CFG-RTW-002"}
)
_OVERRIDE_WRITE_KINDS: frozenset[str] = frozenset(
    {"StarJobAction", "ExplicitOverride", "ExtrasHook"}
)
_INTERNAL_WRITE_KIND = "MesaInternalWrite"
_LIST_MAPPING_KEYS: tuple[str, ...] = (
    "inputs",
    "triggered_warnings",
    "warnings_emitted",
    "warnings_acknowledged",
    "runtime_overrides",
    "internal_write_notes",
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_ATTEMPT_SUFFIX_RE = re.compile(r"-attempt-(\d+)$")

_PROVENANCE_RS_REL = pathlib.PurePosixPath(
    "crates/spyres-schema/src/provenance.rs"
)
_DEREF_FROZEN_RE = re.compile(r"\bimpl\b[^{]*\bDeref\s+for\s+FrozenControls\b")
_DEREF_MUT_FROZEN_RE = re.compile(
    r"\bimpl\b[^{]*\bDerefMut\s+for\s+FrozenControls\b"
)
_AS_OR_BORROW_MUT_FROZEN_RE = re.compile(
    r"\bimpl\b[^{]*\b(?:AsMut|BorrowMut)\s*<[^>]*>\s+for\s+FrozenControls\b"
)
_IMPL_FROZEN_RE = re.compile(r"\bimpl\b[^{]*\bFrozenControls\b")
_INNER_MUT_FOR_TEST_RE = re.compile(r"\binner_mut_for_test\b")
_FROZEN_MUTATOR_DEF_RE = re.compile(
    r"\bpub(?:\s*\([^)]*\))?\s+fn\s+"
    r"(?:apply_override|apply_extras_write|apply_star_job_action"
    r"|apply_internal_write|inner_mut(?:_for_test)?)\b"
)
_RAW_MUT_ACCESSOR_RE = re.compile(
    r"\bpub(?:\s*\([^)]*\))?\s+fn\s+[A-Za-z0-9_]+\s*\([^)]*&mut\s+self[^)]*\)"
    r"\s*->\s*&(?:'[A-Za-z0-9_]+\s+)?mut\s+"
    r"(?:StarControls|StarJobControls|EosConfig|KapConfig"
    r"|BinaryInlistControls|AsteroSearchControls)\b"
)
_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_TOP_LEVEL_CONTROL_STRUCTS: frozenset[str] = frozenset(
    {
        "StarControls",
        "StarJobControls",
        "EosConfig",
        "KapConfig",
        "BinaryInlistControls",
        "AsteroSearchControls",
    }
)
_CONTROL_CRATE_NAMES: frozenset[str] = frozenset(
    {
        "spyres-star",
        "spyres-binary",
        "spyres-astero",
        "spyres-eos",
        "spyres-kap",
    }
)
_CONTROL_DEF_PREFIXES: tuple[str, ...] = (
    "crates/spyres-star/src/controls/",
    "crates/spyres-star/src/rsp/config.rs",
    "crates/spyres-binary/src/inlist/controls.rs",
    "crates/spyres-astero/src/inlist/controls.rs",
    "crates/spyres-eos/src/blend_dt.rs",
    "crates/spyres-eos/src/cms/config.rs",
    "crates/spyres-kap/src/types.rs",
    "crates/spyres-kap/src/controls_io/",
)
_STRUCT_DEF_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_TYPE_IDENT_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*)\b")
_INTERIOR_MUTABILITY_RE = re.compile(
    r"\b(?:"
    r"Cell|RefCell|UnsafeCell|OnceCell|OnceLock|Mutex|RwLock|"
    r"AtomicBool|"
    r"AtomicI(?:8|16|32|64|128|size)|"
    r"AtomicU(?:8|16|32|64|128|size)|"
    r"AtomicPtr"
    r")\b"
)
_PUB_FN_RE = re.compile(
    r"\bpub\s+(?:async\s+|unsafe\s+|const\s+)?"
    r"fn\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_FROZEN_FREEZE_CALL_RE = re.compile(
    r"\bFrozen[A-Za-z0-9_]*Controls\s*::\s*(freeze[A-Za-z0-9_]*|restore_snapshot)\b"
)
_FROZEN_FREEZE_DEFAULT_RE = re.compile(
    r"\bFrozen[A-Za-z0-9_]*Controls\s*::\s*freeze_default\b"
)
_FROZEN_RETURN_RE = re.compile(r"->[\s\S]*\bFrozen[A-Za-z0-9_]*Controls\b")
_REPLACE_PRE_FREEZE_RE = re.compile(
    r"\breplace_(?:controls|job|eos_config|kap_config)_pre_freeze\b"
)
_PERMITTED_CONSTRUCTORS: frozenset[str] = frozenset(
    {"freeze_initial", "restore_snapshot"}
)
_PERMITTED_RESTORE_WRAPPER = "restore_controls_snapshot"


def _default_repo_root() -> pathlib.Path:
    """Return repository root inferred from this module's path."""
    return pathlib.Path(__file__).resolve().parents[4]


def _is_non_bool_int(val: Any) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _canonical_provenance_sha256(provenance: Mapping[str, Any]) -> str:
    """Return 64-hex lowercase SHA-256 over canonical sorted JSON."""
    payload = json.dumps(provenance, indent=2, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _retag_mapping(item: Mapping[str, Any], stage_tag: str) -> dict[str, Any]:
    copied = dict(item)
    copied["stage"] = stage_tag
    if isinstance(copied.get("details"), Mapping):
        copied["details"] = dict(copied["details"])
    return copied


def _note_dedup_key(note: Mapping[str, Any]) -> tuple[str, str] | None:
    details = note.get("details")
    if not isinstance(details, Mapping):
        return None
    site_id = details.get("site_id")
    key = details.get("key")
    if isinstance(site_id, str) and isinstance(key, str):
        return (site_id, key)
    return None


def _merge_note_details(
    existing: dict[str, Any], incoming: Mapping[str, Any]
) -> None:
    """Accumulate ``count``, ``first_model``, and ``last_model`` in place."""
    ex_det = existing.get("details")
    in_det = incoming.get("details")
    if not isinstance(ex_det, dict) or not isinstance(in_det, Mapping):
        return
    ex_cnt = ex_det.get("count")
    in_cnt = in_det.get("count")
    c_ex = ex_cnt if _is_non_bool_int(ex_cnt) and ex_cnt > 0 else 1
    c_in = in_cnt if _is_non_bool_int(in_cnt) and in_cnt > 0 else 1
    merged_cnt = c_ex + c_in
    ex_det["count"] = merged_cnt

    ex_first = ex_det.get("first_model")
    in_first = in_det.get("first_model")
    if _is_non_bool_int(ex_first) and _is_non_bool_int(in_first):
        ex_det["first_model"] = min(ex_first, in_first)
    elif _is_non_bool_int(in_first):
        ex_det["first_model"] = in_first

    ex_last = ex_det.get("last_model")
    in_last = in_det.get("last_model")
    if _is_non_bool_int(ex_last) and _is_non_bool_int(in_last):
        ex_det["last_model"] = max(ex_last, in_last)
    elif _is_non_bool_int(in_last):
        ex_det["last_model"] = in_last

    for field in (
        "model_number",
        "prior_value",
        "prior_bits",
        "effective_value",
        "effective_bits",
        "last_old_value",
        "last_old_bits",
        "last_new_value",
        "last_new_bits",
    ):
        if field in in_det:
            ex_det[field] = in_det[field]

    site_id = ex_det.get("site_id")
    key = ex_det.get("key")
    if isinstance(site_id, str) and isinstance(key, str):
        existing["message"] = (
            f"MESA internal write site '{site_id}' updated "
            f"'{key}' ({merged_cnt}x)"
        )


def _append_finding_dedup_notes(
    target: list[dict[str, Any]],
    index_by_note: dict[tuple[str, str], int],
    finding: dict[str, Any],
) -> None:
    """Append a finding, merging duplicate ``CFG-RTW-003`` notes per stage."""
    if finding.get("severity") == "note":
        key = _note_dedup_key(finding)
        if key is not None:
            pos = index_by_note.get(key)
            if pos is not None:
                _merge_note_details(target[pos], finding)
                return
            index_by_note[key] = len(target)
    target.append(finding)


def _validate_extras_block(
    extras: Any,
    label: str,
    errs: list[str],
) -> dict[str, str | None] | None:
    if not isinstance(extras, Mapping):
        errs.append(f"{label}: 'extras' must be a JSON object")
        return None
    keys = set(extras.keys())
    if keys != _EXTRAS_KEYS:
        missing = sorted(_EXTRAS_KEYS - keys)
        extra = sorted(keys - _EXTRAS_KEYS)
        errs.append(
            f"{label}: 'extras' must have keys ['handler', 'language'] "
            f"(missing={missing}, unexpected={extra})"
        )
        return None
    lang = extras.get("language")
    if not isinstance(lang, str) or lang not in _ALLOWED_EXTRAS_LANGUAGES:
        errs.append(
            f"{label}: extras.language must be 'rust', 'python', or 'none', "
            f"got {lang!r}"
        )
        return None
    handler = extras.get("handler")
    if lang == "none":
        if handler is not None:
            errs.append(
                f"{label}: extras.handler must be null when "
                f"extras.language == 'none', got {handler!r}"
            )
            return None
        return {"language": "none", "handler": None}
    if not isinstance(handler, str) or not handler.strip():
        errs.append(
            f"{label}: extras.handler must be a non-empty string when "
            f"extras.language == {lang!r}, got {handler!r}"
        )
        return None
    return {"language": lang, "handler": handler}


def merge_stage_run_records(
    records: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    defaults_lookup: stage_resets.DefaultsLookup | None = None,
) -> dict[str, Any]:
    """Merge per-stage ``spyres-run-record/1`` dicts into one combined record.

    Preserves the 15 required top-level keys defined by
    ``src/spyres/migrate/policy.py`` (plus optional ``extras`` when supplied on
    every stage with identical values), re-tags per-stage entries with 1-based
    ``stage_{stage_idx}``, renumbers provenance history sequences
    monotonically, deduplicates intra-stage ``CFG-RTW-003`` notes consistently
    across warning lists, and recomputes ``config_digest_sha256`` over the
    canonical sorted JSON provenance map.

    Each stage is a new MESA process that resets every control to its
    ``.defaults`` value before reading its inlist, so a control written in
    stage ``k - 1`` that stage ``k`` does not load gets a ``MesaDefault``
    reset event at the start of stage ``k`` (:mod:`stage_resets`,
    ``#2234``). A reset whose default cannot be found is recorded in
    ``errors`` when stage ``k - 1`` loaded the control from its settings;
    a key that stage ``k - 1`` only wrote while running and that has no
    default is engine state outside the namelists and is not reset.
    Unsubscripted writes to array controls are first renamed to their first
    element (:func:`stage_resets.canonical_provenance`).

    Args:
        records: Non-empty sequence of ``(stage_label, run_record)`` pairs in
            chronological stage order.
        defaults_lookup: ``.defaults`` lookup for the resets; when ``None``,
            :func:`stage_resets.mesa_defaults_lookup` is built on first use.

    Returns:
        Combined ``spyres-run-record/1`` dictionary with sorted keys.

    Raises:
        ValueError: If ``records`` is empty, any entry is not a mapping, or
            per-stage ``extras`` blocks are invalid or disagree.
    """
    if not records:
        raise ValueError("no stage run records to merge")

    inputs: list[dict[str, Any]] = []
    triggered_warnings: list[dict[str, Any]] = []
    warnings_emitted: list[dict[str, Any]] = []
    warnings_acknowledged: list[dict[str, Any]] = []
    stale_acks: set[str] = set()
    runtime_overrides: list[dict[str, Any]] = []
    internal_write_notes: list[dict[str, Any]] = []
    errors: list[Any] = []
    merged_prov: dict[str, dict[str, Any]] = {}
    ack_ids: set[str] = set()
    policy_mode = "warn"
    strict_config = False
    strict_notes = False
    config_path: str | None = None
    strict_numerics = True
    spyres_version = "0.2.0"
    mesa_release = "26.4.1"
    next_seq = 1
    merged_extras: dict[str, str | None] | None = None
    missing_stage_extras = False
    prev_written: set[str] = set()
    prev_settings: set[str] = set()

    for stage_idx, (label, rec) in enumerate(records, start=1):
        if not isinstance(rec, Mapping):
            raise ValueError(
                f"stage {stage_idx} ({label!r}) run record must be a mapping"
            )
        stage_tag = f"stage_{stage_idx}"
        if "extras" in rec:
            extras_errs: list[str] = []
            norm_extras = _validate_extras_block(
                rec["extras"], f"stage {stage_idx} ({label!r})", extras_errs
            )
            if extras_errs or norm_extras is None:
                raise ValueError("; ".join(extras_errs))
            if missing_stage_extras:
                raise ValueError(
                    f"stage {stage_idx} ({label!r}) sets 'extras' "
                    f"({norm_extras!r}) while an earlier stage omitted it"
                )
            if merged_extras is None:
                merged_extras = norm_extras
            elif merged_extras != norm_extras:
                raise ValueError(
                    f"stage {stage_idx} ({label!r}) extras {norm_extras!r} "
                    f"disagrees with earlier stage extras {merged_extras!r}"
                )
        else:
            if merged_extras is not None:
                raise ValueError(
                    f"stage {stage_idx} ({label!r}) omits 'extras' while an "
                    f"earlier stage set {merged_extras!r}"
                )
            missing_stage_extras = True
        if stage_idx == 1:
            raw_ver = rec.get("spyres_version")
            if isinstance(raw_ver, str) and raw_ver:
                spyres_version = raw_ver
            raw_mesa = rec.get("mesa_release")
            if isinstance(raw_mesa, str) and raw_mesa:
                mesa_release = raw_mesa
        if rec.get("strict_numerics") is False:
            strict_numerics = False

        raw_policy = rec.get("policy")
        if isinstance(raw_policy, Mapping):
            if raw_policy.get("mode") == "strict":
                policy_mode = "strict"
            if raw_policy.get("strict_config") is True:
                strict_config = True
            if raw_policy.get("strict_notes") is True:
                strict_notes = True
            raw_acks = raw_policy.get("acknowledged_ids")
            if isinstance(raw_acks, Sequence) and not isinstance(
                raw_acks, (str, bytes)
            ):
                ack_ids.update(a for a in raw_acks if isinstance(a, str))
            raw_cfg_path = raw_policy.get("config_path")
            if config_path is None and isinstance(raw_cfg_path, str):
                config_path = raw_cfg_path

        for inp in rec.get("inputs", ()):
            if isinstance(inp, Mapping):
                inputs.append(_retag_mapping(inp, stage_tag))

        trig_note_idx: dict[tuple[str, str], int] = {}
        emit_note_idx: dict[tuple[str, str], int] = {}
        ack_note_idx: dict[tuple[str, str], int] = {}
        notes_idx: dict[tuple[str, str], int] = {}

        for tw in rec.get("triggered_warnings", ()):
            if isinstance(tw, Mapping):
                _append_finding_dedup_notes(
                    triggered_warnings,
                    trig_note_idx,
                    _retag_mapping(tw, stage_tag),
                )
        for we in rec.get("warnings_emitted", ()):
            if isinstance(we, Mapping):
                _append_finding_dedup_notes(
                    warnings_emitted,
                    emit_note_idx,
                    _retag_mapping(we, stage_tag),
                )
        for wa in rec.get("warnings_acknowledged", ()):
            if isinstance(wa, Mapping):
                _append_finding_dedup_notes(
                    warnings_acknowledged,
                    ack_note_idx,
                    _retag_mapping(wa, stage_tag),
                )
        for sa in rec.get("stale_acknowledgements", ()):
            if isinstance(sa, str):
                stale_acks.add(sa)
        for ro in rec.get("runtime_overrides", ()):
            if isinstance(ro, Mapping):
                runtime_overrides.append(_retag_mapping(ro, stage_tag))
        for note in rec.get("internal_write_notes", ()):
            if isinstance(note, Mapping):
                _append_finding_dedup_notes(
                    internal_write_notes,
                    notes_idx,
                    _retag_mapping(note, stage_tag),
                )
        for err in rec.get("errors", ()):
            if isinstance(err, Mapping):
                errors.append(_retag_mapping(err, stage_tag))
            elif isinstance(err, str):
                prefix = f"{stage_tag}:"
                errors.append(
                    err if err.startswith(prefix) else f"{stage_tag}: {err}"
                )
            else:
                errors.append(err)

        raw_prov = rec.get("provenance")
        if not isinstance(raw_prov, Mapping):
            raw_prov = {}
        if defaults_lookup is None:
            defaults_lookup = stage_resets.mesa_defaults_lookup()
        raw_prov = stage_resets.canonical_provenance(raw_prov, defaults_lookup)
        for qkey in sorted(
            prev_written - stage_resets.stage_loaded_keys(raw_prov)
        ):
            nl, base, sub = stage_resets.split_qualified_key(qkey)
            default = defaults_lookup(nl, base, sub)
            if default is None and qkey not in prev_settings:
                # Written only while running and not a namelist member that
                # a reader resets (engine state such as `s% do_burn`).
                continue
            if default is None:
                errors.append(
                    {
                        "id": f"CFG-ERR-PROV-001:{qkey}",
                        "message": (
                            f"cannot record the stage-boundary reset of "
                            f"{qkey}: no .defaults value found"
                        ),
                        "severity": "error",
                        "stage": stage_tag,
                    }
                )
                continue
            prior = merged_prov.get(qkey)
            reset_ev = stage_resets.make_reset_event(
                qkey,
                default,
                stage_tag,
                next_seq,
                like=prior["effective_value"] if prior else None,
            )
            next_seq += 1
            bucket = merged_prov.setdefault(
                qkey, {"effective_value": reset_ev["value"], "history": []}
            )
            bucket["history"].append(reset_ev)
            bucket["effective_value"] = reset_ev["value"]
        prev_written = stage_resets.stage_written_keys(raw_prov)
        prev_settings = stage_resets.stage_settings_keys(raw_prov)
        if raw_prov:
            for key in sorted(raw_prov):
                entry = raw_prov[key]
                if not isinstance(entry, Mapping):
                    continue
                bucket = merged_prov.setdefault(
                    str(key),
                    {
                        "effective_value": entry.get("effective_value"),
                        "history": [],
                    },
                )
                hist = entry.get("history")
                if isinstance(hist, Sequence) and not isinstance(
                    hist, (str, bytes)
                ):
                    for ev in hist:
                        if not isinstance(ev, Mapping):
                            continue
                        ev_copy = dict(ev)
                        ev_copy["seq"] = next_seq
                        ev_copy["stage_id"] = stage_tag
                        next_seq += 1
                        bucket["history"].append(ev_copy)
                        if "value" in ev_copy:
                            bucket["effective_value"] = ev_copy["value"]
                elif "effective_value" in entry:
                    bucket["effective_value"] = entry["effective_value"]

    sorted_prov = {k: merged_prov[k] for k in sorted(merged_prov)}
    digest = _canonical_provenance_sha256(sorted_prov)
    merged: dict[str, Any] = {
        "config_digest_sha256": digest,
        "errors": errors,
        **(
            {"extras": dict(merged_extras)} if merged_extras is not None else {}
        ),
        "inputs": inputs,
        "internal_write_notes": internal_write_notes,
        "mesa_release": mesa_release,
        "policy": {
            "acknowledged_ids": sorted(ack_ids),
            "config_path": config_path,
            "mode": policy_mode,
            "strict_config": strict_config,
            "strict_notes": strict_notes,
        },
        "provenance": sorted_prov,
        "runtime_overrides": runtime_overrides,
        "schema": RUN_RECORD_SCHEMA,
        "spyres_version": spyres_version,
        "stale_acknowledgements": sorted(stale_acks),
        "strict_numerics": strict_numerics,
        "triggered_warnings": triggered_warnings,
        "warnings_acknowledged": warnings_acknowledged,
        "warnings_emitted": warnings_emitted,
    }
    return merged


def _validate_policy_block(
    policy: Any,
    label: str,
    errs: list[str],
) -> None:
    if not isinstance(policy, Mapping):
        errs.append(f"{label}: 'policy' must be a JSON object")
        return
    mode = policy.get("mode")
    if not isinstance(mode, str) or mode not in _ALLOWED_POLICY_MODES:
        errs.append(
            f"{label}: policy.mode must be 'warn' or 'strict', got {mode!r}"
        )
    acks = policy.get("acknowledged_ids")
    if not isinstance(acks, list) or not all(isinstance(a, str) for a in acks):
        errs.append(f"{label}: policy.acknowledged_ids must be a list of str")
    for bkey in ("strict_config", "strict_notes"):
        if bkey in policy and not isinstance(policy[bkey], bool):
            errs.append(f"{label}: policy.{bkey} must be a bool")
    if "config_path" in policy and not (
        policy["config_path"] is None or isinstance(policy["config_path"], str)
    ):
        errs.append(f"{label}: policy.config_path must be str or null")


def _validate_provenance_map(
    provenance: Any,
    label: str,
    errs: list[str],
) -> tuple[int, int, int, int]:
    """Validate ``provenance`` and return key/event/override/internal counts."""
    if not isinstance(provenance, Mapping):
        errs.append(f"{label}: 'provenance' must be a JSON object")
        return 0, 0, 0, 0
    total_events = 0
    override_events = 0
    internal_events = 0
    for key, entry in provenance.items():
        if not isinstance(key, str) or not isinstance(entry, Mapping):
            errs.append(
                f"{label}: provenance entry {key!r} must map str -> object"
            )
            continue
        if "effective_value" not in entry:
            errs.append(
                f"{label}: provenance[{key!r}] missing 'effective_value'"
            )
        hist = entry.get("history")
        if not isinstance(hist, list):
            errs.append(f"{label}: provenance[{key!r}].history must be a list")
            continue
        for idx, ev in enumerate(hist):
            if not isinstance(ev, Mapping):
                errs.append(
                    f"{label}: provenance[{key!r}].history[{idx}] "
                    "must be an object"
                )
                continue
            total_events += 1
            kind = ev.get("kind")
            if not isinstance(kind, str) or not kind:
                errs.append(
                    f"{label}: provenance[{key!r}].history[{idx}] "
                    "missing string 'kind'"
                )
                continue
            if kind in _OVERRIDE_WRITE_KINDS:
                override_events += 1
            elif kind == _INTERNAL_WRITE_KIND:
                internal_events += 1
    return len(provenance), total_events, override_events, internal_events


def validate_run_record(
    payload: Any,
    *,
    label: str = "run_record.json",
    require_exact_provenance_counts: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """Validate one ``spyres-run-record/1`` JSON object and collect counts.

    Args:
        payload: Parsed JSON value loaded from ``run_record.json``.
        label: Diagnostic label (typically ``"<suite>/<case>"``).
        require_exact_provenance_counts: Enforce exact equality between
            ``provenance`` history event counts and ``runtime_overrides`` /
            ``internal_write_notes`` totals (true for runner-emitted records).

    Returns:
        Tuple ``(errors, stats)`` where ``errors`` is empty on pass.
    """
    stats: dict[str, int] = {
        "runtime_overrides": 0,
        "internal_write_notes": 0,
        "internal_write_events": 0,
        "provenance_keys": 0,
        "provenance_events": 0,
        "warnings_emitted": 0,
        "warnings_acknowledged": 0,
    }
    errs: list[str] = []
    if not isinstance(payload, Mapping):
        return [f"{label}: root JSON value must be an object"], stats

    keys = set(payload.keys())
    missing = sorted(RUN_RECORD_KEYS - keys)
    extra = sorted(keys - RUN_RECORD_KEYS - OPTIONAL_RUN_RECORD_KEYS)
    if missing:
        errs.append(f"{label}: missing top-level key(s): {missing}")
    if extra:
        errs.append(f"{label}: unexpected top-level key(s): {extra}")
    if "extras" in payload:
        _validate_extras_block(payload["extras"], label, errs)

    if payload.get("schema") != RUN_RECORD_SCHEMA:
        errs.append(
            f"{label}: expected schema {RUN_RECORD_SCHEMA!r}, "
            f"got {payload.get('schema')!r}"
        )
    for skey in ("spyres_version", "mesa_release"):
        val = payload.get(skey)
        if not isinstance(val, str) or not val.strip():
            errs.append(f"{label}: {skey!r} must be a non-empty string")
    if not isinstance(payload.get("strict_numerics"), bool):
        errs.append(f"{label}: 'strict_numerics' must be a bool")

    digest = payload.get("config_digest_sha256")
    if not isinstance(digest, str) or _SHA256_HEX_RE.match(digest) is None:
        errs.append(
            f"{label}: 'config_digest_sha256' must be 64-char lowercase hex"
        )

    _validate_policy_block(payload.get("policy"), label, errs)

    stale = payload.get("stale_acknowledgements")
    if not isinstance(stale, list) or not all(
        isinstance(x, str) for x in stale
    ):
        errs.append(f"{label}: 'stale_acknowledgements' must be a list of str")

    raw_errors = payload.get("errors")
    if not isinstance(raw_errors, list):
        errs.append(f"{label}: 'errors' must be a list")
    elif raw_errors:
        errs.append(
            f"{label}: run record contains {len(raw_errors)} error(s): "
            f"{raw_errors[0]!r}"
        )

    lists_ok = True
    for lkey in _LIST_MAPPING_KEYS:
        lval = payload.get(lkey)
        if not isinstance(lval, list) or not all(
            isinstance(item, Mapping) for item in lval
        ):
            errs.append(f"{label}: {lkey!r} must be a list of JSON objects")
            lists_ok = False

    prov_keys, prov_events, prov_ov, prov_int = _validate_provenance_map(
        payload.get("provenance"), label, errs
    )
    stats["provenance_keys"] = prov_keys
    stats["provenance_events"] = prov_events

    if not lists_ok:
        return errs, stats

    triggered: list[Mapping[str, Any]] = payload["triggered_warnings"]
    emitted: list[Mapping[str, Any]] = payload["warnings_emitted"]
    acked: list[Mapping[str, Any]] = payload["warnings_acknowledged"]
    overrides: list[Mapping[str, Any]] = payload["runtime_overrides"]
    notes: list[Mapping[str, Any]] = payload["internal_write_notes"]

    stats["warnings_emitted"] = len(emitted)
    stats["warnings_acknowledged"] = len(acked)
    stats["runtime_overrides"] = len(overrides)
    stats["internal_write_notes"] = len(notes)

    if len(triggered) != len(emitted) + len(acked):
        errs.append(
            f"{label}: triggered_warnings ({len(triggered)}) != "
            f"warnings_emitted ({len(emitted)}) + "
            f"warnings_acknowledged ({len(acked)})"
        )

    for idx, ov in enumerate(overrides):
        rule = ov.get("rule")
        if rule not in _ALLOWED_OVERRIDE_RULES:
            errs.append(
                f"{label}: runtime_overrides[{idx}] has unexpected rule "
                f"{rule!r}"
            )
    trig_ov_count = sum(
        1 for w in triggered if w.get("rule") in _ALLOWED_OVERRIDE_RULES
    )
    if trig_ov_count != len(overrides):
        errs.append(
            f"{label}: runtime_overrides ({len(overrides)}) != "
            f"triggered CFG-RTW-001/002 warnings ({trig_ov_count})"
        )

    internal_events_total = 0
    for idx, note in enumerate(notes):
        if note.get("severity") != "note":
            errs.append(
                f"{label}: internal_write_notes[{idx}] has severity "
                f"{note.get('severity')!r}, expected 'note'"
            )
        details = note.get("details")
        if isinstance(details, Mapping) and "count" in details:
            cnt = details["count"]
            if not _is_non_bool_int(cnt) or cnt <= 0:
                errs.append(
                    f"{label}: internal_write_notes[{idx}].details.count "
                    f"must be a positive int, got {cnt!r}"
                )
            else:
                internal_events_total += cnt
        else:
            internal_events_total += 1
    stats["internal_write_events"] = internal_events_total

    emitted_note_count = sum(1 for w in emitted if w.get("severity") == "note")
    if emitted_note_count != len(notes):
        errs.append(
            f"{label}: internal_write_notes ({len(notes)}) != "
            f"emitted note warnings ({emitted_note_count})"
        )

    if require_exact_provenance_counts:
        if prov_ov != len(overrides):
            errs.append(
                f"{label}: provenance override events ({prov_ov}) != "
                f"runtime_overrides ({len(overrides)})"
            )
        if prov_int != internal_events_total:
            errs.append(
                f"{label}: provenance internal write events ({prov_int}) != "
                f"internal_write_notes count sum ({internal_events_total})"
            )

    return errs, stats


def _parse_shard_attempt(shard_dir_name: str) -> int:
    match = _ATTEMPT_SUFFIX_RE.search(shard_dir_name)
    return int(match.group(1)) if match is not None else 1


def discover_shard_run_records(
    shards_dir: pathlib.Path,
) -> tuple[dict[tuple[str, str], tuple[int, pathlib.Path]], list[str]]:
    """Discover ``<shards-dir>/*/logs/<suite>/<case>/run_record.json`` files.

    When multiple shard directories supply a run record for the same
    ``(suite, case)``, the highest ``-attempt-N`` suffix takes precedence
    (default attempt ``1``). Equal-attempt duplicates are reported as errors.
    """
    selected: dict[tuple[str, str], tuple[int, pathlib.Path]] = {}
    problems: list[str] = []
    if not shards_dir.is_dir():
        return selected, [f"shards directory not found: {shards_dir}"]

    for shard_dir in sorted(shards_dir.iterdir()):
        if not shard_dir.is_dir():
            continue
        logs_dir = shard_dir / "logs"
        if not logs_dir.is_dir():
            continue
        attempt = _parse_shard_attempt(shard_dir.name)
        for suite_dir in sorted(logs_dir.iterdir()):
            if not suite_dir.is_dir():
                continue
            for case_dir in sorted(suite_dir.iterdir()):
                if not case_dir.is_dir():
                    continue
                rr_path = case_dir / "run_record.json"
                if not rr_path.is_file():
                    continue
                key = (suite_dir.name, case_dir.name)
                prev = selected.get(key)
                if prev is None or attempt > prev[0]:
                    selected[key] = (attempt, rr_path)
                elif attempt == prev[0]:
                    prev_shard = prev[1].parent.parent.parent.name
                    problems.append(
                        f"{key[0]}/{key[1]}: duplicate run_record.json at "
                        f"attempt {attempt} ({prev_shard} vs {shard_dir.name})"
                    )
    return selected, problems


def _strip_rust_comments_and_strings(source: str) -> str:
    """Replace Rust comments and string literals with spaces, keeping lines."""
    out: list[str] = []
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            depth = 1
            while i < n and depth > 0:
                c = source[i]
                nc = source[i + 1] if i + 1 < n else ""
                if c == "/" and nc == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif c == "*" and nc == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                elif c == "\n":
                    out.append("\n")
                    i += 1
                else:
                    out.append(" ")
                    i += 1
            continue
        if ch == "r" and (nxt == '"' or nxt == "#"):
            hashes = 0
            j = i + 1
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                out.append(" " * (j - i + 1))
                i = j + 1
                closing = '"' + ("#" * hashes)
                while i < n and not source.startswith(closing, i):
                    out.append("\n" if source[i] == "\n" else " ")
                    i += 1
                if i < n:
                    out.append(" " * len(closing))
                    i += len(closing)
                continue
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    out.append("\n" if source[i + 1] == "\n" else "  ")
                    i += 2
                    continue
                if c == '"':
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_cfg_test_items(code: str) -> str:
    """Blank out Rust items preceded by ``#[cfg(test)]``, keeping line count."""
    chars = list(code)
    n = len(code)
    for match in _CFG_TEST_RE.finditer(code):
        idx = match.end()
        brace_depth = 0
        saw_brace = False
        while idx < n:
            ch = code[idx]
            if ch == "{":
                saw_brace = True
                brace_depth += 1
                chars[idx] = " "
                idx += 1
            elif ch == "}":
                chars[idx] = " "
                idx += 1
                if saw_brace:
                    brace_depth -= 1
                    if brace_depth == 0:
                        break
            elif ch == ";" and not saw_brace:
                chars[idx] = " "
                break
            else:
                if ch != "\n":
                    chars[idx] = " "
                idx += 1
    return "".join(chars)


def _is_test_rust_path(rel_posix: pathlib.PurePosixPath) -> bool:
    parts = rel_posix.parts
    if "tests" in parts or "unit_tests" in parts:
        return True
    name = rel_posix.name
    return name.endswith("_tests.rs") or name == "tests.rs"


def _is_control_def_path(rel_posix: pathlib.PurePosixPath) -> bool:
    rel_str = rel_posix.as_posix()
    for prefix in _CONTROL_DEF_PREFIXES:
        if prefix.endswith("/") and rel_str.startswith(prefix):
            return True
        if rel_str == prefix:
            return True
    return False


def _is_in_control_crate_src(rel_posix: pathlib.PurePosixPath) -> bool:
    parts = rel_posix.parts
    return (
        len(parts) >= 4
        and parts[0] == "crates"
        and parts[1] in _CONTROL_CRATE_NAMES
        and parts[2] == "src"
    )


def _extract_balanced_block(
    code: str, open_idx: int, open_ch: str, close_ch: str
) -> int:
    """Return index of matching ``close_ch``, or ``len(code)`` if unclosed."""
    depth = 1
    idx = open_idx + 1
    n = len(code)
    while idx < n and depth > 0:
        ch = code[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
        idx += 1
    return idx


def _extract_struct_definitions(
    rel: pathlib.PurePosixPath, cleaned: str
) -> list[tuple[str, pathlib.PurePosixPath, int, str]]:
    """Collect ``(name, rel, line_no, field_body)`` for named/tuple structs."""
    defs: list[tuple[str, pathlib.PurePosixPath, int, str]] = []
    n = len(cleaned)
    for match in _STRUCT_DEF_RE.finditer(cleaned):
        name = match.group(1)
        idx = match.end()
        angle_depth = 0
        while idx < n:
            ch = cleaned[idx]
            if ch == "<":
                angle_depth += 1
            elif ch == ">" and angle_depth > 0:
                angle_depth -= 1
            elif angle_depth == 0 and ch in "{(;":
                break
            idx += 1
        if idx >= n or cleaned[idx] == ";":
            continue
        if cleaned[idx] == "{":
            end_idx = _extract_balanced_block(cleaned, idx, "{", "}")
            body = cleaned[idx + 1 : end_idx - 1]
        else:
            end_idx = _extract_balanced_block(cleaned, idx, "(", ")")
            body = cleaned[idx + 1 : end_idx - 1]
        line_no = cleaned.count("\n", 0, match.start()) + 1
        defs.append((name, rel, line_no, body))
    return defs


def _check_control_interior_mutability(
    struct_defs: list[tuple[str, pathlib.PurePosixPath, int, str]],
) -> list[str]:
    """Flag interior-mutability fields in control structs and sub-structs."""
    by_name: dict[str, list[tuple[str, pathlib.PurePosixPath, int, str]]] = {}
    roots: set[str] = set(_TOP_LEVEL_CONTROL_STRUCTS)
    for entry in struct_defs:
        name, rel, _ln, _body = entry
        by_name.setdefault(name, []).append(entry)
        if _is_control_def_path(rel):
            roots.add(name)

    visited: set[str] = set()
    queue = sorted(roots)
    violations: list[str] = []
    while queue:
        name = queue.pop(0)
        if name in visited:
            continue
        visited.add(name)
        for _sname, rel, ln, body in by_name.get(name, ()):
            hits = sorted(set(_INTERIOR_MUTABILITY_RE.findall(body)))
            if hits:
                joined = ", ".join(hits)
                violations.append(
                    f"{rel}:{ln}: control struct `{name}` contains "
                    f"interior-mutability type(s): {joined}"
                )
            for tok in _TYPE_IDENT_RE.findall(body):
                if tok in by_name and tok not in visited:
                    queue.append(tok)
    return violations


def _check_public_frozen_constructors(
    rel: pathlib.PurePosixPath, cleaned: str
) -> list[str]:
    """Flag unapproved FrozenControls constructors, rebuilders, or returns."""
    violations: list[str] = []
    for match in _FROZEN_FREEZE_DEFAULT_RE.finditer(cleaned):
        ln = cleaned.count("\n", 0, match.start()) + 1
        violations.append(
            f"{rel}:{ln}: forbidden `{match.group(0)}` outside "
            f"{_PROVENANCE_RS_REL}"
        )
    for match in _REPLACE_PRE_FREEZE_RE.finditer(cleaned):
        ln = cleaned.count("\n", 0, match.start()) + 1
        violations.append(
            f"{rel}:{ln}: forbidden `{match.group(0)}` unrecorded rebuilder"
        )
    n = len(cleaned)
    for match in _PUB_FN_RE.finditer(cleaned):
        fn_name = match.group(1)
        sig_end = match.end()
        paren_depth = 0
        bracket_depth = 0
        while sig_end < n:
            ch = cleaned[sig_end]
            if ch == "(":
                paren_depth += 1
            elif ch == ")" and paren_depth > 0:
                paren_depth -= 1
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]" and bracket_depth > 0:
                bracket_depth -= 1
            elif paren_depth == 0 and bracket_depth == 0 and ch in "{;":
                break
            sig_end += 1
        sig = cleaned[match.start() : sig_end]
        ln = cleaned.count("\n", 0, match.start()) + 1
        if _FROZEN_RETURN_RE.search(sig):
            violations.append(
                f"{rel}:{ln}: public fn `{fn_name}` returns FrozenControls "
                f"outside {_PROVENANCE_RS_REL}"
            )
        takes_mut_self = bool(re.search(r"&\s*mut\s+self\b", sig))
        if sig_end < n and cleaned[sig_end] == "{":
            body_end = _extract_balanced_block(cleaned, sig_end, "{", "}")
            body = cleaned[sig_end + 1 : body_end - 1]
            for freeze_match in _FROZEN_FREEZE_CALL_RE.finditer(body):
                ctor = freeze_match.group(1)
                if ctor == "freeze_default":
                    continue  # Already reported above for all functions.
                if ctor in _PERMITTED_CONSTRUCTORS:
                    if not takes_mut_self or (
                        ctor == "restore_snapshot"
                        and fn_name == _PERMITTED_RESTORE_WRAPPER
                    ):
                        continue
                call_ln = (
                    cleaned.count("\n", 0, sig_end + 1 + freeze_match.start())
                    + 1
                )
                violations.append(
                    f"{rel}:{call_ln}: public fn `{fn_name}` calls "
                    f"`{freeze_match.group(0)}` outside {_PROVENANCE_RS_REL}"
                )
    return violations


def check_zero_unrecorded_writes(repo_root: pathlib.Path) -> list[str]:
    """Statically check ``crates/`` for unrecorded-write escape hatches.

    Enforces across non-test Rust code:
    1. ``FrozenControls`` implements ``Deref`` in
       ``crates/spyres-schema/src/provenance.rs`` and never ``DerefMut``,
       ``AsMut``, or ``BorrowMut``.
    2. Zero ``inner_mut_for_test`` references outside ``#[cfg(test)]`` items or
       test directories/files.
    3. Zero ``impl ... FrozenControls`` blocks, ``FrozenControls`` mutator
       definitions, raw ``-> &mut <Controls>`` public accessors, or public
       ``FrozenControls`` constructors/rebuilders escaping
       ``crates/spyres-schema/src/provenance.rs``.
    4. Zero interior-mutability fields inside top-level control structs,
       structs defined in control definition modules, or their transitive
       field sub-structs under ``crates/spyres-{star,binary,astero,eos,kap}/``.
    """
    violations: list[str] = []
    crates_dir = repo_root / "crates"
    if not crates_dir.is_dir():
        return [f"crates directory not found: {crates_dir}"]

    saw_deref_impl = False
    control_struct_defs: list[tuple[str, pathlib.PurePosixPath, int, str]] = []
    for rs_path in sorted(crates_dir.rglob("*.rs")):
        rel = pathlib.PurePosixPath(rs_path.relative_to(repo_root).as_posix())
        if _is_test_rust_path(rel):
            continue
        raw = rs_path.read_text(encoding="utf-8")
        cleaned = _strip_cfg_test_items(_strip_rust_comments_and_strings(raw))
        is_prov = rel == _PROVENANCE_RS_REL

        if _is_in_control_crate_src(rel):
            control_struct_defs.extend(
                _extract_struct_definitions(rel, cleaned)
            )

        if is_prov and _DEREF_FROZEN_RE.search(cleaned):
            saw_deref_impl = True

        for match in _DEREF_MUT_FROZEN_RE.finditer(cleaned):
            ln = cleaned.count("\n", 0, match.start()) + 1
            violations.append(
                f"{rel}:{ln}: forbidden DerefMut impl for FrozenControls"
            )
        for match in _AS_OR_BORROW_MUT_FROZEN_RE.finditer(cleaned):
            ln = cleaned.count("\n", 0, match.start()) + 1
            violations.append(
                f"{rel}:{ln}: forbidden AsMut/BorrowMut impl for FrozenControls"
            )
        for match in _INNER_MUT_FOR_TEST_RE.finditer(cleaned):
            ln = cleaned.count("\n", 0, match.start()) + 1
            violations.append(
                f"{rel}:{ln}: inner_mut_for_test used outside test code"
            )
        for match in _RAW_MUT_ACCESSOR_RE.finditer(cleaned):
            ln = cleaned.count("\n", 0, match.start()) + 1
            violations.append(
                f"{rel}:{ln}: raw &mut controls accessor leaks mutability"
            )
        if not is_prov:
            for match in _IMPL_FROZEN_RE.finditer(cleaned):
                ln = cleaned.count("\n", 0, match.start()) + 1
                violations.append(
                    f"{rel}:{ln}: impl FrozenControls outside "
                    f"{_PROVENANCE_RS_REL}"
                )
            for match in _FROZEN_MUTATOR_DEF_RE.finditer(cleaned):
                ln = cleaned.count("\n", 0, match.start()) + 1
                violations.append(
                    f"{rel}:{ln}: FrozenControls mutator definition outside "
                    f"{_PROVENANCE_RS_REL}"
                )
            violations.extend(_check_public_frozen_constructors(rel, cleaned))

    violations.extend(_check_control_interior_mutability(control_struct_defs))

    if not saw_deref_impl:
        violations.append(
            f"{_PROVENANCE_RS_REL}: missing Deref impl for FrozenControls"
        )
    return sorted(violations)


@dataclasses.dataclass(frozen=True)
class RunRecordGateResult:
    """Structured result emitted by :func:`verify_run_record_gate`."""

    measured_cases: int
    validated_cases: int
    expected_cases: int | None
    partial_shards: bool
    missing_shards: tuple[int, ...]
    untested_cases: tuple[str, ...]
    retried_cases: tuple[str, ...]
    missing_records: tuple[str, ...]
    invalid_records: tuple[str, ...]
    duplicate_records: tuple[str, ...]
    expected_count_errors: tuple[str, ...]
    static_write_violations: tuple[str, ...]
    static_check_ran: bool
    provenance_summary: dict[str, Any]

    @property
    def ok(self) -> bool:
        """Return ``True`` when every enabled check passed with zero issues."""
        return not (
            self.missing_records
            or self.invalid_records
            or self.duplicate_records
            or self.expected_count_errors
            or self.static_write_violations
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate output deterministically for JSON reports."""
        return {
            "ok": self.ok,
            "measured_cases": self.measured_cases,
            "validated_cases": self.validated_cases,
            "expected_cases": self.expected_cases,
            "partial_shards": self.partial_shards,
            "missing_shards": list(self.missing_shards),
            "untested_cases": list(self.untested_cases),
            "retried_cases": list(self.retried_cases),
            "missing_records": list(self.missing_records),
            "invalid_records": list(self.invalid_records),
            "duplicate_records": list(self.duplicate_records),
            "expected_count_errors": list(self.expected_count_errors),
            "static_write_violations": list(self.static_write_violations),
            "static_check_ran": self.static_check_ran,
            "provenance_summary": self.provenance_summary,
        }


def verify_run_record_gate(
    shards_dir: pathlib.Path,
    harness_json_path: pathlib.Path,
    *,
    expected_cases: int | None = None,
    require_all_measured: bool = True,
    check_static_writes: bool = False,
    repo_root: pathlib.Path | None = None,
) -> RunRecordGateResult:
    """Validate shard ``run_record.json`` artifacts against a harness report.

    Args:
        shards_dir: Directory containing downloaded shard artifact folders.
        harness_json_path: Merged ``case_table.json`` harness report path.
        expected_cases: Optional minimum measured-case count enforced when
            ``missing_shards`` and ``untested_cases`` are both empty.
        require_all_measured: Fail when any executed case lacks a valid
            ``run_record.json``.
        check_static_writes: Run :func:`check_zero_unrecorded_writes`.
        repo_root: Repository root for static checks (inferred if omitted).

    Returns:
        Structured :class:`RunRecordGateResult`.
    """
    table = json.loads(harness_json_path.read_text(encoding="utf-8"))
    run_block = table.get("run")
    missing_shards: tuple[int, ...] = ()
    untested_cases: tuple[str, ...] = ()
    rust_extras_mode = False
    if isinstance(run_block, Mapping):
        raw_ms = run_block.get("missing_shards", ())
        if isinstance(raw_ms, list):
            missing_shards = tuple(int(x) for x in raw_ms)
        raw_ut = run_block.get("untested_cases", ())
        if isinstance(raw_ut, list):
            untested_cases = tuple(str(x) for x in raw_ut)
        rust_extras_mode = run_block.get("rust_extras") is True
    partial_shards = bool(missing_shards or untested_cases)

    measured_keys: list[tuple[str, str]] = []
    row_extras_by_key: dict[tuple[str, str], Any] = {}
    for row in table.get("cases", ()):
        if isinstance(row, Mapping) and row.get("executed"):
            suite = str(row.get("suite", "")).strip()
            case = str(row.get("case", "")).strip()
            if suite and case:
                key = (suite, case)
                measured_keys.append(key)
                if "extras" in row:
                    row_extras_by_key[key] = row["extras"]
    measured_keys = sorted(set(measured_keys))

    discovered, dup_problems = discover_shard_run_records(shards_dir)
    retried = sorted(
        f"{suite}/{case} (attempt-{att})"
        for (suite, case), (att, _p) in discovered.items()
        if att > 1
    )

    missing_records: list[str] = []
    invalid_records: list[str] = []
    validated_cases = 0
    totals: dict[str, int] = {
        "runtime_overrides": 0,
        "internal_write_notes": 0,
        "internal_write_events": 0,
        "provenance_keys": 0,
        "provenance_events": 0,
        "warnings_emitted": 0,
        "warnings_acknowledged": 0,
    }
    by_suite: dict[str, dict[str, int]] = {}

    for suite, case in measured_keys:
        label = f"{suite}/{case}"
        found = discovered.get((suite, case))
        if found is None:
            if require_all_measured:
                missing_records.append(f"{label}: missing run_record.json")
            continue
        _attempt, rr_path = found
        try:
            payload = json.loads(rr_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            invalid_records.append(
                f"{label}: failed to parse run_record.json: {exc}"
            )
            continue
        errs, stats = validate_run_record(payload, label=label)
        if errs:
            invalid_records.extend(errs)
            continue
        norm_rr_extras: dict[str, str | None] | None = None
        if "extras" in payload:
            rr_ext_errs: list[str] = []
            norm_rr_extras = _validate_extras_block(
                payload["extras"], label, rr_ext_errs
            )
        if rust_extras_mode:
            if norm_rr_extras is None:
                invalid_records.append(
                    f"{label}: missing required 'extras' block for "
                    "rust_extras run"
                )
                continue
            if norm_rr_extras["language"] not in ("rust", "none"):
                invalid_records.append(
                    f"{label}: rust_extras run forbids "
                    f"extras.language={norm_rr_extras['language']!r}"
                )
                continue
        if (suite, case) in row_extras_by_key:
            row_ext_errs: list[str] = []
            norm_row_extras = _validate_extras_block(
                row_extras_by_key[(suite, case)],
                f"{label} (case row)",
                row_ext_errs,
            )
            if row_ext_errs or norm_row_extras is None:
                invalid_records.extend(row_ext_errs)
                continue
            if norm_rr_extras is not None and norm_rr_extras != norm_row_extras:
                invalid_records.append(
                    f"{label}: run_record extras {norm_rr_extras!r} != "
                    f"case row extras {norm_row_extras!r}"
                )
                continue
        validated_cases += 1
        s_bucket = by_suite.setdefault(
            suite,
            {
                "cases": 0,
                "runtime_overrides": 0,
                "internal_write_notes": 0,
                "internal_write_events": 0,
                "provenance_events": 0,
            },
        )
        s_bucket["cases"] += 1
        for k, v in stats.items():
            totals[k] += v
            if k in s_bucket:
                s_bucket[k] += v

    expected_errs: list[str] = []
    if expected_cases is not None and not partial_shards:
        if len(measured_keys) < expected_cases:
            expected_errs.append(
                f"measured cases ({len(measured_keys)}) < expected_cases "
                f"({expected_cases})"
            )

    static_violations: list[str] = []
    if check_static_writes:
        root = repo_root if repo_root is not None else _default_repo_root()
        static_violations = check_zero_unrecorded_writes(root)

    prov_summary: dict[str, Any] = {
        "validated_cases": validated_cases,
        "by_suite": {k: by_suite[k] for k in sorted(by_suite)},
        **totals,
    }
    return RunRecordGateResult(
        measured_cases=len(measured_keys),
        validated_cases=validated_cases,
        expected_cases=expected_cases,
        partial_shards=partial_shards,
        missing_shards=missing_shards,
        untested_cases=untested_cases,
        retried_cases=tuple(retried),
        missing_records=tuple(sorted(missing_records)),
        invalid_records=tuple(sorted(invalid_records)),
        duplicate_records=tuple(sorted(dup_problems)),
        expected_count_errors=tuple(expected_errs),
        static_write_violations=tuple(static_violations),
        static_check_ran=check_static_writes,
        provenance_summary=prov_summary,
    )


def render_markdown_summary(result: RunRecordGateResult) -> str:
    """Format a concise Markdown summary of the run-record gate."""
    status = "PASS" if result.ok else "FAIL"
    ps = result.provenance_summary
    lines = [
        f"## Run-Record Gate: {status}",
        "",
        f"- **Measured cases**: `{result.measured_cases}`",
        f"- **Validated `run_record.json` files**: `{result.validated_cases}`",
    ]
    if result.expected_cases is not None:
        note = " (deferred: partial shards)" if result.partial_shards else ""
        lines.append(
            f"- **Expected cases floor**: `{result.expected_cases}`{note}"
        )
    lines.extend(
        [
            f"- **Runtime overrides (`CFG-RTW-001/002`)**: "
            f"`{ps['runtime_overrides']}`",
            f"- **Internal write notes (`CFG-RTW-003`)**: "
            f"`{ps['internal_write_notes']}` "
            f"(`{ps['internal_write_events']}` events)",
            f"- **Provenance keys / events**: "
            f"`{ps['provenance_keys']}` / `{ps['provenance_events']}`",
            f"- **Retried cases (attempt > 1)**: `{len(result.retried_cases)}`",
            f"- **Static zero-unrecorded-write check**: "
            f"`{'ran' if result.static_check_ran else 'skipped'}` "
            f"(`{len(result.static_write_violations)}` violations)",
        ]
    )
    sections = [
        ("Missing run records", result.missing_records),
        ("Invalid run records", result.invalid_records),
        ("Duplicate run records", result.duplicate_records),
        ("Expected-count failures", result.expected_count_errors),
        ("Static unrecorded-write violations", result.static_write_violations),
    ]
    for title, items in sections:
        if items:
            lines.extend(["", f"### {title}", ""])
            lines.extend(f"- `{item}`" for item in items)
    return "\n".join(lines) + "\n"


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spyres.testing.harness.run_record_gate",
        description=(
            "Validate per-case spyres-run-record/1 artifacts and static "
            "FrozenControls immutability invariants (#1815)."
        ),
    )
    parser.add_argument(
        "--shards-dir",
        required=True,
        help="Directory holding downloaded shard artifact subdirectories.",
    )
    parser.add_argument(
        "--harness-json",
        required=True,
        help="Path to merged case_table.json harness report.",
    )
    parser.add_argument(
        "--expected-cases",
        type=int,
        default=None,
        help=(
            "Minimum executed case count required when missing_shards and "
            "untested_cases are empty."
        ),
    )
    parser.add_argument(
        "--require-all-measured",
        action="store_true",
        help="Fail when any executed case is missing run_record.json.",
    )
    parser.add_argument(
        "--check-zero-unrecorded-writes",
        action="store_true",
        help="Statically audit crates/ for FrozenControls write bypasses.",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Repository root for --check-zero-unrecorded-writes.",
    )
    parser.add_argument("--markdown-out", default=None)
    parser.add_argument("--json-out", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning ``0`` on clean gate pass, ``1`` on failure."""
    ns = _build_arg_parser().parse_args(argv)
    root = (
        pathlib.Path(ns.repo_root).resolve()
        if ns.repo_root
        else _default_repo_root()
    )
    result = verify_run_record_gate(
        pathlib.Path(ns.shards_dir).resolve(),
        pathlib.Path(ns.harness_json).resolve(),
        expected_cases=ns.expected_cases,
        require_all_measured=bool(ns.require_all_measured),
        check_static_writes=bool(ns.check_zero_unrecorded_writes),
        repo_root=root,
    )
    md = render_markdown_summary(result)
    print(md, end="")
    if ns.markdown_out:
        out_md = pathlib.Path(ns.markdown_out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if ns.json_out:
        out_json = pathlib.Path(ns.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
