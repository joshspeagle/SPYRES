#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate, stage, and record overlays for the ``ladder-overlay`` workflow.

Hosted ladder/overlay runs evaluate accuracy only (wall times are not
comparable to local pinned measurements). Free-text workflow inputs reach this
script only through environment variables or CLI arguments, never through shell
interpolation.

Subcommands:

``plan``
    Reads ``CASE``, ``OVERLAYS_JSON``, ``BASE_OVERLAY_JSON``,
    ``PHOTO_RESTART_MODEL``, ``TARGET_INLIST``, ``TIMEOUT_SEC``,
    ``MAX_RSS_GB``, ``WRITE_PROFILES``, ``KEEP_ARTIFACTS``,
    ``RESPECT_INTERVALS``,
    ``ALLOW_UNSUPPORTED_CONTROLS``, ``ALLOW_MAX_MODEL_NUMBER``, and
    ``HISTORY_INTERVAL_ONE`` from the environment, validates them fail-closed,
    and appends workflow outputs (including the JSON job matrix) to
    ``--github-output``.

``prepare``
    Copies ``$MESA_DIR/<suite>/test_suite/<case>`` into ``--overlay-root``
    without mutating ``$MESA_DIR``, patches the resolved target inlist within
    the allowed namelist sections (``&star_job``, ``&eos``, ``&kap``,
    ``&controls``), writes ``overlay_record.json`` with exact applied values
    and SHA-256 digests, and prints a summary (optionally appended to
    ``--step-summary``).

``find-photo``
    Finds the unique saved photo matching ``--model N`` under ``--photo-dir``
    and prints its path to stdout.

``check-result``
    Parses the final ``spyres trace`` summary line in ``--run-log``, checks
    the termination code against ``case_manifest.toml``, writes
    ``result.json``, appends a Markdown ``### Run Result`` section to
    ``--step-summary``, and exits nonzero if the run failed or stopped early.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import sys
import tomllib
from collections.abc import Mapping

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from case_run_inputs import (
    HEADROOM_MIN,
    MAX_JOB_MIN,
    MAX_RSS_LIMIT_GB,
    MAX_TIMEOUT_SEC,
    InputError,
    case_budget_table,
    manifest_keys,
)

SCHEMA = "spyres-ladder-overlay/1"
RESULT_SCHEMA = "spyres-ladder-result/1"
STAR_SECTIONS: tuple[str, ...] = ("star_job", "eos", "kap", "controls")
BINARY_SECTIONS: tuple[str, ...] = ("binary_job", "binary_controls")
ALLOWED_SECTIONS: tuple[str, ...] = STAR_SECTIONS
ALLOWED_BINARY_SECTIONS: tuple[str, ...] = STAR_SECTIONS + BINARY_SECTIONS
MAX_POINTS = 16
MAX_EXTRA_COLUMNS = 32
DEFAULT_MAX_RSS_GB = 5.5

# Active default column declarations from MESA 26.4.1 (used as fallback when a
# case omits a local history_columns.list / profile_columns.list and $MESA_DIR
# does not ship star/defaults/<name>).
_DEFAULT_STAR_PROFILE_COLUMNS: tuple[str, ...] = (
    "zone",
    "mass",
    "logR",
    "logT",
    "logRho",
    "logP",
    "x_mass_fraction_H",
    "y_mass_fraction_He",
    "z_mass_fraction_metals",
    "pp",
    "cno",
    "tri_alpha",
)
_DEFAULT_STAR_HISTORY_COLUMNS: tuple[str, ...] = (
    "model_number",
    "num_zones",
    "star_age",
    "log_dt",
    "star_mass",
    "log_xmstar",
    "log_abs_mdot",
    "mass_conv_core",
    "conv_mx1_top",
    "conv_mx1_bot",
    "conv_mx2_top",
    "conv_mx2_bot",
    "mx1_top",
    "mx1_bot",
    "mx2_top",
    "mx2_bot",
    "log_power_nuc_burn",
    "power_nuc_burn",
    "log_LH",
    "log_LHe",
    "log_LZ",
    "log_Lnuc",
    "Lnuc",
    "pp",
    "cno",
    "tri_alpha",
    "epsnuc_M_1",
    "epsnuc_M_2",
    "epsnuc_M_3",
    "epsnuc_M_4",
    "epsnuc_M_5",
    "epsnuc_M_6",
    "epsnuc_M_7",
    "epsnuc_M_8",
    "he_core_mass",
    "co_core_mass",
    "one_core_mass",
    "fe_core_mass",
    "neutron_rich_core_mass",
    "log_Teff",
    "log_L",
    "log_R",
    "log_g",
    "v_div_csound_surf",
    "log_cntr_P",
    "log_cntr_Rho",
    "log_cntr_T",
    "center_mu",
    "center_ye",
    "center_abar",
    "center h1",
    "center he4",
    "center c12",
    "center o16",
    "surface c12",
    "surface o16",
    "total_mass h1",
    "total_mass he4",
    "num_retries",
    "num_iters",
)

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*")
_LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}")
_INLIST_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_COL_HEAD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_COL_ARG_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*")
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\(\d+(?:,\d+)*\))?")
_SAFE_STR_RE = re.compile(r"[A-Za-z0-9_.+*/:-]+")
_EIGFUNC_NAME_RE = re.compile(r"eigfunc\.-?\d+\.dat")
_SECTION_START_RE = re.compile(r"^\s*&([A-Za-z_][A-Za-z0-9_]*)\b(.*)$")
_ASSIGN_RE = re.compile(
    r"^(\s*)([A-Za-z_][A-Za-z0-9_]*(?:\(\d+(?:,\d+)*\))?)(\s*=\s*)(.*)$"
)
_DO_ONE_RE = re.compile(r"^\s*do_one\s+(['\"]?)([A-Za-z0-9_.-]+)\1(?:\s|$)")
_EXTRA_INLIST_RE = re.compile(
    r"^\s*extra_([a-z_]+)_inlist_name\s*\(\s*1\s*\)\s*=\s*"
    r"['\"]([A-Za-z0-9_.-]+)['\"]",
    re.IGNORECASE,
)
_INLIST_NAMES_RE = re.compile(
    r"^\s*inlist_names\s*\(\s*([12])\s*\)\s*=\s*['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)
_EVOLVE_BOTH_RE = re.compile(
    r"^\s*evolve_both_stars\s*=\s*\.(true|false)\.",
    re.IGNORECASE,
)
_READ_EXTRA_RE = re.compile(
    r"^\s*read_extra_([a-z_]+)_inlist(?:\s*\(\s*\d+\s*\))?\s*=\s*\.true\.",
    re.IGNORECASE,
)
_PHOTO_RE = re.compile(r"^x(\d+)$")
_TRACE_SUMMARY_RE = re.compile(
    r"^suite=(\S+)\s+case=(\S+)\s+status=(\S+)\s+term=(.+?)\s+"
    r"steps=(\S+)\s+retries=(\S+)\b"
)

OverlayMap = dict[str, dict[str, bool | int | float | str]]


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    out: dict[str, object] = {}
    seen_lower: dict[str, str] = {}
    for key, val in pairs:
        low = key.lower()
        if low in seen_lower:
            raise InputError(
                f"duplicate JSON key (case-insensitive): "
                f"{seen_lower[low]!r} and {key!r}"
            )
        seen_lower[low] = key
        out[key] = val
    return out


def _loads_strict_json(raw: str, *, label: str) -> object:
    try:
        return json.loads(raw, object_pairs_hook=_reject_duplicate_json_keys)
    except json.JSONDecodeError as exc:
        raise InputError(f"invalid JSON in {label}: {exc}") from exc


def _parse_bool_env(
    env: Mapping[str, str], name: str, *, default: bool
) -> bool:
    raw = env.get(name, "").strip().lower()
    if not raw:
        return default
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise InputError(f"bad boolean for {name}: {raw!r}")


def _validate_case(raw: str, known: set[tuple[str, str]]) -> tuple[str, str]:
    tok = raw.strip()
    suite, sep, case = tok.partition("/")
    if not sep or not _NAME_RE.fullmatch(suite) or not _NAME_RE.fullmatch(case):
        raise InputError(f"case must be suite/case, got {raw!r}")
    if (suite, case) not in known:
        raise InputError(f"{tok!r} is not in the case manifest")
    return suite, case


def _allowed_sections_for_suite(suite: str) -> tuple[str, ...]:
    if suite == "binary":
        return ALLOWED_BINARY_SECTIONS
    return STAR_SECTIONS


def _validate_overlay_mapping(
    raw: object,
    *,
    label: str,
    suite: str = "star",
) -> OverlayMap:
    if not isinstance(raw, Mapping):
        raise InputError(
            f"{label} must be a JSON object mapping namelist section to keys"
        )
    allowed_sections = _allowed_sections_for_suite(suite)
    out: OverlayMap = {}
    for raw_sec, raw_items in raw.items():
        if not isinstance(raw_sec, str):
            raise InputError(f"{label}: section name must be a string")
        sec = raw_sec.strip().lower()
        if sec not in allowed_sections:
            raise InputError(
                f"{label}: section {raw_sec!r} is not allowed for suite "
                f"{suite!r} (allowed: {', '.join(allowed_sections)})"
            )
        if not isinstance(raw_items, Mapping):
            raise InputError(
                f"{label}.{sec} must be a JSON object of key/value overrides"
            )
        sec_out: dict[str, bool | int | float | str] = out.setdefault(sec, {})
        seen_lower = {k.lower() for k in sec_out}
        for raw_key, val in raw_items.items():
            if not isinstance(raw_key, str) or not _KEY_RE.fullmatch(raw_key):
                raise InputError(
                    f"{label}.{sec}: invalid namelist key {raw_key!r}"
                )
            key_low = raw_key.lower()
            if key_low in seen_lower:
                raise InputError(f"{label}.{sec}: duplicate key {raw_key!r}")
            _format_fortran_value(val, context=f"{label}.{sec}.{raw_key}")
            seen_lower.add(key_low)
            sec_out[raw_key] = val
    return out


def _format_fortran_value(value: object, *, context: str) -> str:
    """Format a validated JSON scalar as a Fortran namelist literal."""
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InputError(f"{context}: non-finite float {value!r}")
        text = repr(value).replace("e", "d").replace("E", "d")
        if "d" not in text:
            text = f"{text}d0"
        return text
    if isinstance(value, str):
        if not value or any(
            ch in value for ch in ("\n", "\r", "\0", "!", "/", "&")
        ):
            raise InputError(
                f"{context}: unsafe or empty string value {value!r}"
            )
        if value.startswith("'") and value.endswith("'") and len(value) >= 2:
            inner = value[1:-1]
            if "'" in inner:
                raise InputError(
                    f"{context}: unescaped quote in string {value!r}"
                )
            return value
        if _SAFE_STR_RE.fullmatch(value):
            return f"'{value}'"
        raise InputError(f"{context}: unsupported string literal {value!r}")
    raise InputError(
        f"{context}: unsupported value type {type(value).__name__} "
        "(expected bool, int, float, or str)"
    )


def _merge_overlays(
    base: OverlayMap,
    override: OverlayMap,
    *,
    label: str,
) -> OverlayMap:
    """Merge ``base`` and ``override`` overlays, rejecting key conflicts."""
    merged: OverlayMap = {sec: dict(items) for sec, items in base.items()}
    for sec, items in override.items():
        target = merged.setdefault(sec, {})
        existing_lower = {k.lower(): k for k in target}
        for key, val in items.items():
            if key.lower() in existing_lower:
                prev = existing_lower[key.lower()]
                raise InputError(
                    f"{label}.{sec}: key {key!r} conflicts with base overlay "
                    f"key {prev!r}"
                )
            target[key] = val
            existing_lower[key.lower()] = key
    return {sec: merged[sec] for sec in sorted(merged) if merged[sec]}


def _canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_target_inlist_name(raw: str) -> str:
    name = raw.strip()
    if not name:
        return ""
    if (
        not _INLIST_NAME_RE.fullmatch(name)
        or ".." in name
        or "/" in name
        or "\\" in name
    ):
        raise InputError(f"target_inlist must be a plain filename, got {raw!r}")
    return name


def _parse_extra_columns(raw: str, *, label: str) -> list[str]:
    """Validate comma- or newline-separated MESA columns-list entries.

    Refuses path traversal, ``include`` directives, comments, quotes, and
    shell metacharacters so untrusted inputs cannot read arbitrary files or
    inject non-column directives.
    """
    text = raw.strip()
    if not text:
        return []
    entries = re.split(r"[,\n]+", text)
    out: list[str] = []
    seen_lower: set[str] = set()
    for item in entries:
        cleaned = item.strip()
        if not cleaned:
            continue
        if any(
            bad in cleaned
            for bad in (
                "..",
                "/",
                "\\",
                "!",
                "'",
                '"',
                ";",
                "&",
                "\0",
                "\r",
                "$",
                "`",
                "*",
                "?",
            )
        ):
            raise InputError(
                f"{label}: unsafe character or path token in column {cleaned!r}"
            )
        tokens = cleaned.split()
        if not (1 <= len(tokens) <= 3):
            raise InputError(
                f"{label}: expected 1..3 tokens per column entry, "
                f"got {cleaned!r}"
            )
        head = tokens[0]
        if head.lower() == "include":
            raise InputError(
                f"{label}: 'include' directives are forbidden in extra columns"
            )
        if not _COL_HEAD_RE.fullmatch(head):
            raise InputError(
                f"{label}: invalid column identifier {head!r} in {cleaned!r}"
            )
        for arg in tokens[1:]:
            if not _COL_ARG_RE.fullmatch(arg):
                raise InputError(
                    f"{label}: invalid column argument {arg!r} in {cleaned!r}"
                )
        normalized = " ".join(tokens)
        low = normalized.lower()
        if low in seen_lower:
            raise InputError(
                f"{label}: duplicate extra column entry {normalized!r}"
            )
        seen_lower.add(low)
        out.append(normalized)
    if len(out) > MAX_EXTRA_COLUMNS:
        raise InputError(
            f"{label}: {len(out)} columns requested; at most "
            f"{MAX_EXTRA_COLUMNS} allowed"
        )
    return out


def _load_extra_columns_json(raw: str, *, label: str) -> list[str]:
    """Parse a JSON array of validated column lines (from ``plan`` outputs)."""
    text = raw.strip()
    if not text:
        return []
    parsed = _loads_strict_json(text, label=label)
    if not isinstance(parsed, list) or not all(
        isinstance(x, str) for x in parsed
    ):
        raise InputError(f"{label} must be a JSON array of strings")
    return _parse_extra_columns("\n".join(parsed), label=label)


def _append_extra_columns(
    *,
    dst_case: pathlib.Path,
    src_root: pathlib.Path,
    list_name: str,
    columns: list[str],
) -> dict[str, object]:
    """Append validated extra column lines to a temp copy of ``list_name``.

    When ``dst_case / list_name`` is absent (so MESA would otherwise read its
    default column list), seeds the temp file from
    ``$MESA_DIR/star/defaults/<list_name>`` (falling back to the embedded
    MESA 26.4.1 active column list) before appending, so default columns are
    never dropped.
    """
    if list_name not in ("history_columns.list", "profile_columns.list"):
        raise InputError(f"unsupported columns list name: {list_name!r}")
    target = dst_case / list_name
    if target.is_symlink() or target.exists():
        orig_bytes = target.read_bytes()
        base_text = orig_bytes.decode("utf-8")
        seeded_from = "case"
        if target.is_symlink():
            target.unlink()
    else:
        orig_bytes = b""
        mesa_default = src_root / "star" / "defaults" / list_name
        if mesa_default.is_file():
            base_text = mesa_default.read_text(encoding="utf-8")
            seeded_from = "mesa_defaults"
        else:
            fallback = (
                _DEFAULT_STAR_HISTORY_COLUMNS
                if list_name == "history_columns.list"
                else _DEFAULT_STAR_PROFILE_COLUMNS
            )
            base_text = "\n".join(fallback) + "\n"
            seeded_from = "embedded_defaults"

    sep = "" if (not base_text or base_text.endswith("\n")) else "\n"
    appended_block = (
        "! extra columns appended by ladder_overlay\n"
        + "\n".join(columns)
        + "\n"
    )
    patched_text = base_text + sep + appended_block
    patched_bytes = patched_text.encode("utf-8")
    target.write_bytes(patched_bytes)
    file_diff = "".join(
        difflib.unified_diff(
            base_text.splitlines(keepends=True),
            patched_text.splitlines(keepends=True),
            fromfile=f"a/{list_name}",
            tofile=f"b/{list_name}",
        )
    )
    return {
        "path": list_name,
        "seeded_from": seeded_from,
        "added_columns": list(columns),
        "original_sha256": _sha256_bytes(orig_bytes),
        "patched_sha256": _sha256_bytes(patched_bytes),
        "unified_diff": file_diff,
    }


def plan(env: Mapping[str, str], root: pathlib.Path) -> dict[str, str]:
    """Validate workflow inputs and return outputs for ``$GITHUB_OUTPUT``.

    Args:
        env: Mapping containing workflow inputs as environment variables.
        root: Repository root containing ``benchmarks/history_harness/``.

    Returns:
        Dictionary of output keys to string values.

    Raises:
        InputError: If any input is missing, malformed, or violates policy.
    """
    suite, case = _validate_case(env.get("CASE", ""), manifest_keys(root))
    raw_photo = env.get("PHOTO_RESTART_MODEL", "").strip()
    photo_model: int | None = None
    if raw_photo:
        if suite != "star":
            raise InputError(
                "photo_restart_model is supported for the 'star' suite only"
            )
        try:
            photo_model = int(raw_photo)
        except ValueError as exc:
            raise InputError(f"bad photo_restart_model: {raw_photo!r}") from exc
        if photo_model < 1:
            raise InputError("photo_restart_model must be >= 1")

    target_inlist = _validate_target_inlist_name(env.get("TARGET_INLIST", ""))
    history_interval_one = _parse_bool_env(
        env, "HISTORY_INTERVAL_ONE", default=True
    )
    write_profiles = _parse_bool_env(env, "WRITE_PROFILES", default=False)
    keep_artifacts = _parse_bool_env(env, "KEEP_ARTIFACTS", default=False)
    respect_intervals = _parse_bool_env(env, "RESPECT_INTERVALS", default=True)
    allow_unsupported = _parse_bool_env(
        env, "ALLOW_UNSUPPORTED_CONTROLS", default=False
    )
    allow_max_model_number = _parse_bool_env(
        env, "ALLOW_MAX_MODEL_NUMBER", default=False
    )
    extra_history_cols = _parse_extra_columns(
        env.get("EXTRA_HISTORY_COLUMNS", ""), label="extra_history_columns"
    )
    extra_profile_cols = _parse_extra_columns(
        env.get("EXTRA_PROFILE_COLUMNS", ""), label="extra_profile_columns"
    )

    raw_base = env.get("BASE_OVERLAY_JSON", "").strip()
    base_overlay: OverlayMap = {}
    if raw_base:
        parsed_base = _loads_strict_json(raw_base, label="base_overlay_json")
        base_overlay = _validate_overlay_mapping(
            parsed_base, label="base_overlay_json", suite=suite
        )

    if history_interval_one:
        hi_sections = (
            ("binary_controls", "controls")
            if suite == "binary"
            else ("controls",)
        )
        for hi_sec in hi_sections:
            sec_map = base_overlay.get(hi_sec, {})
            hi_keys = [k for k in sec_map if k.lower() == "history_interval"]
            if hi_keys:
                if sec_map[hi_keys[0]] != 1:
                    raise InputError(
                        "history_interval_one=true conflicts with "
                        f"base_overlay_json.{hi_sec}.{hi_keys[0]}="
                        f"{sec_map[hi_keys[0]]!r}"
                    )
            else:
                base_overlay.setdefault(hi_sec, {})["history_interval"] = 1

    raw_overlays = env.get("OVERLAYS_JSON", "").strip()
    if not raw_overlays:
        raise InputError("overlays_json is empty")
    parsed_overlays = _loads_strict_json(raw_overlays, label="overlays_json")
    if not isinstance(parsed_overlays, list) or not parsed_overlays:
        raise InputError("overlays_json must be a non-empty JSON array")
    if len(parsed_overlays) > MAX_POINTS:
        raise InputError(
            f"overlays_json has {len(parsed_overlays)} points; "
            f"at most {MAX_POINTS} allowed"
        )

    raw_timeout = env.get("TIMEOUT_SEC", "").strip()
    raw_rss = env.get("MAX_RSS_GB", "").strip()
    try:
        timeout_override = int(raw_timeout) if raw_timeout else None
        max_rss_gb = float(raw_rss) if raw_rss else DEFAULT_MAX_RSS_GB
    except ValueError as exc:
        raise InputError(f"bad numeric input: {exc}") from exc
    if timeout_override is not None and not (
        1 <= timeout_override <= MAX_TIMEOUT_SEC
    ):
        raise InputError(f"timeout_sec must be in 1..{MAX_TIMEOUT_SEC}")
    if not (
        math.isfinite(max_rss_gb) and 0.5 <= max_rss_gb <= MAX_RSS_LIMIT_GB
    ):
        raise InputError(f"max_rss_gb must be in 0.5..{MAX_RSS_LIMIT_GB}")

    if timeout_override is None:
        budgets = case_budget_table(root)
        timeout_sec = budgets.get((suite, case))
        if timeout_sec is None:
            raise InputError(
                f"{suite}/{case} has no row in case_budgets.toml; "
                "give timeout_sec"
            )
    else:
        timeout_sec = timeout_override
    job_minutes = min(MAX_JOB_MIN, math.ceil(timeout_sec / 60) + HEADROOM_MIN)

    seen_labels: set[str] = set()
    include: list[dict[str, object]] = []
    for idx, item in enumerate(parsed_overlays, start=1):
        if not isinstance(item, Mapping):
            raise InputError(f"overlays_json[{idx}] must be an object")
        allowed_item_keys = {"label", "overlay"}
        extra_keys = sorted(set(item) - allowed_item_keys)
        if extra_keys:
            raise InputError(
                f"overlays_json[{idx}] has unexpected keys: {extra_keys}"
            )
        if "overlay" not in item:
            raise InputError(f"overlays_json[{idx}] missing 'overlay'")
        raw_label = item.get("label")
        if raw_label is None:
            label = f"p{idx:02d}"
        elif isinstance(raw_label, str) and _LABEL_RE.fullmatch(raw_label):
            label = raw_label
        else:
            raise InputError(
                f"overlays_json[{idx}].label must match "
                f"{_LABEL_RE.pattern!r}, got {raw_label!r}"
            )
        if label in seen_labels:
            raise InputError(f"duplicate overlay label: {label!r}")
        seen_labels.add(label)

        point_overlay = _validate_overlay_mapping(
            item["overlay"],
            label=f"overlays_json[{idx}].overlay",
            suite=suite,
        )
        merged = _merge_overlays(base_overlay, point_overlay, label=label)
        if not merged:
            raise InputError(f"overlays_json[{idx}] produces an empty overlay")
        include.append(
            {
                "id": f"{suite}-{case}-{label}",
                "label": label,
                "suite": suite,
                "case": case,
                "overlay_json": _canonical_json(merged),
                "timeout_sec": timeout_sec,
                "job_minutes": job_minutes,
            }
        )

    return {
        "matrix": json.dumps({"include": include}, separators=(",", ":")),
        "suite": suite,
        "case": case,
        "photo_restart_model": "" if photo_model is None else str(photo_model),
        "target_inlist": target_inlist,
        "history_interval_one": "true" if history_interval_one else "false",
        "write_profiles": "true" if write_profiles else "false",
        "keep_artifacts": "true" if keep_artifacts else "false",
        "respect_intervals": "true" if respect_intervals else "false",
        "allow_unsupported_controls": (
            "true" if allow_unsupported else "false"
        ),
        "allow_max_model_number": (
            "true" if allow_max_model_number else "false"
        ),
        "extra_history_columns_json": _canonical_json(extra_history_cols),
        "extra_profile_columns_json": _canonical_json(extra_profile_cols),
        "timeout_sec": str(timeout_sec),
        "job_minutes": str(job_minutes),
        "max_rss_gb": str(max_rss_gb),
    }


def _strip_fortran_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "!" and not in_sq and not in_dq:
            return line[:idx]
    return line


def _resolve_target_inlist(
    case_dir: pathlib.Path,
    explicit: str,
    *,
    allowed_sections: tuple[str, ...] = STAR_SECTIONS,
) -> pathlib.Path:
    """Resolve the target namelist file inside ``case_dir``."""
    if explicit:
        cand = case_dir / _validate_target_inlist_name(explicit)
        if not cand.is_file():
            raise InputError(f"target inlist not found: {cand}")
        return cand

    rn_path = case_dir / "rn"
    do_one_inlists: list[str] = []
    if rn_path.is_file():
        for line in rn_path.read_text(encoding="utf-8").splitlines():
            stripped = line.split("#", 1)[0]
            match = _DO_ONE_RE.match(stripped)
            if match:
                do_one_inlists.append(match.group(2))
    if do_one_inlists:
        candidate_name = do_one_inlists[-1]
    elif (case_dir / "inlist_project").is_file():
        candidate_name = "inlist_project"
    elif (case_dir / "inlist").is_file():
        candidate_name = "inlist"
    else:
        raise InputError(
            f"cannot infer target inlist in {case_dir}; pass target_inlist"
        )

    cand = case_dir / candidate_name
    if not cand.is_file():
        raise InputError(f"inferred target inlist not found: {cand}")

    # Follow one header hop (e.g. inlist_1.3M_ms_high_Z_header ->
    # inlist_1.3M_ms_high_Z, or binary inlist -> inlist_project) when
    # extra_*_inlist_name(1) names a single file for the allowed sections.
    extras: set[str] = set()
    for raw_line in cand.read_text(encoding="utf-8").splitlines():
        code = _strip_fortran_comment(raw_line)
        match = _EXTRA_INLIST_RE.match(code)
        if match and match.group(1).lower() in allowed_sections:
            extras.add(match.group(2))
    if len(extras) == 1:
        extra_name = _validate_target_inlist_name(next(iter(extras)))
        next_cand = case_dir / extra_name
        if not next_cand.is_file():
            raise InputError(
                f"header {cand.name} points to missing inlist {next_cand}"
            )
        return next_cand
    if len(extras) > 1:
        raise InputError(
            f"header {cand.name} references multiple extra inlists "
            f"{sorted(extras)}; pass target_inlist explicitly"
        )
    return cand


def _resolve_binary_star_inlists(
    case_dir: pathlib.Path,
    project_path: pathlib.Path,
    binary_overlay: OverlayMap,
) -> list[pathlib.Path]:
    """Resolve evolved star inlist paths from a binary project inlist."""
    inlist_names: dict[int, str] = {}
    evolve_both = False
    cur_sec: str | None = None
    for raw_line in project_path.read_text(encoding="utf-8").splitlines():
        code = _strip_fortran_comment(raw_line)
        if cur_sec is None:
            sec_match = _SECTION_START_RE.match(code)
            if sec_match:
                sec = sec_match.group(1).lower()
                if not re.search(r"(?:^|\s)/(?:\s|$)", sec_match.group(2)):
                    cur_sec = sec
            continue
        if re.match(r"^\s*/(?:\s|$)", code):
            cur_sec = None
            continue
        if cur_sec != "binary_job":
            continue
        name_match = _INLIST_NAMES_RE.match(code)
        if name_match:
            slot = int(name_match.group(1))
            inlist_names[slot] = _validate_target_inlist_name(
                name_match.group(2)
            )
            continue
        both_match = _EVOLVE_BOTH_RE.match(code)
        if both_match:
            evolve_both = both_match.group(1).lower() == "true"

    bj_ov = binary_overlay.get("binary_job", {})
    for key, val in bj_ov.items():
        if key.lower() == "evolve_both_stars" and isinstance(val, bool):
            evolve_both = val

    star_slots = (1, 2) if evolve_both else (1,)
    resolved: list[pathlib.Path] = []
    for slot in star_slots:
        fname = inlist_names.get(slot, f"inlist{slot}")
        if not fname:
            continue
        cand = case_dir / _validate_target_inlist_name(fname)
        if not cand.is_file():
            raise InputError(
                f"{project_path.name}: inlist_names({slot}) points to "
                f"missing star inlist {cand}"
            )
        if cand not in resolved:
            resolved.append(cand)
    return resolved


def _apply_overlay_to_inlist(
    text: str,
    overlay: OverlayMap,
    *,
    inlist_name: str,
) -> tuple[str, dict[str, dict[str, str]]]:
    """Patch Fortran namelist sections inside ``text``.

    Args:
        text: Original inlist content.
        overlay: Validated mapping of ``section -> {key: value}``.
        inlist_name: File name for error reporting.

    Returns:
        Tuple ``(patched_text, rendered_assignments)`` where
        ``rendered_assignments`` maps ``section -> {key: fortran_literal}``.

    Raises:
        InputError: If a target section is missing, redirects via
            ``read_extra_<section>_inlist``, or contains duplicate keys.
    """
    rendered: dict[str, dict[str, str]] = {
        sec: {
            key: _format_fortran_value(
                val, context=f"{inlist_name}.{sec}.{key}"
            )
            for key, val in items.items()
        }
        for sec, items in overlay.items()
        if items
    }
    if not rendered:
        raise InputError("overlay has no assignments to apply")

    lines = text.splitlines(keepends=True)
    # Locate exact line spans [start, end] for each namelist section.
    spans: dict[str, tuple[int, int]] = {}
    cur_sec: str | None = None
    cur_start = -1
    for idx, raw_line in enumerate(lines):
        code = _strip_fortran_comment(raw_line)
        if cur_sec is None:
            match = _SECTION_START_RE.match(code)
            if match:
                sec = match.group(1).lower()
                if sec in spans:
                    raise InputError(
                        f"{inlist_name}: duplicate namelist section &{sec}"
                    )
                cur_sec = sec
                cur_start = idx
                rest = match.group(2)
                if re.search(r"(?:^|\s)/(?:\s|$)", rest):
                    spans[sec] = (cur_start, idx)
                    cur_sec = None
        else:
            if re.match(r"^\s*/(?:\s|$)", code):
                spans[cur_sec] = (cur_start, idx)
                cur_sec = None
    if cur_sec is not None:
        raise InputError(
            f"{inlist_name}: unterminated namelist section &{cur_sec}"
        )

    missing_sections = sorted(set(rendered) - set(spans))
    if missing_sections:
        raise InputError(
            f"{inlist_name}: missing namelist section(s): "
            f"{', '.join(f'&{s}' for s in missing_sections)}"
        )

    # Apply patches from bottom to top so line indices remain valid.
    for sec in sorted(rendered, key=lambda s: spans[s][0], reverse=True):
        start, end = spans[sec]
        if start == end:
            raise InputError(
                f"{inlist_name}: single-line &{sec} ... / is not supported; "
                "split section across lines"
            )
        sec_items = rendered[sec]
        wanted_lower = {k.lower(): (k, v) for k, v in sec_items.items()}
        hits: dict[str, list[int]] = {k_low: [] for k_low in wanted_lower}
        for idx in range(start + 1, end):
            code = _strip_fortran_comment(lines[idx])
            if _READ_EXTRA_RE.match(code):
                raise InputError(
                    f"{inlist_name}: &{sec} redirects via read_extra_*_inlist; "
                    "pass the concrete target_inlist"
                )
            assign = _ASSIGN_RE.match(code)
            if assign:
                k_low = assign.group(2).lower()
                if k_low in hits:
                    hits[k_low].append(idx)

        dupes = sorted(
            wanted_lower[k_low][0]
            for k_low, idxs in hits.items()
            if len(idxs) > 1
        )
        if dupes:
            raise InputError(
                f"{inlist_name}: duplicate existing key(s) in &{sec}: {dupes}"
            )

        to_append: list[str] = []
        for k_low, (orig_key, lit) in wanted_lower.items():
            if hits[k_low]:
                idx = hits[k_low][0]
                raw_line = lines[idx]
                eol = "\n" if raw_line.endswith("\n") else ""
                body = raw_line[:-1] if eol else raw_line
                code = _strip_fortran_comment(body)
                comment = body[len(code) :]
                assign = _ASSIGN_RE.match(code)
                assert assign is not None
                indent, key_tok, eq_tok, _old_val = assign.groups()
                pad = " " if comment and not comment.startswith(" ") else ""
                lines[idx] = (
                    f"{indent}{key_tok}{eq_tok}{lit}{pad}{comment}{eol}"
                )
            else:
                to_append.append(f"   {orig_key} = {lit}\n")

        if to_append:
            lines[end:end] = to_append

    return "".join(lines), rendered


def _format_step_summary(record: Mapping[str, object]) -> str:
    lines = [
        f"## Ladder Overlay: `{record['suite']}/{record['case']}` "
        f"(`{record['label']}`)",
        "",
        "> **Accuracy only (no timing):** Hosted runner wall times are not "
        "timing-comparable to pinned local measurements.",
        "",
        f"- **Target inlist:** `{record['target_inlist']}`",
        f"- **Mode:** `{record['mode']}`",
        f"- **Photo restart model:** "
        f"`{record['photo_restart_model'] or 'none'}`",
        f"- **Original inlist SHA-256:** `{record['original_inlist_sha256']}`",
        f"- **Patched inlist SHA-256:** `{record['patched_inlist_sha256']}`",
        f"- **Overlay spec SHA-256:** `{record['overlay_sha256']}`",
        "",
        "### Applied Overlay",
        "",
        "```fortran",
    ]
    rendered = record["rendered_overlay"]
    assert isinstance(rendered, Mapping)
    for sec, items in rendered.items():
        lines.append(f"&{sec}")
        assert isinstance(items, Mapping)
        for key, val in items.items():
            lines.append(f"   {key} = {val}")
        lines.append("/")
    lines.extend(["```", ""])
    extra_col_files = record.get("extra_column_files")
    if isinstance(extra_col_files, list) and extra_col_files:
        lines.extend(["### Appended Column Lists", ""])
        for entry in extra_col_files:
            assert isinstance(entry, Mapping)
            cols = entry.get("added_columns", [])
            lines.append(
                f"- `{entry['path']}` (seeded from `{entry['seeded_from']}`): "
                f"`{cols}`"
            )
        lines.append("")
    return "\n".join(lines)


def prepare(
    *,
    mesa_dir: pathlib.Path,
    overlay_root: pathlib.Path,
    out_dir: pathlib.Path,
    suite: str,
    case: str,
    label: str,
    mode: str,
    overlay_json: str,
    photo_model: int | None,
    history_interval_one: bool,
    target_inlist_name: str,
    step_summary_path: pathlib.Path | None,
    extra_history_columns: list[str] | None = None,
    extra_profile_columns: list[str] | None = None,
) -> dict[str, object]:
    """Stage an overlaid copy of ``suite/case`` without mutating ``mesa_dir``.

    Args:
        mesa_dir: Source unpacked MESA test-suite root directory.
        overlay_root: Destination root directory to create (must lie outside
            ``mesa_dir``).
        out_dir: Output directory where ``overlay_record.json`` is written.
        suite: Suite name (e.g. ``"star"``).
        case: Case name (e.g. ``"1.3M_ms_high_Z"``).
        label: Short label identifying the ladder point (or ``"pre-photo"``).
        mode: ``"point"`` or ``"pre-photo"``.
        overlay_json: JSON overlay mapping (used when ``mode == "point"``).
        photo_model: Pre-photo stopping/photo model number (positive int).
        history_interval_one: When ``True`` in ``pre-photo`` mode, also set
            ``controls.history_interval = 1``.
        target_inlist_name: Optional explicit inlist filename within the case.
        step_summary_path: Optional path to append Markdown summary.

    Returns:
        The written ``overlay_record.json`` payload.
    """
    src_root = mesa_dir.resolve()
    dst_root = overlay_root.resolve()
    if dst_root == src_root or src_root in dst_root.parents:
        raise InputError(
            f"overlay_root {dst_root} must be outside mesa_dir {src_root}"
        )

    src_case = src_root / suite / "test_suite" / case
    if not src_case.is_dir():
        raise InputError(f"source case directory not found: {src_case}")

    dst_suite_ts = dst_root / suite / "test_suite"
    dst_case = dst_suite_ts / case
    if dst_case.exists():
        raise InputError(
            f"destination case directory already exists: {dst_case}"
        )
    # runner_paths.resolve_mesa_test_root requires star/test_suite to exist.
    (dst_root / "star" / "test_suite").mkdir(parents=True, exist_ok=True)
    dst_suite_ts.mkdir(parents=True, exist_ok=True)

    helpers = src_root / suite / "test_suite" / "test_suite_helpers"
    if helpers.is_file() and not (dst_suite_ts / "test_suite_helpers").exists():
        shutil.copy2(helpers, dst_suite_ts / "test_suite_helpers")

    shutil.copytree(src_case, dst_case, symlinks=True)

    if mode == "pre-photo":
        if photo_model is None or photo_model < 1:
            raise InputError("pre-photo mode requires photo_model >= 1")
        overlay: OverlayMap = {
            "controls": {
                "photo_interval": photo_model,
                "max_model_number": photo_model,
            }
        }
        if history_interval_one:
            overlay["controls"]["history_interval"] = 1
    elif mode == "point":
        parsed = _loads_strict_json(overlay_json, label="overlay_json")
        overlay = _validate_overlay_mapping(
            parsed, label="overlay_json", suite=suite
        )
    else:
        raise InputError(f"unknown prepare mode: {mode!r}")

    def _patch_one(
        path: pathlib.Path, file_overlay: OverlayMap
    ) -> tuple[dict[str, object], dict[str, dict[str, str]]]:
        orig_b = path.read_bytes()
        orig_t = orig_b.decode("utf-8")
        patched_t, file_rendered = _apply_overlay_to_inlist(
            orig_t, file_overlay, inlist_name=path.name
        )
        patched_b = patched_t.encode("utf-8")
        # copytree(symlinks=True) preserves symlinked inlists; unlink first so
        # patching never mutates the symlink target in the source tree.
        if path.is_symlink():
            path.unlink()
        path.write_bytes(patched_b)
        file_diff = "".join(
            difflib.unified_diff(
                orig_t.splitlines(keepends=True),
                patched_t.splitlines(keepends=True),
                fromfile=f"a/{path.name}",
                tofile=f"b/{path.name}",
            )
        )
        entry: dict[str, object] = {
            "path": path.name,
            "sections": sorted(file_overlay),
            "original_sha256": _sha256_bytes(orig_b),
            "patched_sha256": _sha256_bytes(patched_b),
            "unified_diff": file_diff,
        }
        return entry, file_rendered

    canonical = _canonical_json(overlay)
    if suite == "binary" and not target_inlist_name:
        project_path = _resolve_target_inlist(
            dst_case, "", allowed_sections=BINARY_SECTIONS
        )
        binary_overlay: OverlayMap = {
            sec: items
            for sec, items in overlay.items()
            if sec in BINARY_SECTIONS
        }
        star_overlay: OverlayMap = {
            sec: items for sec, items in overlay.items() if sec in STAR_SECTIONS
        }
        proj_orig_bytes = project_path.read_bytes()
        proj_orig_sha = _sha256_bytes(proj_orig_bytes)
        proj_patched_sha = proj_orig_sha

        patched_files: list[dict[str, object]] = []
        rendered: dict[str, dict[str, str]] = {}
        diffs: list[str] = []
        if binary_overlay:
            entry, part_rendered = _patch_one(project_path, binary_overlay)
            proj_patched_sha = str(entry["patched_sha256"])
            patched_files.append(entry)
            rendered.update(part_rendered)
            diffs.append(str(entry["unified_diff"]))
        if star_overlay:
            star_paths = _resolve_binary_star_inlists(
                dst_case, project_path, binary_overlay
            )
            for spath in star_paths:
                entry, part_rendered = _patch_one(spath, star_overlay)
                patched_files.append(entry)
                rendered.update(part_rendered)
                diffs.append(str(entry["unified_diff"]))
        if not patched_files:
            raise InputError("overlay has no assignments to apply")

        record: dict[str, object] = {
            "schema": SCHEMA,
            "accuracy_only": True,
            "timing_comparable": False,
            "mode": mode,
            "suite": suite,
            "case": case,
            "label": label,
            "target_inlist": project_path.name,
            "photo_restart_model": photo_model,
            "overlay": overlay,
            "rendered_overlay": rendered,
            "overlay_sha256": _sha256_bytes(canonical.encode("utf-8")),
            "original_inlist_sha256": proj_orig_sha,
            "patched_inlist_sha256": proj_patched_sha,
            "unified_diff": "".join(diffs),
            "patched_files": patched_files,
        }
    else:
        target_path = _resolve_target_inlist(
            dst_case,
            target_inlist_name,
            allowed_sections=_allowed_sections_for_suite(suite),
        )
        entry, rendered = _patch_one(target_path, overlay)
        record = {
            "schema": SCHEMA,
            "accuracy_only": True,
            "timing_comparable": False,
            "mode": mode,
            "suite": suite,
            "case": case,
            "label": label,
            "target_inlist": target_path.name,
            "photo_restart_model": photo_model,
            "overlay": overlay,
            "rendered_overlay": rendered,
            "overlay_sha256": _sha256_bytes(canonical.encode("utf-8")),
            "original_inlist_sha256": entry["original_sha256"],
            "patched_inlist_sha256": entry["patched_sha256"],
            "unified_diff": entry["unified_diff"],
        }

    extra_col_files: list[dict[str, object]] = []
    if mode == "point":
        val_hist = _parse_extra_columns(
            "\n".join(extra_history_columns or []),
            label="extra_history_columns",
        )
        val_prof = _parse_extra_columns(
            "\n".join(extra_profile_columns or []),
            label="extra_profile_columns",
        )
        if val_hist:
            extra_col_files.append(
                _append_extra_columns(
                    dst_case=dst_case,
                    src_root=src_root,
                    list_name="history_columns.list",
                    columns=val_hist,
                )
            )
        if val_prof:
            extra_col_files.append(
                _append_extra_columns(
                    dst_case=dst_case,
                    src_root=src_root,
                    list_name="profile_columns.list",
                    columns=val_prof,
                )
            )
    if extra_col_files:
        record["extra_column_files"] = extra_col_files

    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / "overlay_record.json"
    record_path.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    summary = _format_step_summary(record)
    print(summary)
    if step_summary_path is not None:
        with step_summary_path.open("a", encoding="utf-8") as fh:
            fh.write(summary + "\n")
    return record


def find_photo(photo_dir: pathlib.Path, model: int) -> pathlib.Path:
    """Return the unique photo file matching ``model`` under ``photo_dir``.

    Args:
        photo_dir: Directory containing MESA ``photos/xNNN`` files.
        model: Target integer model number (>= 1).

    Raises:
        InputError: If zero or multiple files match ``model``.
    """
    if model < 1:
        raise InputError(f"model must be >= 1, got {model}")
    if not photo_dir.is_dir():
        raise InputError(f"photo directory not found: {photo_dir}")
    matches: list[pathlib.Path] = []
    for entry in sorted(photo_dir.iterdir()):
        if not entry.is_file():
            continue
        match = _PHOTO_RE.fullmatch(entry.name)
        if match and int(match.group(1)) == model:
            matches.append(entry)
    if len(matches) != 1:
        raise InputError(
            f"expected exactly 1 photo for model {model} in {photo_dir}, "
            f"found {len(matches)}: {[m.name for m in matches]}"
        )
    return matches[0]


def collect_case_outputs(
    *,
    overlay_root: pathlib.Path,
    suite: str,
    case: str,
    out_dir: pathlib.Path,
) -> list[str]:
    """Copy runner-generated case-dir outputs into ``out_dir/case_outputs``.

    Captures LINA summaries written via ``controls.x_character_ctrl(10)``
    (or any case-insensitive ``*lina*`` top-level file), ``target_vals.dat``,
    and ``eigfunc.<n_pg>.dat`` from the staged overlay case directory so the
    single ``upload-artifact`` step rooted at ``out_dir`` uploads them without
    changing existing artifact paths.

    Returns:
        Sorted list of collected filenames.
    """
    case_dir = (overlay_root / suite / "test_suite" / case).resolve()
    if not case_dir.is_dir():
        return []

    explicit_names: set[str] = set()
    record_path = out_dir / "overlay_record.json"
    if record_path.is_file():
        try:
            rec = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            rec = {}
        ov = rec.get("overlay", {}) if isinstance(rec, Mapping) else {}
        ctrls = ov.get("controls", {}) if isinstance(ov, Mapping) else {}
        if isinstance(ctrls, Mapping):
            for key, val in ctrls.items():
                if (
                    isinstance(key, str)
                    and key.lower() == "x_character_ctrl(10)"
                    and isinstance(val, str)
                ):
                    raw_name = val.strip().strip("'\"")
                    if raw_name:
                        try:
                            explicit_names.add(
                                _validate_target_inlist_name(raw_name)
                            )
                        except InputError:
                            pass

    matched: list[pathlib.Path] = []
    for entry in sorted(case_dir.iterdir()):
        if not entry.is_file() or entry.is_symlink():
            continue
        name = entry.name
        low = name.lower()
        if (
            name in explicit_names
            or "lina" in low
            or name == "target_vals.dat"
            or _EIGFUNC_NAME_RE.fullmatch(name)
        ):
            matched.append(entry)

    if not matched:
        return []

    dst_dir = out_dir / "case_outputs"
    dst_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    collected: list[str] = []
    for src in matched:
        data = src.read_bytes()
        (dst_dir / src.name).write_bytes(data)
        collected.append(src.name)
        manifest.append(
            {
                "name": src.name,
                "size_bytes": len(data),
                "sha256": _sha256_bytes(data),
            }
        )
    (dst_dir / "manifest.json").write_text(
        json.dumps({"files": manifest}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return collected


def _required_termination(root: pathlib.Path, suite: str, case: str) -> str:
    """Return ``required_termination`` for ``suite/case`` from manifest."""
    manifest_path = (
        root / "benchmarks" / "history_harness" / "case_manifest.toml"
    )
    doc = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in doc.get("cases", []):
        if entry.get("suite") == suite and entry.get("case") == case:
            return str(entry.get("required_termination") or "")
    raise InputError(f"{suite}/{case!r} is not in {manifest_path}")


def _parse_trace_summary(run_log_text: str) -> dict[str, str]:
    """Return fields from the final ``spyres trace`` summary line, if any."""
    found: dict[str, str] = {}
    for raw_line in run_log_text.splitlines():
        match = _TRACE_SUMMARY_RE.match(raw_line.strip())
        if match:
            found = {
                "suite": match.group(1),
                "case": match.group(2),
                "status": match.group(3),
                "term": match.group(4),
                "steps": match.group(5),
                "retries": match.group(6),
            }
    return found


def check_result(
    *,
    run_log: pathlib.Path,
    exit_status: int,
    suite: str,
    case: str,
    label: str,
    repo_root: pathlib.Path,
    out_dir: pathlib.Path,
    step_summary_path: pathlib.Path | None,
    allow_max_model_number: bool = False,
) -> int:
    """Evaluate a point run's exit status and termination code.

    Writes ``<out_dir>/result.json`` and optionally appends a Markdown
    ``### Run Result`` section to ``step_summary_path``.

    Returns:
        Process exit code: ``0`` when finished (or allowed
        ``max_model_number``), nonzero when failed or stopped early.
    """
    log_text = (
        run_log.read_text(encoding="utf-8", errors="replace")
        if run_log.is_file()
        else ""
    )
    required_term = _required_termination(repo_root, suite, case)
    summary = _parse_trace_summary(log_text)
    trace_status = summary.get("status", "")
    term = summary.get("term", "")
    steps = summary.get("steps", "")
    retries = summary.get("retries", "")

    finished = False
    error_line: str | None = None
    if exit_status != 0 or trace_status != "ok":
        verdict = "failed"
        reason = (
            "trace summary line missing"
            if not summary
            else f"exit_status={exit_status}, status={trace_status}"
        )
        banner = f"**FAILED** ({reason})"
        rc = exit_status if exit_status != 0 else 1
    elif term == "max_model_number" and required_term != "max_model_number":
        req_text = required_term or "none"
        if allow_max_model_number:
            verdict = "not_finished_allowed"
            reason = (
                f"Stopped on max_model_number (expected {req_text}); "
                "allowed by allow_max_model_number=true — do NOT compare as "
                "a completed rung."
            )
            banner = f"> **NOT FINISHED:** {reason}"
            rc = 0
        else:
            verdict = "not_finished"
            reason = (
                f"Stopped on max_model_number (expected {req_text}). "
                "Raise controls.max_model_number in base_overlay_json."
            )
            banner = f"> **NOT FINISHED:** {reason}"
            error_line = f"::error::{suite}/{case} ({label}): {reason}"
            rc = 1
    elif required_term and term != required_term:
        verdict = "not_finished"
        reason = f"Ended on '{term}' (expected '{required_term}')."
        banner = f"> **NOT FINISHED:** {reason}"
        error_line = f"::error::{suite}/{case} ({label}): {reason}"
        rc = 1
    else:
        finished = True
        verdict = "finished"
        reason = (
            f"termination '{term}' matches required_termination"
            if required_term
            else f"termination '{term}' (no required_termination pinned)"
        )
        banner = f"**FINISHED** ({reason})"
        rc = 0

    result: dict[str, object] = {
        "schema": RESULT_SCHEMA,
        "suite": suite,
        "case": case,
        "label": label,
        "exit_status": exit_status,
        "trace_status": trace_status,
        "termination_code": term,
        "required_termination": required_term,
        "steps": steps,
        "retries": retries,
        "finished": finished,
        "verdict": verdict,
        "reason": reason,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    tail_lines = "\n".join(log_text.splitlines()[-20:])
    md = "\n".join(
        [
            "### Run Result",
            "",
            banner,
            "",
            f"- Exit status: `{exit_status}`",
            f"- Trace status: `{trace_status or 'missing'}`",
            f"- Termination code: `{term or 'missing'}` "
            f"(required: `{required_term or 'none'}`)",
            f"- Steps / retries: `{steps or 'unknown'}` / "
            f"`{retries or 'unknown'}`",
            f"- Verdict: `{verdict}` (`finished={str(finished).lower()}`)",
            "",
            "```",
            tail_lines,
            "```",
            "",
        ]
    )
    if step_summary_path is not None:
        with step_summary_path.open("a", encoding="utf-8") as fh:
            fh.write(md + "\n")
    if error_line is not None:
        print(error_line, file=sys.stderr)
    return rc


def _write_github_output(
    path: pathlib.Path, outputs: Mapping[str, str]
) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for key, value in outputs.items():
            if "\n" in value or "\r" in value:
                raise InputError(f"output {key!r} contains a newline")
            fh.write(f"{key}={value}\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``scripts/ci/ladder_overlay.py``."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Validate workflow inputs.")
    p_plan.add_argument(
        "--github-output",
        type=pathlib.Path,
        default=None,
        help="Optional file to append key=value outputs to.",
    )
    p_plan.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )

    p_prep = sub.add_parser(
        "prepare", help="Stage an overlaid case directory and record."
    )
    p_prep.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    p_prep.add_argument("--overlay-root", type=pathlib.Path, required=True)
    p_prep.add_argument("--out-dir", type=pathlib.Path, required=True)
    p_prep.add_argument("--suite", required=True)
    p_prep.add_argument("--case", required=True)
    p_prep.add_argument("--label", required=True)
    p_prep.add_argument("--mode", choices=("point", "pre-photo"), required=True)
    p_prep.add_argument("--overlay-json-env", default="OVERLAY_JSON")
    p_prep.add_argument("--photo-model", type=int, default=None)
    p_prep.add_argument(
        "--history-interval-one",
        action="store_true",
        help="In pre-photo mode, also set controls.history_interval = 1.",
    )
    p_prep.add_argument("--target-inlist", default="")
    p_prep.add_argument(
        "--extra-history-columns-env",
        default="EXTRA_HISTORY_COLUMNS_JSON",
    )
    p_prep.add_argument(
        "--extra-profile-columns-env",
        default="EXTRA_PROFILE_COLUMNS_JSON",
    )
    p_prep.add_argument(
        "--step-summary",
        type=pathlib.Path,
        default=None,
        help="Optional Markdown file (e.g. $GITHUB_STEP_SUMMARY) to append.",
    )

    p_find = sub.add_parser(
        "find-photo", help="Locate the saved photo for a target model number."
    )
    p_find.add_argument("--photo-dir", type=pathlib.Path, required=True)
    p_find.add_argument("--model", type=int, required=True)

    p_collect = sub.add_parser(
        "collect-case-outputs",
        help=(
            "Copy LINA / extra case-dir output files into "
            "<out-dir>/case_outputs/."
        ),
    )
    p_collect.add_argument("--overlay-root", type=pathlib.Path, required=True)
    p_collect.add_argument("--suite", required=True)
    p_collect.add_argument("--case", required=True)
    p_collect.add_argument("--out-dir", type=pathlib.Path, required=True)

    p_check = sub.add_parser(
        "check-result",
        help="Validate a run's termination code and write result.json.",
    )
    p_check.add_argument("--run-log", type=pathlib.Path, required=True)
    p_check.add_argument("--exit-status", type=int, required=True)
    p_check.add_argument("--suite", required=True)
    p_check.add_argument("--case", required=True)
    p_check.add_argument("--label", required=True)
    p_check.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    p_check.add_argument("--out-dir", type=pathlib.Path, required=True)
    p_check.add_argument(
        "--step-summary",
        type=pathlib.Path,
        default=None,
        help="Optional Markdown file (e.g. $GITHUB_STEP_SUMMARY) to append.",
    )
    p_check.add_argument(
        "--allow-max-model-number",
        action="store_true",
        help="Return 0 (still marked NOT FINISHED) on max_model_number.",
    )

    args = parser.parse_args(argv)
    try:
        if args.cmd == "plan":
            outputs = plan(os.environ, args.repo_root)
            if args.github_output is not None:
                _write_github_output(args.github_output, outputs)
            print(json.dumps(outputs, indent=2, sort_keys=True))
        elif args.cmd == "prepare":
            overlay_json = (
                os.environ.get(args.overlay_json_env, "")
                if args.mode == "point"
                else "{}"
            )
            extra_hist = (
                _load_extra_columns_json(
                    os.environ.get(args.extra_history_columns_env, ""),
                    label="extra_history_columns",
                )
                if args.mode == "point"
                else []
            )
            extra_prof = (
                _load_extra_columns_json(
                    os.environ.get(args.extra_profile_columns_env, ""),
                    label="extra_profile_columns",
                )
                if args.mode == "point"
                else []
            )
            prepare(
                mesa_dir=args.mesa_dir,
                overlay_root=args.overlay_root,
                out_dir=args.out_dir,
                suite=args.suite,
                case=args.case,
                label=args.label,
                mode=args.mode,
                overlay_json=overlay_json,
                photo_model=args.photo_model,
                history_interval_one=bool(args.history_interval_one),
                target_inlist_name=args.target_inlist,
                step_summary_path=args.step_summary,
                extra_history_columns=extra_hist,
                extra_profile_columns=extra_prof,
            )
        elif args.cmd == "find-photo":
            print(find_photo(args.photo_dir, args.model))
        elif args.cmd == "collect-case-outputs":
            collected = collect_case_outputs(
                overlay_root=args.overlay_root,
                suite=args.suite,
                case=args.case,
                out_dir=args.out_dir,
            )
            if collected:
                print(
                    "Collected case outputs: " + ", ".join(collected),
                    flush=True,
                )
        elif args.cmd == "check-result":
            return check_result(
                run_log=args.run_log,
                exit_status=args.exit_status,
                suite=args.suite,
                case=args.case,
                label=args.label,
                repo_root=args.repo_root,
                out_dir=args.out_dir,
                step_summary_path=args.step_summary,
                allow_max_model_number=bool(args.allow_max_model_number),
            )
        else:
            raise InputError(f"unexpected command: {args.cmd}")
    except (InputError, OSError, tomllib.TOMLDecodeError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
