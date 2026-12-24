# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert resolved MESA 26.4.1 work directories to ``spyres-config/1`` TOML.

Builds on :mod:`spyres.migrate.resolver`, the ``V2-M1`` control catalog under
``benchmarks/migration_map/controls*.toml``, and
``crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt`` to emit:

- a deterministic, validated ``spyres-config/1`` TOML configuration file, and
- a companion ``<config>.provenance.toml`` sidecar
  (``schema = "spyres-provenance/1"``, linked by ``config_sha256``) preserving
  original spellings, include chains, and superseded writes.

The schema validator enforces ``docs/design/config-schema-v1.md`` fail-closed
rules, including strict unknown-key rejection, suite scoping, canonical
lowercase keys, quoted subscript keys, and rejection of unexpanded
``read_extra_*`` include directives and inline ``[provenance]`` tables.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import sys
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any, NoReturn

from spyres.data import fetch
from spyres.migrate import (
    extras_analyzer,
    extras_skeleton,
    resolver,
    schema,
    store,
)

CONFIG_SCHEMA_TAG = "spyres-config/1"
PROVENANCE_SCHEMA_TAG = "spyres-provenance/1"
REPORT_SCHEMA_TAG = "spyres-convert-report/1"
MESA_RELEASE = "26.4.1"
TYPE_COLUMN_FOLLOWUP_ISSUE = "#2024"
DEFAULT_MANIFEST_REL = pathlib.Path(
    "benchmarks/history_harness/case_manifest.toml"
)
DEFAULT_EXPECTED_DEFAULT_REFUSALS = 80

REPORT_STATUSES: tuple[str, ...] = (
    "exact",
    "mapped_with_note",
    "na_headless",
    "unsupported",
    "conflict",
)
REPORT_STATUS_LABELS: dict[str, str] = {
    "exact": "exact",
    "mapped_with_note": "mapped with note",
    "na_headless": "n/a headless",
    "unsupported": "unsupported",
    "conflict": "conflict",
}

ALLOWED_SUITES: frozenset[str] = frozenset({"star", "binary", "astero", "rsp"})
ALLOWED_PHYSICS: frozenset[str] = frozenset({"mesa-26.4.1"})
ALLOWED_ARITHMETIC: frozenset[str] = frozenset({"strict", "fast"})
ALLOWED_BACKENDS: frozenset[str] = frozenset({"rust"})
ALLOWED_INITIAL_STATES: frozenset[str] = frozenset(
    {
        "zams",
        "pre_ms",
        "initial_model",
        "model_file",
        "photo_file",
        "rsp_model",
        "rsp2_model",
        "merger_model",
    }
)
ALLOWED_HANDOFFS: frozenset[str] = frozenset(
    {"fresh", "saved_model", "saved_photo"}
)
ALLOWED_EXTRAS_LANGUAGES: frozenset[str] = frozenset({"rust", "python", "none"})
ALLOWED_EXTRAS_STATUSES: frozenset[str] = frozenset(
    {"active", "unported_fortran_stub"}
)
ALLOWED_POLICY_MODES: frozenset[str] = frozenset({"warn", "strict"})

STAR_SECTIONS: tuple[str, ...] = (
    "star_job",
    "eos",
    "kap",
    "colors",
    "controls",
)
BINARY_SECTIONS: tuple[str, ...] = ("binary_job", "binary_controls")
ASTERO_SECTIONS: tuple[str, ...] = ("astero_search_controls",)
GUI_SECTIONS: frozenset[str] = resolver.GUI_SECTIONS

ALLOWED_ROOT_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "mesa_release",
        "run",
        "inputs",
        "stages",
        "extras",
        "policy",
        *STAR_SECTIONS,
        *BINARY_SECTIONS,
        "binary",
        "multi_stars",
        *ASTERO_SECTIONS,
        *GUI_SECTIONS,
    }
)
ALLOWED_RUN_KEYS: frozenset[str] = frozenset(
    {"suite", "physics", "arithmetic", "backend", "threads", "seed"}
)
ALLOWED_INPUTS_KEYS: frozenset[str] = frozenset(
    {
        "initial_state",
        "load_model",
        "load_photo",
        "restart_photo",
        "binary_photo",
        "uniform_xa_file",
        "zams_file",
        "net_file",
        "history_columns_file",
        "profile_columns_file",
        "binary_history_columns_file",
        "sha256",
    }
)
ALLOWED_STAGE_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "optional",
        "fallback_model",
        "fallback_checkpoint",
        "handoff",
        "input_model",
        "input_photo",
        "output_model",
        "output_photo",
        "logs_dir",
        "pre_copy",
        "required_termination_code",
        "inputs",
        "extras",
        *STAR_SECTIONS,
        *BINARY_SECTIONS,
        "binary",
        *ASTERO_SECTIONS,
        *GUI_SECTIONS,
    }
)
ALLOWED_EXTRAS_KEYS: frozenset[str] = frozenset(
    {
        "language",
        "handler",
        "hooks",
        "status",
        "fortran_source",
        "fortran_sha256",
        "detected_hooks",
        "stub_path",
    }
)
ALLOWED_POLICY_KEYS: frozenset[str] = frozenset(
    {
        "mode",
        "quiet_warnings",
        "verbose_notes",
        "strict_notes",
        "provenance_include_defaults",
        "acknowledge",
    }
)

NAMELIST_KEYS_REL = pathlib.Path(
    "crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt"
)
CONTROLS_MAP_DIR_REL = pathlib.Path("benchmarks/migration_map")

_BARE_TOML_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_INCLUDE_KEY_RE = re.compile(r"^(?:read_extra_.+_inlist|extra_.+_inlist_name)$")
_SUBSCRIPT_KEY_RE = re.compile(r"^([a-z][a-z0-9_]*)\(([^()]+)\)$")
_DIM_SPEC_RE = re.compile(r"^(?::|([0-9]+)(?::([0-9]+))?)$")
_LOWER_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_BLANKET_ACK_RE = re.compile(r"^(?:\*|CFG-\*|CFG-[A-Z]+)$")
_ENV_VAR_RE = re.compile(
    r"\b(MESA_DIR|MESA_SKIP_OPTIONAL|OMP_NUM_THREADS|RAYON_NUM_THREADS|"
    r"MESA_CACHES_DIR)\b"
)

_INITIAL_STATE_FLAGS: tuple[tuple[str, str, str | None], ...] = (
    ("load_saved_photo", "photo_file", "load_photo_filename"),
    ("load_saved_model", "model_file", "load_model_filename"),
    ("create_rsp2_model", "rsp2_model", None),
    ("create_rsp_model", "rsp_model", None),
    ("create_merger_model", "merger_model", None),
    ("create_initial_model", "initial_model", None),
    ("create_pre_main_sequence_model", "pre_ms", None),
)

_INPUT_FILE_CONTROLS: tuple[tuple[str, str, str], ...] = (
    ("star_job", "file_for_uniform_xa", "uniform_xa_file"),
    ("controls", "zams_filename", "zams_file"),
    ("star_job", "history_columns_file", "history_columns_file"),
    ("controls", "history_columns_file", "history_columns_file"),
    ("star_job", "profile_columns_file", "profile_columns_file"),
    ("controls", "profile_columns_file", "profile_columns_file"),
    (
        "binary_controls",
        "binary_history_columns_file",
        "binary_history_columns_file",
    ),
)

_CONVENTIONAL_COLUMN_FILES: tuple[tuple[str, str], ...] = (
    ("history_columns.list", "history_columns_file"),
    ("profile_columns.list", "profile_columns_file"),
    ("binary_history_columns.list", "binary_history_columns_file"),
)

_CONSUMED_STAR_JOB_INPUT_KEYS: frozenset[str] = frozenset(
    {
        "load_saved_photo",
        "load_photo_filename",
        "load_saved_model",
        "load_model_filename",
        "create_rsp2_model",
        "create_rsp_model",
        "create_merger_model",
        "create_initial_model",
        "create_pre_main_sequence_model",
        "file_for_uniform_xa",
        "history_columns_file",
        "profile_columns_file",
    }
)


class ConversionConfigError(ValueError):
    """Raised when emitted or parsed ``spyres-config/1`` TOML is invalid."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors: tuple[str, ...] = tuple(errors)
        super().__init__("; ".join(self.errors))


class UnportedFortranExtrasError(ConversionConfigError):
    """Raised before execution when custom Fortran extras remain unported."""

    def __init__(
        self,
        refusals: Sequence[Mapping[str, Any]],
    ) -> None:
        self.refusals: tuple[dict[str, Any], ...] = tuple(
            dict(r) for r in refusals
        )
        super().__init__([str(r["message"]) for r in self.refusals])


@dataclasses.dataclass(frozen=True)
class ConversionItem:
    """One accounted control, include, plotting, input, or conflict item."""

    category: str
    stage: str
    namelist: str
    key: str
    source_file: str
    source_line: int | None
    detail: str = ""
    report_status: str = ""
    issues: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this item to a JSON-compatible dictionary."""
        return {
            "category": self.category,
            "report_status": self.report_status,
            "stage": self.stage,
            "namelist": self.namelist,
            "key": self.key,
            "source_file": self.source_file,
            "source_line": self.source_line,
            "detail": self.detail,
            "issues": list(self.issues),
        }


def classify_conversion_item(
    category: str,
    *,
    control_status: str = "",
    detail: str = "",
) -> str:
    """Map an internal conversion item category into the 5 report statuses.

    Returns one of ``REPORT_STATUSES``, or ``""`` when unrecognized.
    """
    if category == "conflict":
        return "conflict"
    if category in {"unimplemented", "unported_extras_stub"}:
        return "unsupported"
    if category == "headless_plotting":
        return "na_headless"
    if category in {
        "flattened_override",
        "unused",
        "type_unknown",
        "runtime_generated_include",
    }:
        return "mapped_with_note"
    if category == "converted":
        if control_status == "not_applicable":
            return "na_headless"
        if control_status == "headless_plotting":
            return "na_headless"
        if control_status in {"unimplemented", "deferred"}:
            return "unsupported"
        if control_status in {"partial", "inert_unless_enabled"}:
            return "mapped_with_note"
        if detail == "translated into [inputs]":
            return "mapped_with_note"
        return "exact"
    return ""


@dataclasses.dataclass(frozen=True)
class ConversionResult:
    """Converted ``spyres-config/1`` TOML, sidecar provenance, and report."""

    case_dir: str
    suite: str
    config_toml: str
    config_sha256: str
    provenance_toml: str
    parsed_config: dict[str, Any]
    stage_count: int
    control_count: int
    provenance_entry_count: int
    omitted_pgstar_counts: dict[str, int]
    column_lists: dict[str, str]
    env_vars: tuple[str, ...]
    items: tuple[ConversionItem, ...]
    category_counts: dict[str, int]
    resolver_warnings: tuple[dict[str, Any], ...]
    resolver_errors: tuple[dict[str, Any], ...]
    validation_errors: tuple[str, ...]
    report_status_counts: dict[str, int] = dataclasses.field(
        default_factory=lambda: dict.fromkeys(REPORT_STATUSES, 0)
    )
    unclassified_count: int = 0
    extras_refusals: tuple[dict[str, Any], ...] = ()
    ignored_plotting_notes: tuple[dict[str, Any], ...] = ()

    def to_report_dict(self) -> dict[str, Any]:
        """Serialize conversion metadata and item accounting as JSON data."""
        return {
            "schema": CONFIG_SCHEMA_TAG,
            "report_schema": REPORT_SCHEMA_TAG,
            "provenance_schema": PROVENANCE_SCHEMA_TAG,
            "case_dir": self.case_dir,
            "suite": self.suite,
            "config_sha256": self.config_sha256,
            "stage_count": self.stage_count,
            "control_count": self.control_count,
            "provenance_entry_count": self.provenance_entry_count,
            "omitted_pgstar_counts": dict(
                sorted(self.omitted_pgstar_counts.items())
            ),
            "column_lists": dict(sorted(self.column_lists.items())),
            "env_vars": list(self.env_vars),
            "category_counts": dict(sorted(self.category_counts.items())),
            "report_status_counts": {
                k: self.report_status_counts.get(k, 0) for k in REPORT_STATUSES
            },
            "unclassified_count": self.unclassified_count,
            "extras_refusals": [dict(r) for r in self.extras_refusals],
            "ignored_plotting_notes": [
                dict(n) for n in self.ignored_plotting_notes
            ],
            "items": [it.to_dict() for it in self.items],
            "conflicts": [dict(w) for w in self.resolver_warnings],
            "resolver_warning_count": len(self.resolver_warnings),
            "resolver_error_count": len(self.resolver_errors),
            "validation_errors": list(self.validation_errors),
        }


def _md_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def format_conversion_report_markdown(result: ConversionResult) -> str:
    """Render a deterministic Markdown conversion status report."""
    case_label = pathlib.Path(result.case_dir).name or result.case_dir
    lines: list[str] = [
        f"# Conversion Report: `{_md_cell(case_label)}`",
        "",
        f"- **Config schema:** `{CONFIG_SCHEMA_TAG}`",
        f"- **Report schema:** `{REPORT_SCHEMA_TAG}`",
        f"- **Provenance schema:** `{PROVENANCE_SCHEMA_TAG}`",
        f"- **Suite:** `{result.suite}`",
        f"- **Config SHA-256:** `{result.config_sha256}`",
        f"- **Stages:** `{result.stage_count}`",
        f"- **Controls accounted:** `{result.control_count}`",
        f"- **Unclassified items:** `{result.unclassified_count}`",
        "",
        "## Status Summary",
        "",
        "| Status | Count |",
        "|---|---|",
    ]
    for status in REPORT_STATUSES:
        label = REPORT_STATUS_LABELS[status]
        lines.append(
            f"| `{label}` | {result.report_status_counts.get(status, 0)} |"
        )
    lines.append("")

    if result.extras_refusals:
        lines.extend(
            [
                "## Custom Fortran Extras Refusal",
                "",
                (
                    "No Fortran extras bridge is supported. Port custom logic "
                    "to Rust (recommended) or Python stubs before execution:"
                ),
                "",
            ]
        )
        for ref in result.extras_refusals:
            hooks = ", ".join(str(h) for h in ref.get("detected_hooks", ()))
            lines.extend(
                [
                    f"- **`{_md_cell(ref.get('fortran_source', ''))}`** "
                    f"(SHA-256 `{ref.get('fortran_sha256', '')}`)",
                    f"  - Detected hooks/routines: `{_md_cell(hooks)}`",
                    f"  - Rust stub (recommended): "
                    f"`{_md_cell(ref.get('stub_path', ''))}` "
                    f"(`{_md_cell(ref.get('recommended_command', ''))}`)",
                    f"  - Python stub: "
                    f"`{_md_cell(ref.get('python_stub_path', ''))}` "
                    f"(`{_md_cell(ref.get('python_command', ''))}`)",
                    f"  - Refusal: {_md_cell(ref.get('message', ''))}",
                ]
            )
        lines.append("")

    grouped: dict[str, list[ConversionItem]] = {
        status: [] for status in REPORT_STATUSES
    }
    unclassified: list[ConversionItem] = []
    for item in result.items:
        if item.report_status in grouped:
            grouped[item.report_status].append(item)
        else:
            unclassified.append(item)

    section_order = (
        "unsupported",
        "conflict",
        "mapped_with_note",
        "na_headless",
        "exact",
    )
    for status in section_order:
        bucket = grouped[status]
        if not bucket:
            continue
        lines.extend(
            [
                f"## {REPORT_STATUS_LABELS[status]} ({len(bucket)})",
                "",
                "| Stage | Item | Source | Issues | Detail |",
                "|---|---|---|---|---|",
            ]
        )
        for item in sorted(
            bucket,
            key=lambda i: (
                i.stage,
                i.namelist,
                i.key,
                i.category,
                i.source_file,
                i.source_line or 0,
                i.detail,
            ),
        ):
            src = (
                f"{item.source_file}:{item.source_line}"
                if item.source_line is not None
                else item.source_file
            )
            iss = ", ".join(item.issues) if item.issues else "-"
            det = _md_cell(item.detail) if item.detail else "-"
            lines.append(
                f"| `{_md_cell(item.stage)}` "
                f"| `{_md_cell(item.namelist)}.{_md_cell(item.key)}` "
                f"| `{_md_cell(src)}` | {_md_cell(iss)} | {det} |"
            )
        lines.append("")

    if unclassified:
        lines.extend(
            [
                f"## unclassified ({len(unclassified)})",
                "",
                "| Stage | Item | Category |",
                "|---|---|---|",
            ]
        )
        for item in unclassified:
            lines.append(
                f"| `{_md_cell(item.stage)}` "
                f"| `{_md_cell(item.namelist)}.{_md_cell(item.key)}` "
                f"| `{_md_cell(item.category)}` |"
            )
        lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


def _build_extras_refusal_record(
    case_label: str,
    fortran_source: str,
    fortran_sha256: str,
    detected_hooks: Sequence[str],
    stub_path: str,
    python_stub_path: str = "extras/extras_skeleton.py",
) -> dict[str, Any]:
    hooks = [str(h) for h in detected_hooks]
    rust_cmd = f"spyres extras skeleton {case_label} --lang rust"
    py_cmd = f"spyres extras skeleton {case_label} --lang python"
    return {
        "fortran_source": fortran_source,
        "fortran_sha256": fortran_sha256,
        "detected_hooks": hooks,
        "stub_path": stub_path,
        "python_stub_path": python_stub_path,
        "recommended_command": rust_cmd,
        "python_command": py_cmd,
        "message": (
            f"Refusing to execute unported custom Fortran extras in "
            f"{fortran_source} (sha256={fortran_sha256}, "
            f"detected_hooks={hooks}). No Fortran bridge is supported; port "
            f"custom logic using the Rust stub at {stub_path} (recommended: "
            f"'{rust_cmd}') or the Python stub at {python_stub_path} "
            f"('{py_cmd}'), then remove extras.status or set "
            f"extras.status = 'active'."
        ),
    }


def refuse_unported_fortran_extras(
    config: Mapping[str, Any],
    *,
    case_label: str = "<work_dir>",
) -> None:
    """Fail closed if ``[extras]`` or ``[[stages]].extras`` is unported.

    Args:
        config: Parsed ``spyres-config/1`` mapping.
        case_label: Short directory name inserted into stub-generation hints.

    Raises:
        UnportedFortranExtrasError: When any extras block declares
            ``status = "unported_fortran_stub"``.
    """
    blocks: list[Mapping[str, Any]] = []
    root_extras = config.get("extras")
    if isinstance(root_extras, Mapping):
        blocks.append(root_extras)
    stages = config.get("stages")
    if isinstance(stages, list):
        for st in stages:
            if isinstance(st, Mapping) and isinstance(
                st.get("extras"), Mapping
            ):
                blocks.append(st["extras"])
    refusals: list[dict[str, Any]] = []
    for blk in blocks:
        if blk.get("status") != "unported_fortran_stub":
            continue
        fsrc = str(blk.get("fortran_source", "src/run_star_extras.f90"))
        fsha = str(blk.get("fortran_sha256", ""))
        hooks = blk.get("detected_hooks", ())
        hooks_list = [str(h) for h in hooks] if isinstance(hooks, list) else []
        stub = str(blk.get("stub_path", "extras/extras_skeleton.rs"))
        refusals.append(
            _build_extras_refusal_record(
                case_label, fsrc, fsha, hooks_list, stub
            )
        )
    if refusals:
        raise UnportedFortranExtrasError(refusals)


def _default_repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[3]


@lru_cache(maxsize=4)
def _load_namelist_key_inventory_cached(
    path_str: str,
) -> dict[str, frozenset[str]]:
    path = pathlib.Path(path_str)
    if not path.is_file():
        return {}
    buckets: dict[str, set[str]] = {}
    current: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip().lower()
            buckets.setdefault(current, set())
        elif current is not None:
            buckets[current].add(line.lower())
    return {sec: frozenset(keys) for sec, keys in buckets.items()}


def load_namelist_key_inventory(
    repo_root: pathlib.Path | None = None,
) -> dict[str, frozenset[str]]:
    """Load canonical MESA 26.4.1 namelist keys from ``spyres-schema``."""
    root = _default_repo_root() if repo_root is None else repo_root.resolve()
    return _load_namelist_key_inventory_cached(str(root / NAMELIST_KEYS_REL))


@lru_cache(maxsize=4)
def _load_control_status_map_cached(
    map_dir_str: str,
) -> dict[tuple[str, str], str]:
    map_dir = pathlib.Path(map_dir_str)
    if not map_dir.is_dir():
        return {}
    out: dict[tuple[str, str], str] = {}
    for frag_path in sorted(map_dir.glob("controls*.toml")):
        data = tomllib.loads(frag_path.read_text(encoding="utf-8"))
        for row in data.get("rows", ()):
            namelist = str(row.get("namelist", "")).strip().lower()
            mesa_name = str(row.get("mesa_name", "")).strip().lower()
            status = str(row.get("status", "")).strip()
            if namelist and mesa_name and status:
                out[(namelist, mesa_name)] = status
    return out


def load_control_status_map(
    repo_root: pathlib.Path | None = None,
) -> dict[tuple[str, str], str]:
    """Load ``(namelist, key) -> status`` from ``benchmarks/migration_map``."""
    root = _default_repo_root() if repo_root is None else repo_root.resolve()
    return _load_control_status_map_cached(str(root / CONTROLS_MAP_DIR_REL))


@lru_cache(maxsize=4)
def _load_control_meta_map_cached(
    map_dir_str: str,
) -> dict[tuple[str, str], tuple[str, tuple[str, ...], str]]:
    map_dir = pathlib.Path(map_dir_str)
    if not map_dir.is_dir():
        return {}
    out: dict[tuple[str, str], tuple[str, tuple[str, ...], str]] = {}
    for frag_path in sorted(map_dir.glob("controls*.toml")):
        data = tomllib.loads(frag_path.read_text(encoding="utf-8"))
        for row in data.get("rows", ()):
            namelist = str(row.get("namelist", "")).strip().lower()
            mesa_name = str(row.get("mesa_name", "")).strip().lower()
            status = str(row.get("status", "")).strip()
            raw_issues = row.get("issues", ())
            issues = (
                tuple(str(i).strip() for i in raw_issues if str(i).strip())
                if isinstance(raw_issues, list)
                else ()
            )
            notes = str(row.get("notes", "")).strip()
            if namelist and mesa_name:
                out[(namelist, mesa_name)] = (status, issues, notes)
    return out


@lru_cache(maxsize=4)
def _load_control_plot_support_map_cached(
    map_dir_str: str,
) -> dict[tuple[str, str], tuple[str, str]]:
    map_dir = pathlib.Path(map_dir_str)
    if not map_dir.is_dir():
        return {}
    out: dict[tuple[str, str], tuple[str, str]] = {}
    for frag_path in sorted(map_dir.glob("controls*.toml")):
        data = tomllib.loads(frag_path.read_text(encoding="utf-8"))
        for row in data.get("rows", ()):
            namelist = str(row.get("namelist", "")).strip().lower()
            mesa_name = str(row.get("mesa_name", "")).strip().lower()
            ps = str(row.get("plot_support", "")).strip()
            po = str(row.get("plot_option", "")).strip()
            if namelist and mesa_name and ps:
                out[(namelist, mesa_name)] = (ps, po)
    return out


def load_control_plot_support_map(
    repo_root: pathlib.Path | None = None,
) -> dict[tuple[str, str], tuple[str, str]]:
    """Load ``(namelist, key) -> (plot_support, plot_option)`` from maps."""
    root = _default_repo_root() if repo_root is None else repo_root.resolve()
    return _load_control_plot_support_map_cached(
        str(root / CONTROLS_MAP_DIR_REL)
    )


def _scalars_differ(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return (type(a) is not type(b)) or bool(a != b)
    return bool(a != b)


def _is_non_default_plotting_value(
    cp: resolver.ControlProvenance,
    non_default_events: Sequence[resolver.WriteEvent],
) -> bool:
    """Return ``True`` when a plotting control differs from MESA defaults."""
    if not non_default_events:
        return False
    defaults_scalar: resolver.WriteEvent | None = None
    defaults_by_sub: dict[str, Any] = {}
    for ev in cp.history:
        if ev.kind != resolver.WriteKind.MESA_DEFAULT:
            continue
        if ev.subscript is None:
            defaults_scalar = ev
        else:
            defaults_by_sub[ev.subscript] = ev.value
    if cp.element_values:
        if not defaults_by_sub:
            return True
        return any(
            sub not in defaults_by_sub
            or _scalars_differ(val, defaults_by_sub[sub])
            for sub, val in cp.element_values.items()
        )
    if defaults_scalar is None:
        return True
    return _scalars_differ(cp.effective_value, defaults_scalar.value)


def _build_ignored_plotting_notes(
    ignored_by_nl: Mapping[str, set[str]],
) -> tuple[dict[str, Any], ...]:
    notes: list[dict[str, Any]] = []
    for nl in sorted(ignored_by_nl):
        names = sorted(ignored_by_nl[nl])
        if not names:
            continue
        joined = ", ".join(names)
        msg = (
            f"{len(names)} non-default {nl} plotting control(s) ignored by "
            f"spyres.plotting (deferred to {schema.IGNORED_PLOTTING_ISSUE}): "
            f"{joined}"
        )
        notes.append(
            {
                "kind": "ignored_plotting_controls",
                "namelist": nl,
                "count": len(names),
                "names": names,
                "issue": schema.IGNORED_PLOTTING_ISSUE,
                "message": msg,
            }
        )
    return tuple(notes)


def format_ignored_plotting_stderr_line(
    notes: Sequence[Mapping[str, Any]],
) -> str:
    """Format one-line ``stderr`` summary for ignored plotting controls."""
    if not notes:
        return ""
    total = sum(int(n["count"]) for n in notes)
    parts = [
        f"{n['namelist']} ({n['count']}): {', '.join(n['names'])}"
        for n in notes
    ]
    return (
        f"note: ignored {total} non-default plotting control(s) "
        f"(deferred to {schema.IGNORED_PLOTTING_ISSUE}): " + "; ".join(parts)
    )


def load_control_meta_map(
    repo_root: pathlib.Path | None = None,
) -> dict[tuple[str, str], tuple[str, tuple[str, ...], str]]:
    """Load ``(namelist, key) -> (status, issues, notes)`` from map TOML."""
    root = _default_repo_root() if repo_root is None else repo_root.resolve()
    return _load_control_meta_map_cached(str(root / CONTROLS_MAP_DIR_REL))


@lru_cache(maxsize=4)
def _load_control_declared_type_map_cached(
    map_dir_str: str,
) -> dict[tuple[str, str], str]:
    map_dir = pathlib.Path(map_dir_str)
    if not map_dir.is_dir():
        return {}
    out: dict[tuple[str, str], str] = {}
    for frag_path in sorted(map_dir.glob("controls*.toml")):
        data = tomllib.loads(frag_path.read_text(encoding="utf-8"))
        for row in data.get("rows", ()):
            namelist = str(row.get("namelist", "")).strip().lower()
            mesa_name = str(row.get("mesa_name", "")).strip().lower()
            raw_type = row.get("type") or row.get("fortran_type")
            dtype = str(raw_type).strip() if raw_type is not None else ""
            if namelist and mesa_name and dtype:
                out[(namelist, mesa_name)] = dtype
    return out


def load_control_declared_type_map(
    repo_root: pathlib.Path | None = None,
) -> dict[tuple[str, str], str]:
    """Load ``(namelist, key) -> declared type`` from migration-map TOML."""
    root = _default_repo_root() if repo_root is None else repo_root.resolve()
    return _load_control_declared_type_map_cached(
        str(root / CONTROLS_MAP_DIR_REL)
    )


def _base_declared_type(declared_type: str) -> str:
    """Return the normalized type specifier before any top-level comma."""
    text = declared_type.strip().lower()
    depth = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            return text[:idx].strip()
    return text


def _coerce_value_for_declared_type(
    value: resolver.ControlScalar,
    declared_type: str | None,
) -> tuple[resolver.ControlScalar, bool]:
    """Coerce a control scalar only when the migration map declares a type."""
    if not declared_type:
        return value, False
    dt = _base_declared_type(declared_type)
    if dt in {
        "real",
        "double precision",
        "double",
        "float",
        "f64",
        "f32",
    } or dt.startswith("real("):
        if not isinstance(value, bool) and isinstance(value, int):
            return float(value), True
        return value, True
    if dt in {
        "integer",
        "int",
        "i32",
        "i64",
        "usize",
        "isize",
    } or dt.startswith("integer("):
        if isinstance(value, float) and value.is_integer():
            return int(value), True
        return value, True
    return value, True


def _find_extras_write_open_line(
    case_dir: pathlib.Path,
    extras_suite: str,
    target_filename: str,
) -> tuple[str, int] | None:
    """Locate a Fortran ``open(..., file='<target>')`` write in extras src."""
    pat = re.compile(
        r"\bopen\s*\(([^)]*\bfile\s*=\s*(['\"])"
        + re.escape(target_filename)
        + r"\2[^)]*)\)",
        re.IGNORECASE,
    )
    read_only_re = re.compile(
        r"\baction\s*=\s*['\"]read['\"]|\bstatus\s*=\s*['\"]old['\"]",
        re.IGNORECASE,
    )
    for fname in extras_analyzer.EXTRAS_FILES.get(extras_suite, ()):
        fpath = case_dir / "src" / fname
        if not fpath.is_file():
            continue
        raw_lines = fpath.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        # Join Fortran '&' continuation lines while tracking starting line.
        idx = 0
        while idx < len(raw_lines):
            start_line = idx + 1
            stmt = raw_lines[idx].split("!", 1)[0]
            while stmt.rstrip().endswith("&") and idx + 1 < len(raw_lines):
                idx += 1
                cont = raw_lines[idx].split("!", 1)[0].lstrip()
                if cont.startswith("&"):
                    cont = cont[1:]
                stmt = stmt.rstrip()[:-1] + " " + cont
            m = pat.search(stmt)
            if m and not read_only_re.search(m.group(1)):
                return fname, start_line
            idx += 1
    return None


def _partition_runtime_generated_includes(
    case_dir: pathlib.Path,
    extras_suite: str,
    stages: Sequence[resolver.StageResolution],
    errors: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[ConversionItem]]:
    """Split runtime-generated missing includes from fatal resolver errors."""
    stage_pos = {st.stage_id: (idx, st) for idx, st in enumerate(stages)}
    fatal: list[dict[str, Any]] = []
    runtime_items: list[ConversionItem] = []
    for err in errors:
        err_id = str(err.get("id", ""))
        err_stage = str(err.get("stage", ""))
        if err_id.startswith("CFG-INC-001:") and err_stage in stage_pos:
            idx, st = stage_pos[err_stage]
            if st.spec.optional or idx > 0:
                payload = err_id.split(":", 1)[1]
                inc_nl, sep, inc_name = payload.partition(".")
                if sep and inc_name:
                    writer = _find_extras_write_open_line(
                        case_dir, extras_suite, inc_name
                    )
                    if writer is not None:
                        fname, open_line = writer
                        prev_id = stages[idx - 1].stage_id if idx > 0 else ""
                        runtime_items.append(
                            ConversionItem(
                                category="runtime_generated_include",
                                stage=err_stage,
                                namelist=inc_nl,
                                key=inc_name,
                                source_file=f"src/{fname}",
                                source_line=open_line,
                                detail=(
                                    f"include '{inc_name}' produced at runtime "
                                    f"by {fname}:{open_line} (preceding stage: "
                                    f"{prev_id or 'none'})"
                                ),
                                report_status="mapped_with_note",
                            )
                        )
                        continue
        fatal.append(err)
    return fatal, runtime_items


def format_toml_key(key: str) -> str:
    """Format a TOML key bare when safe, otherwise as a quoted basic string."""
    if _BARE_TOML_KEY_RE.match(key):
        return key
    return json.dumps(key, ensure_ascii=False)


def format_toml_value(value: Any) -> str:
    """Serialize a scalar control value to exact round-trip TOML syntax."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "-inf" if value < 0.0 else "inf"
        rendered = repr(float(value))
        if "." not in rendered and "e" not in rendered and "E" not in rendered:
            rendered = f"{rendered}.0"
        return rendered
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise ValueError(f"Unsupported TOML scalar type: {type(value).__name__}")


def _coerce_value_for_default(
    value: resolver.ControlScalar,
    cp: resolver.ControlProvenance,
) -> resolver.ControlScalar:
    if isinstance(value, bool) or not isinstance(value, int):
        return value
    for ev in cp.history:
        if ev.kind == resolver.WriteKind.MESA_DEFAULT and isinstance(
            ev.value, float
        ):
            return float(value)
    return value


def _slot_sort_key(slot: str) -> tuple[tuple[int, int | str], ...]:
    parts: list[tuple[int, int | str]] = []
    for tok in slot.split(","):
        if tok.isdigit():
            parts.append((0, int(tok)))
        else:
            parts.append((1, tok))
    return tuple(parts)


def _toml_inline_comment(
    cp: resolver.ControlProvenance, slot: str | None = None
) -> str:
    chosen: resolver.WriteEvent | None = None
    for ev in reversed(cp.history):
        if ev.kind == resolver.WriteKind.MESA_DEFAULT:
            continue
        if slot is None or ev.subscript == slot:
            chosen = ev
            break
    if chosen is None:
        return ""
    loc = chosen.source.file
    if chosen.source.line is not None:
        loc = f"{loc}:{chosen.source.line}"
    extra = ""
    if cp.display_key and cp.display_key != cp.key:
        extra = f" (orig: {cp.display_key})"
    return f"  # {loc}{extra}"


def _format_component_table_prefix(suite: str, comp_name: str) -> str:
    idx = comp_name.removeprefix("star_")
    if suite == "binary":
        return f"binary.star{idx}"
    return f"multi_stars.star{idx}"


def _detect_suite(
    case_dir: pathlib.Path,
    stages: Sequence[resolver.StageResolution],
    suite_hint: str | None = None,
) -> str:
    if suite_hint is not None:
        if suite_hint not in ALLOWED_SUITES:
            raise ConversionConfigError(
                [f"run.suite {suite_hint!r} not in {sorted(ALLOWED_SUITES)}"]
            )
        return suite_hint
    if case_dir.parent.name == "test_suite" and case_dir.parent.parent.name in {
        "star",
        "binary",
        "astero",
    }:
        return case_dir.parent.parent.name
    seen_secs: set[str] = set()
    has_binary_comp = False
    for st in stages:
        if (
            st.components
            and not (case_dir / "inlist_multi_stars_job").is_file()
        ):
            has_binary_comp = True
        for (sec, _), cp in st.resolved.items():
            if not cp.is_default_only:
                seen_secs.add(sec)
    if has_binary_comp or seen_secs & {"binary_job", "binary_controls"}:
        return "binary"
    if "astero_search_controls" in seen_secs:
        return "astero"
    return "star"


def _detect_env_vars(case_dir: pathlib.Path) -> tuple[str, ...]:
    found: set[str] = set()
    for name in ("rn", "re"):
        script = case_dir / name
        if script.is_file():
            text = script.read_text(encoding="utf-8", errors="replace")
            found.update(_ENV_VAR_RE.findall(text))
    return tuple(sorted(found))


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_inputs_block(
    resolved: Mapping[tuple[str, str], resolver.ControlProvenance],
    case_dir: pathlib.Path,
    *,
    include_conventional_columns: bool,
    include_restart_info: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], set[tuple[str, str]]]:
    inputs: dict[str, Any] = {}
    consumed: set[tuple[str, str]] = set()

    for flag_key, state_name, path_key in _INITIAL_STATE_FLAGS:
        cp = resolved.get(("star_job", flag_key))
        if cp is None or cp.is_default_only:
            continue
        if cp.effective_value is True and "initial_state" not in inputs:
            inputs["initial_state"] = state_name
            consumed.add(("star_job", flag_key))
            if path_key is not None:
                pcp = resolved.get(("star_job", path_key))
                if (
                    pcp is not None
                    and not pcp.is_default_only
                    and isinstance(pcp.effective_value, str)
                    and pcp.effective_value
                ):
                    dst = (
                        "load_photo"
                        if state_name == "photo_file"
                        else "load_model"
                    )
                    inputs[dst] = pcp.effective_value
                    consumed.add(("star_job", path_key))

    for sec, key, dst in _INPUT_FILE_CONTROLS:
        cp = resolved.get((sec, key))
        if (
            cp is not None
            and not cp.is_default_only
            and isinstance(cp.effective_value, str)
            and cp.effective_value
        ):
            inputs.setdefault(dst, cp.effective_value)
            consumed.add((sec, key))

    if include_conventional_columns:
        for fname, dst in _CONVENTIONAL_COLUMN_FILES:
            if (case_dir / fname).is_file():
                inputs.setdefault(dst, fname)

    if include_restart_info and include_restart_info.get("has_restart_photo"):
        photo_name = include_restart_info.get("restart_photo")
        if isinstance(photo_name, str) and photo_name:
            inputs.setdefault("restart_photo", photo_name)

    sha_map: dict[str, str] = {}
    for field_name in (
        "load_model",
        "load_photo",
        "restart_photo",
        "uniform_xa_file",
        "zams_file",
        "net_file",
        "history_columns_file",
        "profile_columns_file",
        "binary_history_columns_file",
    ):
        rel = inputs.get(field_name)
        if not isinstance(rel, str) or not rel:
            continue
        cand = pathlib.Path(rel)
        if not cand.is_absolute():
            cand = case_dir / rel
        if cand.is_file():
            sha_map[field_name] = _sha256_file(cand)
    if sha_map:
        inputs["sha256"] = dict(sorted(sha_map.items()))

    return inputs, consumed


def _parse_multi_stars_job(
    case_dir: pathlib.Path,
) -> dict[str, list[resolver.ParsedAssignment]]:
    path = case_dir / "inlist_multi_stars_job"
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = resolver.parse_fortran_namelist(
        text, file_label="inlist_multi_stars_job"
    )
    out: dict[str, list[resolver.ParsedAssignment]] = {}
    for blk in blocks:
        if blk.namelist != "multi_stars_job":
            continue
        for asn in blk.assignments:
            if asn.is_null or asn.key == "inlist_names":
                continue
            key = (
                f"{asn.key}({asn.subscript})"
                if asn.subscript is not None
                else asn.key
            )
            out.setdefault(key, []).append(asn)
    return out


def _render_inputs_toml(
    table_name: str, inputs: Mapping[str, Any]
) -> list[str]:
    lines: list[str] = [f"[{table_name}]"]
    for key in sorted(inputs):
        if key == "sha256":
            continue
        lines.append(
            f"{format_toml_key(key)} = {format_toml_value(inputs[key])}"
        )
    sha_map = inputs.get("sha256")
    if isinstance(sha_map, Mapping) and sha_map:
        lines.append("")
        lines.append(f"[{table_name}.sha256]")
        for key in sorted(sha_map):
            lines.append(
                f"{format_toml_key(key)} = {format_toml_value(sha_map[key])}"
            )
    lines.append("")
    return lines


def _render_control_section(
    table_name: str,
    entries: Sequence[tuple[str, resolver.ControlProvenance, str | None, Any]],
) -> list[str]:
    lines: list[str] = [f"[{table_name}]"]
    for rendered_key, cp, slot, val in entries:
        comment = _toml_inline_comment(cp, slot)
        lines.append(
            f"{format_toml_key(rendered_key)} = "
            f"{format_toml_value(val)}{comment}"
        )
    lines.append("")
    return lines


def _collect_section_entries(
    stage_id: str,
    resolved: Mapping[tuple[str, str], resolver.ControlProvenance],
    *,
    consumed_inputs: set[tuple[str, str]],
    keep_pgstar: bool,
    flatten_inlist_names: bool,
    status_map: Mapping[tuple[str, str], str],
    meta_map: Mapping[tuple[str, str], tuple[str, tuple[str, ...], str]],
    declared_type_map: Mapping[tuple[str, str], str],
    items: list[ConversionItem],
    unimplemented_errors: list[str],
    omitted_pgstar_counts: Counter[str],
    prov_entries: list[dict[str, Any]],
    plot_support_map: Mapping[tuple[str, str], tuple[str, str]] | None = None,
    ignored_plotting_by_nl: dict[str, set[str]] | None = None,
) -> dict[str, list[tuple[str, resolver.ControlProvenance, str | None, Any]]]:
    sections: dict[
        str, list[tuple[str, resolver.ControlProvenance, str | None, Any]]
    ] = {}
    for sec, key in sorted(resolved):
        cp = resolved[(sec, key)]
        if cp.is_default_only:
            continue
        non_default_events = [
            ev
            for ev in cp.history
            if ev.kind != resolver.WriteKind.MESA_DEFAULT
        ]
        last_ev = non_default_events[-1] if non_default_events else None
        src_file = last_ev.source.file if last_ev is not None else ""
        src_line = last_ev.source.line if last_ev is not None else None

        # Always record non-default entries in sidecar provenance.
        history_dicts = [ev.to_dict() for ev in non_default_events]
        declared_type = declared_type_map.get((sec, key))
        written_slots: list[str] = []
        if cp.element_values:
            if any(
                ev.subscript == ":" and ev.value is not None
                for ev in non_default_events
            ):
                written_slots = sorted(cp.element_values, key=_slot_sort_key)
            else:
                written_set = {
                    ev.subscript
                    for ev in non_default_events
                    if ev.subscript is not None
                    and ev.value is not None
                    and ev.subscript in cp.element_values
                }
                written_slots = sorted(written_set, key=_slot_sort_key)
            if not written_slots:
                continue
            for slot in written_slots:
                slot_val, _ = _coerce_value_for_declared_type(
                    cp.element_values[slot], declared_type
                )
                slot_hist = [
                    ev.to_dict()
                    for ev in non_default_events
                    if ev.subscript == slot or ev.subscript == ":"
                ]
                prov_entries.append(
                    {
                        "stage": stage_id,
                        "namelist": sec,
                        "key": f"{key}({slot})",
                        "display_key": cp.display_key or key,
                        "effective_value": slot_val,
                        "history": slot_hist,
                    }
                )
        else:
            scalar_val, _ = _coerce_value_for_declared_type(
                cp.effective_value,  # type: ignore[arg-type]
                declared_type,
            )
            prov_entries.append(
                {
                    "stage": stage_id,
                    "namelist": sec,
                    "key": key,
                    "display_key": cp.display_key or key,
                    "effective_value": scalar_val,
                    "history": history_dicts,
                }
            )

        if _INCLUDE_KEY_RE.match(key):
            items.append(
                ConversionItem(
                    category="flattened_override",
                    stage=stage_id,
                    namelist=sec,
                    key=key,
                    source_file=src_file,
                    source_line=src_line,
                    detail="include directive expanded during conversion",
                    report_status="mapped_with_note",
                )
            )
            continue

        if (
            flatten_inlist_names
            and sec == "binary_job"
            and key == "inlist_names"
        ):
            items.append(
                ConversionItem(
                    category="flattened_override",
                    stage=stage_id,
                    namelist=sec,
                    key=key,
                    source_file=src_file,
                    source_line=src_line,
                    detail="flattened into [binary.star1/star2.*]",
                    report_status="mapped_with_note",
                )
            )
            continue

        if (
            plot_support_map is not None
            and ignored_plotting_by_nl is not None
            and sec in schema.PLOT_SUPPORT_NAMELISTS
        ):
            ps_check, _po_check = plot_support_map.get((sec, key), ("", ""))
            if ps_check == "ignored" and _is_non_default_plotting_value(
                cp, non_default_events
            ):
                ignored_plotting_by_nl.setdefault(sec, set()).add(key)

        if sec in GUI_SECTIONS and not keep_pgstar:
            omitted_pgstar_counts[sec] += 1
            ps_val = (
                plot_support_map.get((sec, key), ("", ""))[0]
                if plot_support_map is not None
                else ""
            )
            if ps_val == "ignored":
                pg_detail = (
                    "omitted by default; ignored by spyres.plotting "
                    f"(deferred to {schema.IGNORED_PLOTTING_ISSUE})"
                )
            elif ps_val in {"honoured", "approximated"}:
                pg_detail = (
                    f"omitted by default; {ps_val} by spyres.plotting "
                    "(use --keep-pgstar to keep)"
                )
            else:
                pg_detail = "omitted by default (use --keep-pgstar to keep)"
            items.append(
                ConversionItem(
                    category="headless_plotting",
                    stage=stage_id,
                    namelist=sec,
                    key=key,
                    source_file=src_file,
                    source_line=src_line,
                    detail=pg_detail,
                    report_status="na_headless",
                )
            )
            continue

        if (sec, key) in consumed_inputs:
            items.append(
                ConversionItem(
                    category="converted",
                    stage=stage_id,
                    namelist=sec,
                    key=key,
                    source_file=src_file,
                    source_line=src_line,
                    detail="translated into [inputs]",
                    report_status="mapped_with_note",
                )
            )
            continue

        mapped_status = status_map.get((sec, key), "")
        _meta_status, mapped_issues, mapped_notes = meta_map.get(
            (sec, key), (mapped_status, (), "")
        )
        if mapped_status == "headless_plotting":
            cat = "headless_plotting"
        elif mapped_status == "unused":
            cat = "unused"
        elif mapped_status in {"unimplemented", "deferred"}:
            cat = "unimplemented"
        else:
            cat = "converted"

        item_status = classify_conversion_item(
            cat, control_status=mapped_status
        )
        item_detail = ""
        if mapped_status == "partial":
            item_detail = mapped_notes or "partially mapped in SPYRES"
        elif mapped_status == "inert_unless_enabled":
            item_detail = (
                mapped_notes
                or "inert unless its enabling control is set to true"
            )
        elif mapped_status == "not_applicable":
            item_detail = (
                mapped_notes or "terminal logging or diagnostic trace flag"
            )
        elif mapped_status == "unused":
            item_detail = (
                mapped_notes
                or "accepted at load; unread in upstream MESA 26.4.1"
            )
        elif mapped_status in {"unimplemented", "deferred"}:
            cite = ", ".join(mapped_issues) if mapped_issues else "unlinked"
            item_detail = f"{mapped_status} control ({cite})" + (
                f": {mapped_notes}" if mapped_notes else ""
            )
            unimplemented_errors.append(
                f"{sec}.{key} is {mapped_status} ({cite})"
            )

        if cp.element_values:
            for slot in written_slots:
                slot_events = [
                    ev
                    for ev in non_default_events
                    if ev.subscript == slot or ev.subscript == ":"
                ]
                slot_last = slot_events[-1] if slot_events else last_ev
                slot_file = (
                    slot_last.source.file if slot_last is not None else src_file
                )
                slot_line = (
                    slot_last.source.line if slot_last is not None else src_line
                )
                slot_val, type_known = _coerce_value_for_declared_type(
                    cp.element_values[slot], declared_type
                )
                rendered_key = f"{key}({slot})"
                if not type_known:
                    items.append(
                        ConversionItem(
                            category="type_unknown",
                            stage=stage_id,
                            namelist=sec,
                            key=rendered_key,
                            source_file=slot_file,
                            source_line=slot_line,
                            detail=(
                                f"type unknown ({TYPE_COLUMN_FOLLOWUP_ISSUE})"
                            ),
                            report_status="mapped_with_note",
                            issues=(TYPE_COLUMN_FOLLOWUP_ISSUE,),
                        )
                    )
                if len(slot_events) > 1:
                    items.append(
                        ConversionItem(
                            category="flattened_override",
                            stage=stage_id,
                            namelist=sec,
                            key=rendered_key,
                            source_file=slot_file,
                            source_line=slot_line,
                            detail=(
                                f"{len(slot_events) - 1} superseded write(s)"
                            ),
                            report_status="mapped_with_note",
                        )
                    )
                sections.setdefault(sec, []).append(
                    (rendered_key, cp, slot, slot_val)
                )
                items.append(
                    ConversionItem(
                        category=cat,
                        stage=stage_id,
                        namelist=sec,
                        key=rendered_key,
                        source_file=slot_file,
                        source_line=slot_line,
                        detail=item_detail,
                        report_status=item_status,
                        issues=mapped_issues,
                    )
                )
        else:
            scalar_val, type_known = _coerce_value_for_declared_type(
                cp.effective_value,  # type: ignore[arg-type]
                declared_type,
            )
            if not type_known:
                items.append(
                    ConversionItem(
                        category="type_unknown",
                        stage=stage_id,
                        namelist=sec,
                        key=key,
                        source_file=src_file,
                        source_line=src_line,
                        detail=f"type unknown ({TYPE_COLUMN_FOLLOWUP_ISSUE})",
                        report_status="mapped_with_note",
                        issues=(TYPE_COLUMN_FOLLOWUP_ISSUE,),
                    )
                )
            if len(non_default_events) > 1:
                items.append(
                    ConversionItem(
                        category="flattened_override",
                        stage=stage_id,
                        namelist=sec,
                        key=key,
                        source_file=src_file,
                        source_line=src_line,
                        detail=(
                            f"{len(non_default_events) - 1} superseded write(s)"
                        ),
                        report_status="mapped_with_note",
                    )
                )
            sections.setdefault(sec, []).append((key, cp, None, scalar_val))
            items.append(
                ConversionItem(
                    category=cat,
                    stage=stage_id,
                    namelist=sec,
                    key=key,
                    source_file=src_file,
                    source_line=src_line,
                    detail=item_detail,
                    report_status=item_status,
                    issues=mapped_issues,
                )
            )

    return sections


def _render_provenance_toml(
    config_file: str,
    config_sha256: str,
    entries: Sequence[Mapping[str, Any]],
    *,
    notes: Sequence[Mapping[str, Any]] = (),
) -> str:
    lines: list[str] = [
        f"# {pathlib.PurePosixPath(config_file).stem}.provenance.toml "
        f"(companion sidecar for {config_file})",
        f"schema = {format_toml_value(PROVENANCE_SCHEMA_TAG)}",
        f"config_file = {format_toml_value(config_file)}",
        f"config_sha256 = {format_toml_value(config_sha256)}",
        "",
    ]
    for entry in entries:
        lines.extend(
            [
                "[[entries]]",
                f"stage = {format_toml_value(str(entry['stage']))}",
                f"namelist = {format_toml_value(str(entry['namelist']))}",
                f"key = {format_toml_value(str(entry['key']))}",
            ]
        )
        display_key = str(entry.get("display_key", ""))
        base_key = str(entry["key"]).split("(", 1)[0]
        if display_key and display_key != base_key:
            lines.append(f"original_key = {format_toml_value(display_key)}")
        eff = entry["effective_value"]
        if eff is not None:
            lines.append(f"effective_value = {format_toml_value(eff)}")
        lines.append("")
        for ev in entry.get("history", ()):
            lines.append("  [[entries.history]]")
            lines.append(f"  seq = {int(ev['seq'])}")
            lines.append(f"  kind = {format_toml_value(str(ev['kind']))}")
            if ev.get("value") is not None:
                lines.append(f"  value = {format_toml_value(ev['value'])}")
            if ev.get("subscript") is not None:
                lines.append(
                    f"  subscript = {format_toml_value(str(ev['subscript']))}"
                )
            lines.append(f"  file = {format_toml_value(str(ev['file']))}")
            if ev.get("line") is not None:
                lines.append(f"  line = {int(ev['line'])}")
            chain = [str(c) for c in ev.get("include_chain", ())]
            chain_toml = ", ".join(format_toml_value(c) for c in chain)
            lines.append(f"  include_chain = [{chain_toml}]")
            lines.append("")
    for note in notes:
        lines.extend(
            [
                "[[notes]]",
                f"kind = {format_toml_value(str(note['kind']))}",
                f"namelist = {format_toml_value(str(note['namelist']))}",
                f"count = {int(note['count'])}",
                "names = ["
                + ", ".join(format_toml_value(str(n)) for n in note["names"])
                + "]",
                f"issue = {format_toml_value(str(note['issue']))}",
                f"message = {format_toml_value(str(note['message']))}",
                "",
            ]
        )
    return "\n".join(lines).rstrip("\n") + "\n"


def _ranges_overlap(
    a_specs: tuple[tuple[int, int] | None, ...],
    b_specs: tuple[tuple[int, int] | None, ...],
) -> bool:
    if len(a_specs) != len(b_specs):
        return False
    for a_dim, b_dim in zip(a_specs, b_specs, strict=True):
        if a_dim is None or b_dim is None:
            continue
        if max(a_dim[0], b_dim[0]) <= min(a_dim[1], b_dim[1]):
            continue
        return False
    return True


def _validate_namelist_table(
    table_label: str,
    section: str,
    table: Mapping[str, Any],
    key_inventory: Mapping[str, frozenset[str]],
    errors: list[str],
) -> None:
    allowed_keys = key_inventory.get(section)
    seen_ranges: dict[
        str, list[tuple[str, tuple[tuple[int, int] | None, ...]]]
    ] = {}
    for raw_key, val in table.items():
        if isinstance(val, dict):
            errors.append(
                f"{table_label}.{raw_key}: nested slot objects are forbidden; "
                "use quoted canonical subscript keys"
            )
            continue
        if isinstance(val, list):
            errors.append(
                f"{table_label}.{raw_key}: list values are forbidden in "
                "namelist tables; emit one quoted key per element"
            )
            continue
        sub_match = _SUBSCRIPT_KEY_RE.match(raw_key)
        if sub_match is not None:
            base_key = sub_match.group(1)
            raw_sub = sub_match.group(2)
            if any(ch.isspace() for ch in raw_sub):
                errors.append(
                    f"{table_label}.{raw_key}: inner whitespace in subscript"
                )
            if _INCLUDE_KEY_RE.match(base_key):
                errors.append(
                    f"{table_label}.{raw_key}: unexpanded include directive"
                )
                continue
            dims = raw_sub.split(",")
            parsed_dims: list[tuple[int, int] | None] = []
            is_broadcast = all(d == ":" for d in dims)
            bad_dim = False
            for d_idx, dim in enumerate(dims):
                dm = _DIM_SPEC_RE.match(dim)
                if dm is None:
                    errors.append(
                        f"{table_label}.{raw_key}: invalid subscript {dim!r}"
                    )
                    bad_dim = True
                    break
                if dim == ":":
                    parsed_dims.append(None)
                else:
                    lo = int(dm.group(1))
                    hi = int(dm.group(2)) if dm.group(2) is not None else lo
                    if lo > hi:
                        errors.append(
                            f"{table_label}.{raw_key}: slice bound {lo} > {hi}"
                        )
                        bad_dim = True
                        break
                    min_idx = (
                        0
                        if (
                            d_idx == 0
                            and (section, base_key)
                            in resolver.ZERO_BASED_DIM0_KEYS
                        )
                        else 1
                    )
                    if lo < min_idx:
                        errors.append(
                            f"{table_label}.{raw_key}: index {lo} below "
                            f"minimum {min_idx}"
                        )
                        bad_dim = True
                        break
                    parsed_dims.append((lo, hi))
            if not bad_dim and not is_broadcast:
                dim_tup = tuple(parsed_dims)
                for prev_key, prev_dims in seen_ranges.get(base_key, ()):
                    if _ranges_overlap(prev_dims, dim_tup):
                        errors.append(
                            f"{table_label}: overlapping subscript keys "
                            f"{prev_key!r} and {raw_key!r}"
                        )
                seen_ranges.setdefault(base_key, []).append((raw_key, dim_tup))
        else:
            if not _LOWER_KEY_RE.match(raw_key):
                errors.append(
                    f"{table_label}.{raw_key}: key must be canonical lowercase"
                )
                continue
            base_key = raw_key
            if _INCLUDE_KEY_RE.match(base_key):
                errors.append(
                    f"{table_label}.{raw_key}: unexpanded include directive"
                )
                continue

        if allowed_keys is not None and base_key not in allowed_keys:
            errors.append(
                f"{table_label}.{raw_key}: unknown {section} control key "
                f"{base_key!r}"
            )


def _validate_inputs_table(label: str, table: Any, errors: list[str]) -> None:
    if not isinstance(table, Mapping):
        errors.append(f"{label}: must be a TOML table")
        return
    unknown = sorted(set(table) - ALLOWED_INPUTS_KEYS)
    if unknown:
        errors.append(f"{label}: unknown key(s) {unknown}")
    init_state = table.get("initial_state")
    if init_state is not None and init_state not in ALLOWED_INITIAL_STATES:
        errors.append(f"{label}.initial_state: invalid value {init_state!r}")
    sha = table.get("sha256")
    if sha is not None:
        if not isinstance(sha, Mapping):
            errors.append(f"{label}.sha256: must be a TOML table")
        else:
            for k, v in sha.items():
                if not isinstance(v, str) or not v:
                    errors.append(
                        f"{label}.sha256.{k}: must be a non-empty string"
                    )


def _validate_extras_table(label: str, table: Any, errors: list[str]) -> None:
    if not isinstance(table, Mapping):
        errors.append(f"{label}: must be a TOML table")
        return
    unknown = sorted(set(table) - ALLOWED_EXTRAS_KEYS)
    if unknown:
        errors.append(f"{label}: unknown key(s) {unknown}")
    lang = table.get("language")
    if lang is not None and lang not in ALLOWED_EXTRAS_LANGUAGES:
        errors.append(f"{label}.language: invalid value {lang!r}")
    status = table.get("status")
    if status is not None and status not in ALLOWED_EXTRAS_STATUSES:
        errors.append(f"{label}.status: invalid value {status!r}")


def _validate_policy_table(label: str, table: Any, errors: list[str]) -> None:
    if not isinstance(table, Mapping):
        errors.append(f"{label}: must be a TOML table")
        return
    unknown = sorted(set(table) - ALLOWED_POLICY_KEYS)
    if unknown:
        errors.append(f"{label}: unknown key(s) {unknown}")
    mode = table.get("mode")
    if mode is not None and mode not in ALLOWED_POLICY_MODES:
        errors.append(f"{label}.mode: invalid value {mode!r}")
    acks = table.get("acknowledge")
    if acks is not None:
        if not isinstance(acks, list) or not all(
            isinstance(a, str) for a in acks
        ):
            errors.append(f"{label}.acknowledge: must be a list of strings")
        else:
            for ack in acks:
                if _BLANKET_ACK_RE.match(ack):
                    errors.append(
                        f"{label}.acknowledge: blanket wildcard {ack!r} "
                        "is forbidden"
                    )


def _validate_component_group(
    label: str,
    group: Any,
    key_inventory: Mapping[str, frozenset[str]],
    errors: list[str],
    *,
    allow_job: bool = False,
) -> None:
    if not isinstance(group, Mapping):
        errors.append(f"{label}: must be a TOML table")
        return
    allowed_names = {"star1", "star2"}
    if allow_job:
        allowed_names.add("multi_stars_job")
    unknown_comps = sorted(set(group) - allowed_names)
    if unknown_comps:
        errors.append(f"{label}: unknown subtable(s) {unknown_comps}")
    allowed_secs = {*STAR_SECTIONS, "pgstar", "inputs"}
    for comp_name, comp_tbl in group.items():
        if comp_name == "multi_stars_job":
            if not isinstance(comp_tbl, Mapping):
                errors.append(f"{label}.{comp_name}: must be a TOML table")
            continue
        if not isinstance(comp_tbl, Mapping):
            errors.append(f"{label}.{comp_name}: must be a TOML table")
            continue
        bad_secs = sorted(set(comp_tbl) - allowed_secs)
        if bad_secs:
            errors.append(
                f"{label}.{comp_name}: disallowed section(s) {bad_secs}"
            )
        for sec, sec_tbl in comp_tbl.items():
            if sec == "inputs":
                _validate_inputs_table(
                    f"{label}.{comp_name}.inputs", sec_tbl, errors
                )
            elif sec in allowed_secs:
                if not isinstance(sec_tbl, Mapping):
                    errors.append(
                        f"{label}.{comp_name}.{sec}: must be a TOML table"
                    )
                else:
                    _validate_namelist_table(
                        f"{label}.{comp_name}.{sec}",
                        sec,
                        sec_tbl,
                        key_inventory,
                        errors,
                    )


def validate_config_dict(
    data: Mapping[str, Any],
    *,
    repo_root: pathlib.Path | None = None,
    key_inventory: Mapping[str, frozenset[str]] | None = None,
) -> list[str]:
    """Validate a parsed ``spyres-config/1`` mapping and return error list."""
    inv = (
        load_namelist_key_inventory(repo_root)
        if key_inventory is None
        else key_inventory
    )
    errors: list[str] = []

    if "provenance" in data:
        errors.append(
            "provenance: inline [provenance] table is forbidden; use companion "
            "<config>.provenance.toml"
        )
    unknown_root = sorted(set(data) - ALLOWED_ROOT_KEYS)
    if unknown_root:
        errors.append(f"root: unknown top-level key(s) {unknown_root}")

    if data.get("schema") != CONFIG_SCHEMA_TAG:
        errors.append(
            f"schema: expected {CONFIG_SCHEMA_TAG!r}, "
            f"got {data.get('schema')!r}"
        )
    if data.get("mesa_release") != MESA_RELEASE:
        errors.append(
            f"mesa_release: expected {MESA_RELEASE!r}, "
            f"got {data.get('mesa_release')!r}"
        )

    run = data.get("run")
    suite = ""
    if not isinstance(run, Mapping):
        errors.append("run: missing or non-table [run] block")
    else:
        unknown_run = sorted(set(run) - ALLOWED_RUN_KEYS)
        if unknown_run:
            errors.append(f"run: unknown key(s) {unknown_run}")
        raw_suite = run.get("suite")
        if raw_suite not in ALLOWED_SUITES:
            errors.append(
                f"run.suite: expected one of {sorted(ALLOWED_SUITES)}, "
                f"got {raw_suite!r}"
            )
        else:
            suite = str(raw_suite)
        if run.get("physics") not in ALLOWED_PHYSICS:
            errors.append(
                f"run.physics: expected one of {sorted(ALLOWED_PHYSICS)}, "
                f"got {run.get('physics')!r}"
            )
        arith = run.get("arithmetic", "strict")
        if arith not in ALLOWED_ARITHMETIC:
            errors.append(f"run.arithmetic: invalid value {arith!r}")
        backend = run.get("backend", "rust")
        if backend not in ALLOWED_BACKENDS:
            errors.append(f"run.backend: invalid value {backend!r}")
        threads = run.get("threads")
        if threads is not None and (
            isinstance(threads, bool)
            or not isinstance(threads, int)
            or threads < 1
        ):
            errors.append(
                f"run.threads: expected integer >= 1, got {threads!r}"
            )
        seed = run.get("seed")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
        ):
            errors.append(f"run.seed: expected integer >= 0, got {seed!r}")

    if "inputs" in data:
        _validate_inputs_table("inputs", data["inputs"], errors)
    if "extras" in data:
        _validate_extras_table("extras", data["extras"], errors)
    if "policy" in data:
        _validate_policy_table("policy", data["policy"], errors)

    def _check_scoped_sections(prefix: str, tbl: Mapping[str, Any]) -> None:
        if suite == "binary":
            for sec in STAR_SECTIONS:
                if sec in tbl:
                    errors.append(
                        f"{prefix}{sec}: top-level star section forbidden for "
                        "suite='binary'; use [binary.star1.*]/[binary.star2.*]"
                    )
            if "pgstar" in tbl:
                errors.append(
                    f"{prefix}pgstar: forbidden for suite='binary'; use "
                    "[pgbinary] or [binary.star1.pgstar]"
                )
        else:
            for sec in (*BINARY_SECTIONS, "binary", "pgbinary"):
                if sec in tbl:
                    errors.append(
                        f"{prefix}{sec}: only allowed when run.suite='binary'"
                    )
        if suite != "astero":
            for sec in (*ASTERO_SECTIONS, "astero_pgstar_controls"):
                if sec in tbl:
                    errors.append(
                        f"{prefix}{sec}: only allowed when run.suite='astero'"
                    )
        if suite != "star" and "multi_stars" in tbl:
            errors.append(
                f"{prefix}multi_stars: only allowed when run.suite='star'"
            )

        for sec in (
            *STAR_SECTIONS,
            *BINARY_SECTIONS,
            *ASTERO_SECTIONS,
            *GUI_SECTIONS,
        ):
            if sec not in tbl:
                continue
            sec_tbl = tbl[sec]
            if not isinstance(sec_tbl, Mapping):
                errors.append(f"{prefix}{sec}: must be a TOML table")
            else:
                _validate_namelist_table(
                    f"{prefix}{sec}", sec, sec_tbl, inv, errors
                )
        if "binary" in tbl:
            _validate_component_group(
                f"{prefix}binary", tbl["binary"], inv, errors
            )
        if "multi_stars" in tbl:
            _validate_component_group(
                f"{prefix}multi_stars",
                tbl["multi_stars"],
                inv,
                errors,
                allow_job=True,
            )

    _check_scoped_sections("", data)

    stages = data.get("stages")
    if stages is not None:
        if not isinstance(stages, list):
            errors.append("stages: must be an array of tables ([[stages]])")
        else:
            for idx, st in enumerate(stages):
                label = f"stages[{idx}]"
                if not isinstance(st, Mapping):
                    errors.append(f"{label}: must be a TOML table")
                    continue
                unknown_st = sorted(set(st) - ALLOWED_STAGE_KEYS)
                if unknown_st:
                    errors.append(f"{label}: unknown key(s) {unknown_st}")
                if not isinstance(st.get("name"), str) or not st["name"]:
                    errors.append(f"{label}.name: required non-empty string")
                handoff = st.get("handoff")
                if handoff not in ALLOWED_HANDOFFS:
                    errors.append(
                        f"{label}.handoff: expected one of "
                        f"{sorted(ALLOWED_HANDOFFS)}, got {handoff!r}"
                    )
                if "pre_copy" in st:
                    pre_copy = st["pre_copy"]
                    if not isinstance(pre_copy, list):
                        errors.append(
                            f"{label}.pre_copy: must be an array of "
                            "{src, dst} tables"
                        )
                    else:
                        for cidx, entry in enumerate(pre_copy):
                            clabel = f"{label}.pre_copy[{cidx}]"
                            if not isinstance(entry, Mapping):
                                errors.append(f"{clabel}: must be a TOML table")
                                continue
                            keys = set(entry)
                            if keys != {"src", "dst"}:
                                errors.append(
                                    f"{clabel}: expected exact keys "
                                    f"['dst', 'src'], got {sorted(keys)}"
                                )
                                continue
                            for field in ("src", "dst"):
                                val = entry.get(field)
                                if not isinstance(val, str) or not val.strip():
                                    errors.append(
                                        f"{clabel}.{field}: required "
                                        "non-empty string"
                                    )
                if "inputs" in st:
                    _validate_inputs_table(
                        f"{label}.inputs", st["inputs"], errors
                    )
                if "extras" in st:
                    _validate_extras_table(
                        f"{label}.extras", st["extras"], errors
                    )
                _check_scoped_sections(f"{label}.", st)

    return errors


def validate_config_toml(
    text: str,
    *,
    repo_root: pathlib.Path | None = None,
    key_inventory: Mapping[str, frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Parse TOML text and validate it against ``spyres-config/1``."""
    data = tomllib.loads(text)
    errors = validate_config_dict(
        data, repo_root=repo_root, key_inventory=key_inventory
    )
    if errors:
        raise ConversionConfigError(errors)
    return data


def _stage_handoff_and_paths(
    idx: int,
    stage: resolver.StageResolution,
    prev_stage: resolver.StageResolution | None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {"name": stage.stage_id}
    if stage.spec.optional:
        meta["optional"] = True
        if stage.spec.fallback_model:
            meta["fallback_model"] = stage.spec.fallback_model
        if stage.spec.fallback_checkpoint:
            meta["fallback_checkpoint"] = stage.spec.fallback_checkpoint
    if stage.spec.pre_copies:
        meta["pre_copy"] = [
            {"src": s, "dst": d} for s, d in stage.spec.pre_copies
        ]
    loads_photo = stage.get("star_job", "load_saved_photo", False) is True
    loads_model = stage.get("star_job", "load_saved_model", False) is True
    if idx == 0:
        handoff = "fresh"
    elif loads_photo:
        handoff = "saved_photo"
    elif loads_model or (prev_stage is not None and prev_stage.spec.output_mod):
        handoff = "saved_model"
    else:
        handoff = "fresh"
    meta["handoff"] = handoff
    if loads_model:
        in_mod = stage.get("star_job", "load_model_filename", "")
        if isinstance(in_mod, str) and in_mod:
            meta["input_model"] = in_mod
    if loads_photo:
        in_photo = stage.get("star_job", "load_photo_filename", "")
        if isinstance(in_photo, str) and in_photo:
            meta["input_photo"] = in_photo
    if stage.spec.output_mod:
        meta["output_model"] = stage.spec.output_mod
    if stage.spec.logs_dir:
        meta["logs_dir"] = stage.spec.logs_dir
    return meta


def convert_case(
    case_dir: pathlib.Path | str,
    *,
    mesa_dir: pathlib.Path | str | None = None,
    keep_pgstar: bool = False,
    suite: str | None = None,
    skip_optional: bool = False,
    config_file: str = "spyres.toml",
    repo_root: pathlib.Path | None = None,
    validate: bool = True,
    migration_map: store.MigrationMap | None = None,
) -> ConversionResult:
    """Resolve and convert a MESA 26.4.1 work directory to ``spyres-config/1``.

    Args:
        case_dir: MESA case directory containing ``rn`` and/or ``inlist``.
        mesa_dir: Optional MESA 26.4.1 root directory for ``.defaults``.
        keep_pgstar: Keep ``[pgstar]``, ``[pgbinary]``, and
            ``[astero_pgstar_controls]`` tables instead of omitting them.
        suite: Optional explicit ``run.suite`` override.
        skip_optional: Honor ``MESA_SKIP_OPTIONAL`` branches in ``rn``.
        config_file: File name recorded in the companion provenance sidecar.
        repo_root: Optional SPYRES repo root for key inventory and map status.
        validate: Raise :class:`ConversionConfigError` if validation fails.
        migration_map: Optional preloaded :class:`store.MigrationMap` reused
            across multi-case sweeps.

    Returns:
        :class:`ConversionResult` with TOML text, sidecar provenance, and
        structured item accounting.
    """
    cdir = pathlib.Path(case_dir).resolve()
    res = resolver.resolve_case(
        cdir,
        mesa_dir=mesa_dir,
        skip_optional=skip_optional,
        run_conflict_rules=True,
    )
    resolved_suite = _detect_suite(cdir, res.stages, suite_hint=suite)
    extras_suite = "star" if resolved_suite == "rsp" else resolved_suite
    fatal_errors, runtime_inc_items = _partition_runtime_generated_includes(
        cdir, extras_suite, res.stages, res.errors
    )
    if fatal_errors:
        err_msgs = [
            f"{err.get('id', 'CFG-ERR')}: {err.get('message', err)}"
            for err in fatal_errors
        ]
        raise ConversionConfigError(err_msgs)
    status_map = load_control_status_map(repo_root)
    meta_map = load_control_meta_map(repo_root)
    declared_type_map = load_control_declared_type_map(repo_root)
    plot_support_map = load_control_plot_support_map(repo_root)
    key_inventory = load_namelist_key_inventory(repo_root)
    env_vars = _detect_env_vars(cdir)
    column_lists: dict[str, str] = {}
    for fname, dst in _CONVENTIONAL_COLUMN_FILES:
        if (cdir / fname).is_file():
            column_lists[dst] = fname

    items: list[ConversionItem] = list(runtime_inc_items)
    unimplemented_errors: list[str] = []
    omitted_pgstar: Counter[str] = Counter()
    ignored_plotting_by_nl: dict[str, set[str]] = {}
    prov_entries: list[dict[str, Any]] = []
    extras_refusals: list[dict[str, Any]] = []
    extras_block: dict[str, Any] | None = None

    for dst, fname in sorted(column_lists.items()):
        items.append(
            ConversionItem(
                category="converted",
                stage="run",
                namelist="inputs",
                key=dst,
                source_file=fname,
                source_line=None,
                detail="column list referenced in [inputs]",
                report_status="exact",
            )
        )
    for var in env_vars:
        items.append(
            ConversionItem(
                category="flattened_override",
                stage="run",
                namelist="env",
                key=var,
                source_file="rn",
                source_line=None,
                detail="shell environment variable captured in report",
                report_status="mapped_with_note",
            )
        )

    if resolved_suite in {"star", "binary", "astero", "rsp"}:
        extras_suite = "star" if resolved_suite == "rsp" else resolved_suite
        has_extras_src = any(
            (cdir / "src" / fname).is_file()
            for fname in extras_analyzer.EXTRAS_FILES[extras_suite]
        )
        extras_rep = (
            extras_analyzer.analyze_case(
                extras_suite,
                cdir,
                mesa_dir=mesa_dir,
                repo_root=repo_root,
                migration_map=migration_map,
                require_template=False,
            )
            if has_extras_src
            else None
        )
        if extras_rep is not None and extras_rep.files:
            primary_refusal: dict[str, Any] | None = None
            merged_hooks: set[str] = set()
            for f_rep in extras_rep.files:
                if not (
                    f_rep.custom_routines
                    or f_rep.other_hooks
                    or f_rep.lifecycle_overrides
                ):
                    continue
                hook_names = sorted({h.hook_name for h in f_rep.other_hooks})
                ovr_names = sorted(
                    {o.hook_name for o in f_rep.lifecycle_overrides}
                )
                detected = sorted(
                    set(hook_names)
                    | set(ovr_names)
                    | set(f_rep.custom_routines)
                )
                merged_hooks.update(detected)
                f_path = cdir / "src" / f_rep.file_name
                f_sha = _sha256_file(f_path) if f_path.is_file() else ""
                refusal = _build_extras_refusal_record(
                    cdir.name,
                    f"src/{f_rep.file_name}",
                    f_sha,
                    detected,
                    "extras/extras_skeleton.rs",
                )
                extras_refusals.append(refusal)
                if primary_refusal is None:
                    primary_refusal = refusal
                detail_parts: list[str] = []
                if f_rep.custom_routines:
                    detail_parts.append(
                        f"custom_routines={','.join(f_rep.custom_routines)}"
                    )
                if hook_names:
                    detail_parts.append(f"other_hooks={','.join(hook_names)}")
                if ovr_names:
                    detail_parts.append(
                        f"lifecycle_overrides={','.join(ovr_names)}"
                    )
                detail_parts.append(
                    "port via Rust stub (recommended: "
                    f"{refusal['recommended_command']}) or Python stub "
                    f"({refusal['python_command']})"
                )
                items.append(
                    ConversionItem(
                        category="unported_extras_stub",
                        stage="run",
                        namelist="extras",
                        key=f_rep.file_name,
                        source_file=f"src/{f_rep.file_name}",
                        source_line=None,
                        detail="; ".join(detail_parts),
                        report_status="unsupported",
                    )
                )
            if primary_refusal is not None:
                extras_block = {
                    "language": "rust",
                    "status": "unported_fortran_stub",
                    "fortran_source": primary_refusal["fortran_source"],
                    "fortran_sha256": primary_refusal["fortran_sha256"],
                    "detected_hooks": sorted(merged_hooks),
                    "stub_path": primary_refusal["stub_path"],
                }
            else:
                extras_block = {"language": "none"}

    lines: list[str] = [
        f"# Converted from MESA {MESA_RELEASE} work directory: {cdir.name}",
        f"schema = {format_toml_value(CONFIG_SCHEMA_TAG)}",
        f"mesa_release = {format_toml_value(MESA_RELEASE)}",
        "",
        "[run]",
        f"suite = {format_toml_value(resolved_suite)}",
        f"physics = {format_toml_value('mesa-26.4.1')}",
        f"arithmetic = {format_toml_value('strict')}",
        f"backend = {format_toml_value('rust')}",
        "",
    ]
    if extras_block is not None:
        lines.append("[extras]")
        for ek, ev in extras_block.items():
            if isinstance(ev, list):
                arr = ", ".join(format_toml_value(x) for x in ev)
                lines.append(f"{format_toml_key(ek)} = [{arr}]")
            else:
                lines.append(f"{format_toml_key(ek)} = {format_toml_value(ev)}")
        lines.append("")

    is_multi_stars_single = (
        len(res.stages) == 1
        and bool(res.stages[0].components)
        and (cdir / "inlist_multi_stars_job").is_file()
        and resolved_suite == "star"
    )
    is_multi_stage = len(res.stages) > 1 or (
        len(res.stages) == 1
        and not is_multi_stars_single
        and bool(
            res.stages[0].spec.logs_dir
            or res.stages[0].spec.optional
            or res.stages[0].spec.pre_copies
        )
    )
    ordered_secs = (
        *STAR_SECTIONS,
        *BINARY_SECTIONS,
        *ASTERO_SECTIONS,
        *GUI_SECTIONS,
    )

    if not is_multi_stage and res.stages:
        st0 = res.stages[0]
        is_multi_stars = (
            bool(st0.components)
            and (cdir / "inlist_multi_stars_job").is_file()
            and resolved_suite == "star"
        )
        top_inputs, consumed_top = _extract_inputs_block(
            {} if is_multi_stars else st0.resolved,
            cdir,
            include_conventional_columns=True,
            include_restart_info=res.restart_info,
        )
        if top_inputs:
            lines.extend(_render_inputs_toml("inputs", top_inputs))
        if not is_multi_stars:
            sections = _collect_section_entries(
                st0.stage_id,
                st0.resolved,
                consumed_inputs=consumed_top,
                keep_pgstar=keep_pgstar,
                flatten_inlist_names=(resolved_suite == "binary"),
                status_map=status_map,
                meta_map=meta_map,
                declared_type_map=declared_type_map,
                items=items,
                unimplemented_errors=unimplemented_errors,
                omitted_pgstar_counts=omitted_pgstar,
                prov_entries=prov_entries,
                plot_support_map=plot_support_map,
                ignored_plotting_by_nl=ignored_plotting_by_nl,
            )
            for sec in ordered_secs:
                if sec in sections:
                    lines.extend(_render_control_section(sec, sections[sec]))

        if st0.components:
            if is_multi_stars:
                ms_job = _parse_multi_stars_job(cdir)
                if ms_job:
                    lines.append("[multi_stars.multi_stars_job]")
                    for mk in sorted(ms_job):
                        asns = ms_job[mk]
                        last_asn = asns[-1]
                        orig = (
                            f" (orig: {last_asn.display_key})"
                            if last_asn.display_key
                            and last_asn.display_key != last_asn.key
                            else ""
                        )
                        lines.append(
                            f"{format_toml_key(mk)} = "
                            f"{format_toml_value(last_asn.value)}"
                            f"  # inlist_multi_stars_job:{last_asn.line}{orig}"
                        )
                        prov_entries.append(
                            {
                                "stage": st0.stage_id,
                                "namelist": "multi_stars_job",
                                "key": mk,
                                "display_key": (
                                    last_asn.display_key or last_asn.key
                                ),
                                "effective_value": last_asn.value,
                                "history": [
                                    {
                                        "seq": seq,
                                        "stage_id": st0.stage_id,
                                        "kind": str(
                                            resolver.WriteKind.INLIST_ASSIGNMENT
                                        ),
                                        "value": asn.value,
                                        "raw_token": asn.raw_token,
                                        "file": "inlist_multi_stars_job",
                                        "line": asn.line,
                                        "namelist": "multi_stars_job",
                                        "subscript": asn.subscript,
                                    }
                                    for seq, asn in enumerate(asns, 1)
                                ],
                            }
                        )
                        items.append(
                            ConversionItem(
                                category="converted",
                                stage=st0.stage_id,
                                namelist="multi_stars_job",
                                key=mk,
                                source_file="inlist_multi_stars_job",
                                source_line=last_asn.line,
                                detail=(
                                    "emitted under "
                                    "[multi_stars.multi_stars_job]"
                                ),
                                report_status="exact",
                            )
                        )
                    lines.append("")
            for comp_name in sorted(st0.components):
                comp_st = st0.components[comp_name]
                prefix = _format_component_table_prefix(
                    resolved_suite, comp_name
                )
                comp_inputs, comp_consumed = _extract_inputs_block(
                    comp_st.resolved,
                    cdir,
                    include_conventional_columns=False,
                )
                if comp_inputs:
                    lines.extend(
                        _render_inputs_toml(f"{prefix}.inputs", comp_inputs)
                    )
                comp_secs = _collect_section_entries(
                    comp_st.stage_id,
                    comp_st.resolved,
                    consumed_inputs=comp_consumed,
                    keep_pgstar=keep_pgstar,
                    flatten_inlist_names=False,
                    status_map=status_map,
                    meta_map=meta_map,
                    declared_type_map=declared_type_map,
                    items=items,
                    unimplemented_errors=unimplemented_errors,
                    omitted_pgstar_counts=omitted_pgstar,
                    prov_entries=prov_entries,
                )
                for sec in (*STAR_SECTIONS, "pgstar"):
                    if sec in comp_secs:
                        lines.extend(
                            _render_control_section(
                                f"{prefix}.{sec}", comp_secs[sec]
                            )
                        )
    else:
        top_inputs, _ = _extract_inputs_block(
            {},
            cdir,
            include_conventional_columns=True,
            include_restart_info=res.restart_info,
        )
        if top_inputs:
            lines.extend(_render_inputs_toml("inputs", top_inputs))
        prev_st: resolver.StageResolution | None = None
        for idx, st in enumerate(res.stages):
            meta = _stage_handoff_and_paths(idx, st, prev_st)
            lines.append("[[stages]]")
            for mk, mv in meta.items():
                if mk == "pre_copy":
                    entries = ", ".join(
                        f"{{ src = {format_toml_value(e['src'])}, "
                        f"dst = {format_toml_value(e['dst'])} }}"
                        for e in mv
                    )
                    lines.append(f"pre_copy = [{entries}]")
                else:
                    lines.append(
                        f"{format_toml_key(mk)} = {format_toml_value(mv)}"
                    )
            lines.append("")
            st_inputs, st_consumed = _extract_inputs_block(
                st.resolved,
                cdir,
                include_conventional_columns=False,
            )
            if st_inputs:
                lines.extend(_render_inputs_toml("stages.inputs", st_inputs))
            st_secs = _collect_section_entries(
                st.stage_id,
                st.resolved,
                consumed_inputs=st_consumed,
                keep_pgstar=keep_pgstar,
                flatten_inlist_names=(resolved_suite == "binary"),
                status_map=status_map,
                meta_map=meta_map,
                declared_type_map=declared_type_map,
                items=items,
                unimplemented_errors=unimplemented_errors,
                omitted_pgstar_counts=omitted_pgstar,
                prov_entries=prov_entries,
                plot_support_map=plot_support_map,
                ignored_plotting_by_nl=ignored_plotting_by_nl,
            )
            for sec in ordered_secs:
                if sec in st_secs:
                    lines.extend(
                        _render_control_section(f"stages.{sec}", st_secs[sec])
                    )
            for comp_name in sorted(st.components):
                comp_st = st.components[comp_name]
                comp_tag = _format_component_table_prefix(
                    resolved_suite, comp_name
                )
                comp_prefix = f"stages.{comp_tag}"
                comp_inputs, comp_consumed = _extract_inputs_block(
                    comp_st.resolved,
                    cdir,
                    include_conventional_columns=False,
                )
                if comp_inputs:
                    lines.extend(
                        _render_inputs_toml(
                            f"{comp_prefix}.inputs", comp_inputs
                        )
                    )
                comp_secs = _collect_section_entries(
                    comp_st.stage_id,
                    comp_st.resolved,
                    consumed_inputs=comp_consumed,
                    keep_pgstar=keep_pgstar,
                    flatten_inlist_names=False,
                    status_map=status_map,
                    meta_map=meta_map,
                    declared_type_map=declared_type_map,
                    items=items,
                    unimplemented_errors=unimplemented_errors,
                    omitted_pgstar_counts=omitted_pgstar,
                    prov_entries=prov_entries,
                )
                for sec in (*STAR_SECTIONS, "pgstar"):
                    if sec in comp_secs:
                        lines.extend(
                            _render_control_section(
                                f"{comp_prefix}.{sec}", comp_secs[sec]
                            )
                        )
            prev_st = st

    for warn in res.warnings:
        if warn.rule == "CFG-INERT-004":
            continue
        first_src = warn.sources[0] if warn.sources else None
        items.append(
            ConversionItem(
                category="conflict",
                stage=warn.stage_id,
                namelist=warn.rule,
                key=warn.subject,
                source_file=first_src.file if first_src is not None else "",
                source_line=first_src.line if first_src is not None else None,
                detail=warn.message,
                report_status="conflict",
            )
        )

    ignored_plotting_notes = _build_ignored_plotting_notes(
        ignored_plotting_by_nl
    )
    config_toml = "\n".join(lines).rstrip("\n") + "\n"
    config_sha256 = hashlib.sha256(config_toml.encode("utf-8")).hexdigest()
    provenance_toml = _render_provenance_toml(
        config_file,
        config_sha256,
        prov_entries,
        notes=ignored_plotting_notes,
    )

    parsed_config = tomllib.loads(config_toml)
    # Also ensure sidecar TOML parses cleanly.
    tomllib.loads(provenance_toml)

    val_errors = validate_config_dict(
        parsed_config, repo_root=repo_root, key_inventory=key_inventory
    )
    if validate and (val_errors or unimplemented_errors):
        raise ConversionConfigError([*val_errors, *unimplemented_errors])

    cat_counts = Counter(item.category for item in items)
    status_counts: dict[str, int] = dict.fromkeys(REPORT_STATUSES, 0)
    unclassified_count = 0
    for item in items:
        if item.report_status in status_counts:
            status_counts[item.report_status] += 1
        else:
            unclassified_count += 1
    control_count = sum(
        cat_counts.get(c, 0)
        for c in ("converted", "unused", "unimplemented", "headless_plotting")
    )

    return ConversionResult(
        case_dir=str(cdir),
        suite=resolved_suite,
        config_toml=config_toml,
        config_sha256=config_sha256,
        provenance_toml=provenance_toml,
        parsed_config=parsed_config,
        stage_count=len(res.stages),
        control_count=control_count,
        provenance_entry_count=len(prov_entries),
        omitted_pgstar_counts=dict(sorted(omitted_pgstar.items())),
        column_lists=column_lists,
        env_vars=env_vars,
        items=tuple(items),
        category_counts=dict(sorted(cat_counts.items())),
        resolver_warnings=tuple(w.to_dict() for w in res.warnings),
        resolver_errors=tuple(fatal_errors),
        validation_errors=tuple(val_errors),
        report_status_counts=status_counts,
        unclassified_count=unclassified_count,
        extras_refusals=tuple(extras_refusals),
        ignored_plotting_notes=ignored_plotting_notes,
    )


@dataclasses.dataclass(frozen=True)
class CaseCheckReport:
    """Aggregate report produced by ``spyres convert --check-cases``."""

    cases_checked: int
    default_refusals: int
    effective_refusals: int
    allow_unported_extras: bool
    expected_default_refusals: int | None
    unclassified_total: int
    type_unknown_total: int
    status_totals: dict[str, int]
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when every checked case and gate expectation pass."""
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """Serialize sweep counts and errors as JSON-compatible data."""
        return {
            "ok": self.ok,
            "cases_checked": self.cases_checked,
            "default_refusals": self.default_refusals,
            "effective_refusals": self.effective_refusals,
            "allow_unported_extras": self.allow_unported_extras,
            "expected_default_refusals": self.expected_default_refusals,
            "unclassified_total": self.unclassified_total,
            "type_unknown_total": self.type_unknown_total,
            "status_totals": {
                k: self.status_totals.get(k, 0) for k in REPORT_STATUSES
            },
            "errors": list(self.errors),
        }


def _load_manifest_case_pairs(
    manifest_path: pathlib.Path,
) -> list[tuple[str, str]]:
    if not manifest_path.is_file():
        raise ValueError(f"manifest file not found: {manifest_path}")
    try:
        raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(
            f"cannot parse manifest file {manifest_path}: {exc}"
        ) from exc
    cases_raw = raw.get("cases")
    if not isinstance(cases_raw, list) or not cases_raw:
        raise ValueError(f"manifest has no [[cases]] entries: {manifest_path}")
    pairs: list[tuple[str, str]] = []
    for idx, row in enumerate(cases_raw):
        if not isinstance(row, Mapping):
            raise ValueError(f"manifest cases[{idx}] is not a table")
        suite = str(row.get("suite", "")).strip()
        case = str(row.get("case", "")).strip()
        if not suite or not case:
            raise ValueError(
                f"manifest cases[{idx}] missing non-empty suite or case"
            )
        pairs.append((suite, case))
    return pairs


def _select_check_cases(
    check_cases: str,
    manifest_pairs: Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    spec = check_cases.strip()
    if not spec:
        raise ValueError("--check-cases must be 'all' or a case list")
    if spec == "all":
        return list(manifest_pairs)
    available = set(manifest_pairs)
    selected: list[tuple[str, str]] = []
    for token in spec.split(","):
        item = token.strip()
        if not item:
            raise ValueError(f"empty entry in --check-cases: {check_cases!r}")
        suite, sep, case = item.partition("/")
        if not sep or not suite or not case or "/" in case:
            raise ValueError(
                f"invalid case spec {item!r}; expected '<suite>/<case>'"
            )
        pair = (suite, case)
        if pair not in available:
            raise ValueError(f"unknown case {item!r} not present in manifest")
        selected.append(pair)
    return selected


def check_manifest_cases(
    check_cases: str,
    *,
    mesa_dir: pathlib.Path | str | None = None,
    manifest_path: pathlib.Path | None = None,
    expected_default_refusals: int | None = None,
    allow_unported_extras: bool = False,
    keep_pgstar: bool = False,
    skip_optional: bool = False,
    repo_root: pathlib.Path | None = None,
) -> CaseCheckReport:
    """Sweep manifest cases and fail closed on conversion or status gaps.

    Reuses one preloaded :class:`store.MigrationMap` across all selected cases.

    Args:
        check_cases: ``"all"`` or comma-separated ``<suite>/<case>`` names.
        mesa_dir: Optional MESA 26.4.1 root directory (defaults to
            :func:`spyres.data.fetch.resolve_mesa_test_inputs_dir`).
        manifest_path: Optional ``case_manifest.toml`` path (defaults to the
            repository manifest).
        expected_default_refusals: Expected count of custom-extras refusal
            cases in default mode. Defaults to ``80`` when ``check_cases`` is
            ``"all"`` against the default repository manifest.
        allow_unported_extras: When ``True``, waive custom-extras refusals so
            the effective refusal count is ``0``.
        keep_pgstar: Retain GUI plotting tables during conversion.
        skip_optional: Skip optional ``rn`` stages guarded by
            ``MESA_SKIP_OPTIONAL``.
        repo_root: Optional SPYRES repository root.

    Returns:
        :class:`CaseCheckReport` with totals and any gate errors.
    """
    root = (
        _default_repo_root()
        if repo_root is None
        else pathlib.Path(repo_root).resolve()
    )
    default_manifest = (root / DEFAULT_MANIFEST_REL).resolve()
    m_path = (
        default_manifest
        if manifest_path is None
        else pathlib.Path(manifest_path).resolve()
    )
    manifest_pairs = _load_manifest_case_pairs(m_path)
    selected = _select_check_cases(check_cases, manifest_pairs)

    exp_refusals = expected_default_refusals
    if (
        exp_refusals is None
        and not allow_unported_extras
        and check_cases.strip() == "all"
        and m_path == default_manifest
    ):
        exp_refusals = DEFAULT_EXPECTED_DEFAULT_REFUSALS
    if exp_refusals is not None and exp_refusals < 0:
        raise ValueError("--expected-default-refusals must be non-negative")

    mesa_root = (
        pathlib.Path(mesa_dir).resolve()
        if mesa_dir is not None
        else fetch.resolve_mesa_test_inputs_dir()
    )
    if not mesa_root.is_dir():
        raise ValueError(f"MESA directory not found: {mesa_root}")

    map_dir = root / CONTROLS_MAP_DIR_REL
    mmap: store.MigrationMap | None = None
    if map_dir.is_dir():
        mmap = store.load_migration_map(map_dir, repo_root=root)

    status_totals: dict[str, int] = dict.fromkeys(REPORT_STATUSES, 0)
    unclassified_total = 0
    type_unknown_total = 0
    default_refusals = 0
    cases_checked = 0
    errors: list[str] = []

    for suite, case in selected:
        label = f"{suite}/{case}"
        cdir = mesa_root / suite / "test_suite" / case
        cases_checked += 1
        if not cdir.is_dir():
            errors.append(f"{label}: missing case directory {cdir}")
            continue
        try:
            res = convert_case(
                cdir,
                mesa_dir=mesa_root,
                keep_pgstar=keep_pgstar,
                suite=suite,
                skip_optional=skip_optional,
                repo_root=root,
                validate=True,
                migration_map=mmap,
            )
        except (
            resolver.InlistResolutionError,
            ConversionConfigError,
            ValueError,
            OSError,
        ) as exc:
            errors.append(f"{label}: {exc}")
            continue

        for status in REPORT_STATUSES:
            status_totals[status] += res.report_status_counts.get(status, 0)
        unclassified_total += res.unclassified_count
        type_unknown = sum(
            1 for item in res.items if item.category == "type_unknown"
        )
        type_unknown_total += type_unknown

        if res.resolver_errors:
            errors.append(
                f"{label}: {len(res.resolver_errors)} resolver error(s)"
            )
        if res.validation_errors:
            errors.append(
                f"{label}: {len(res.validation_errors)} validation error(s): "
                f"{'; '.join(res.validation_errors)}"
            )
        if res.unclassified_count != 0:
            errors.append(
                f"{label}: {res.unclassified_count} unclassified item(s)"
            )
        if type_unknown != 0:
            errors.append(f"{label}: {type_unknown} type_unknown item(s)")
        if res.extras_refusals:
            default_refusals += 1
            for ref in res.extras_refusals:
                fsrc = str(ref.get("fortran_source", "")).strip()
                hooks = ref.get("detected_hooks")
                msg = str(ref.get("message", "")).strip()
                if (
                    not fsrc
                    or not isinstance(hooks, list)
                    or not hooks
                    or not msg
                ):
                    errors.append(
                        f"{label}: malformed extras_refusals entry "
                        "(requires non-empty fortran_source, detected_hooks, "
                        "and message)"
                    )

    if (
        not allow_unported_extras
        and exp_refusals is not None
        and default_refusals != exp_refusals
    ):
        errors.append(
            f"default custom-extras refusal count {default_refusals} != "
            f"expected {exp_refusals}"
        )

    effective_refusals = 0 if allow_unported_extras else default_refusals
    return CaseCheckReport(
        cases_checked=cases_checked,
        default_refusals=default_refusals,
        effective_refusals=effective_refusals,
        allow_unported_extras=allow_unported_extras,
        expected_default_refusals=(
            None if allow_unported_extras else exp_refusals
        ),
        unclassified_total=unclassified_total,
        type_unknown_total=type_unknown_total,
        status_totals=status_totals,
        errors=tuple(errors),
    )


class _ConvertArgParser(argparse.ArgumentParser):
    """ArgumentParser mapping usage errors on ``spyres convert`` to exit 1."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _resolve_output_paths(
    out_arg: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    if out_arg.is_dir() or out_arg.suffix != ".toml":
        cfg_path = out_arg / "spyres.toml"
        prov_path = out_arg / "spyres.provenance.toml"
    else:
        cfg_path = out_arg
        prov_path = out_arg.with_name(f"{out_arg.stem}.provenance.toml")
    return cfg_path, prov_path


def main(argv: list[str] | None = None, *, prog: str = "spyres convert") -> int:
    """CLI entry point for ``spyres convert [resolve] <mesa_work_dir>``."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "resolve":
        raw = raw[1:]
        eff_prog = f"{prog} resolve"
    else:
        eff_prog = prog

    parser = _ConvertArgParser(
        prog=eff_prog,
        description=(
            "Convert a MESA 26.4.1 work directory into a validated "
            "spyres-config/1 TOML file and provenance sidecar."
        ),
    )
    parser.add_argument(
        "mesa_work_dir",
        nargs="?",
        type=pathlib.Path,
        default=None,
        help="MESA 26.4.1 work directory containing rn and/or inlist.",
    )
    parser.add_argument(
        "--check-cases",
        default=None,
        metavar="SPEC",
        help=(
            "Sweep 'all' manifest cases or a comma-separated list of "
            "<suite>/<case> names (mutually exclusive with mesa_work_dir)."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=None,
        help=(
            "Optional case_manifest.toml path for --check-cases (defaults to "
            "benchmarks/history_harness/case_manifest.toml)."
        ),
    )
    parser.add_argument(
        "--expected-default-refusals",
        type=int,
        default=None,
        help=(
            "Expected count of custom-extras refusal cases under default mode "
            "(defaults to 80 for --check-cases all with the default manifest)."
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=None,
        help="Optional SPYRES repository root for map and manifest lookup.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help=(
            "Output TOML file path or directory (writes companion "
            "<stem>.provenance.toml alongside)."
        ),
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Optional MESA 26.4.1 installation root for .defaults files.",
    )
    parser.add_argument(
        "--keep-pgstar",
        action="store_true",
        help=(
            "Retain [pgstar], [pgbinary], and [astero_pgstar_controls] tables."
        ),
    )
    parser.add_argument(
        "--suite",
        choices=sorted(ALLOWED_SUITES),
        default=None,
        help="Override detected run.suite value.",
    )
    parser.add_argument(
        "--skip-optional",
        action="store_true",
        help="Skip optional rn stages guarded by MESA_SKIP_OPTIONAL.",
    )
    parser.add_argument(
        "--no-skip-optional",
        action="store_true",
        help=(
            "Include optional rn stages guarded by MESA_SKIP_OPTIONAL "
            "(default)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit conversion report JSON on stdout.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Emit conversion report Markdown on stdout.",
    )
    parser.add_argument(
        "--report-json",
        type=pathlib.Path,
        default=None,
        help="Write the structured JSON conversion report to this path.",
    )
    parser.add_argument(
        "--report-md",
        type=pathlib.Path,
        default=None,
        help="Write the Markdown conversion status report to this path.",
    )
    parser.add_argument(
        "--allow-unported-extras",
        action="store_true",
        help=(
            "Write spyres.toml marked status='unported_fortran_stub' and exit "
            "0 when custom Fortran extras are detected (still emits guidance "
            "on stderr as a warning)."
        ),
    )
    parser.add_argument(
        "--strict-extras",
        action="store_true",
        help=(
            "Refuse custom Fortran extras with exit 1 (default; retained as "
            "a no-op alias and overrides --allow-unported-extras)."
        ),
    )
    parser.add_argument(
        "--emit-stubs",
        type=pathlib.Path,
        default=None,
        help=(
            "Generate Rust and Python extras stubs into this directory when "
            "custom Fortran extras are detected."
        ),
    )
    ns = parser.parse_args(raw)

    if ns.mesa_work_dir is None and ns.check_cases is None:
        parser.error("provide either mesa_work_dir or --check-cases")
    if ns.mesa_work_dir is not None and ns.check_cases is not None:
        parser.error("mesa_work_dir and --check-cases are mutually exclusive")

    allow_unported = bool(ns.allow_unported_extras) and not bool(
        ns.strict_extras
    )
    skip_optional = bool(ns.skip_optional) and not bool(ns.no_skip_optional)

    if ns.check_cases is not None:
        for flag_name, flag_val in (
            ("--out", ns.out),
            ("--report-json", ns.report_json),
            ("--report-md", ns.report_md),
            ("--emit-stubs", ns.emit_stubs),
            ("--suite", ns.suite),
        ):
            if flag_val is not None:
                parser.error(f"{flag_name} cannot be used with --check-cases")
        try:
            report = check_manifest_cases(
                ns.check_cases,
                mesa_dir=ns.mesa_dir,
                manifest_path=ns.manifest,
                expected_default_refusals=ns.expected_default_refusals,
                allow_unported_extras=allow_unported,
                keep_pgstar=bool(ns.keep_pgstar),
                skip_optional=skip_optional,
                repo_root=ns.repo_root,
            )
        except (ValueError, OSError, store.MigrationLoadError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if ns.json:
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        elif report.ok:
            print(
                f"Conversion gate OK: {report.cases_checked} case(s) checked, "
                f"default_refusals={report.default_refusals}, "
                f"effective_refusals={report.effective_refusals}, "
                f"unclassified={report.unclassified_total}, "
                f"type_unknown={report.type_unknown_total}."
            )
        for err in report.errors:
            print(f"error: {err}", file=sys.stderr)
        return 0 if report.ok else 1

    cfg_name = "spyres.toml"
    out_paths: tuple[pathlib.Path, pathlib.Path] | None = None
    if ns.out is not None:
        out_paths = _resolve_output_paths(ns.out.resolve())
        cfg_name = out_paths[0].name

    try:
        result = convert_case(
            ns.mesa_work_dir,
            mesa_dir=ns.mesa_dir,
            keep_pgstar=bool(ns.keep_pgstar),
            suite=ns.suite,
            skip_optional=skip_optional,
            config_file=cfg_name,
            repo_root=ns.repo_root,
        )
    except (
        resolver.InlistResolutionError,
        ConversionConfigError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if ns.emit_stubs is not None and result.extras_refusals:
        extras_suite = "star" if result.suite == "rsp" else result.suite
        extras_skeleton.generate_extras_skeleton(
            result.case_dir,
            suite=extras_suite,
            lang="both",
            out_dir=ns.emit_stubs.resolve(),
            mesa_dir=ns.mesa_dir,
            require_template=False,
            write_files=True,
        )

    if result.extras_refusals:
        if not allow_unported:
            exc_extras = UnportedFortranExtrasError(result.extras_refusals)
            print(f"error: {exc_extras}", file=sys.stderr)
            return 1
        for refusal in result.extras_refusals:
            print(f"warning: {refusal['message']}", file=sys.stderr)

    ignored_line = format_ignored_plotting_stderr_line(
        result.ignored_plotting_notes
    )
    if ignored_line:
        print(ignored_line, file=sys.stderr)

    if out_paths is not None:
        cfg_path, prov_path = out_paths
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        with cfg_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(result.config_toml)
        with prov_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(result.provenance_toml)

    if ns.report_json is not None:
        rep_json_path = ns.report_json.resolve()
        rep_json_path.parent.mkdir(parents=True, exist_ok=True)
        rep_json_path.write_text(
            json.dumps(result.to_report_dict(), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
    if ns.report_md is not None:
        rep_md_path = ns.report_md.resolve()
        rep_md_path.parent.mkdir(parents=True, exist_ok=True)
        rep_md_path.write_text(
            format_conversion_report_markdown(result),
            encoding="utf-8",
        )

    if ns.json:
        payload = result.to_report_dict()
        if out_paths is None:
            payload["config_toml"] = result.config_toml
            payload["provenance_toml"] = result.provenance_toml
        else:
            payload["config_path"] = str(out_paths[0])
            payload["provenance_path"] = str(out_paths[1])
        print(json.dumps(payload, indent=2, sort_keys=True))
    elif ns.markdown:
        sys.stdout.write(format_conversion_report_markdown(result))
    elif out_paths is None:
        sys.stdout.write(result.config_toml)
    else:
        print(f"Wrote {out_paths[0]} and {out_paths[1]}")
    return 0
