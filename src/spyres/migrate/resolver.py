# SPDX-License-Identifier: GPL-3.0-or-later
"""Provenance-tracking MESA 26.4.1 Fortran namelist and stage resolver.

Implements static Fortran ``-std=f2008`` namelist parsing, MESA ``.defaults``
overlay, recursive ``read_extra_*_inlist`` depth-first resolution, multi-stage
``rn`` / ``re`` shell script discovery, and ``settings-contract.md`` Classes 1
(``CFG-OVR-*``) and 4 (``CFG-STAGE-*``) diagnostics in pure Python.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

ControlScalar = bool | int | float | str | None
RawOverride = tuple[str, str, str | None, ControlScalar]

MAX_INCLUDE_SLOTS = 5
MAX_INCLUDE_DEPTH = 10
MAX_REPEAT_COUNT = 100_000

# MESA 26.4.1 per-namelist reader citations for shared ExtraSlots loops,
# `level >= 10` checks, open/read ierr propagation, and IOSTAT_END handling.
NAMELIST_READER_REFS: dict[str, str] = {
    "star_job": (
        "star/private/star_job_ctrls_io.f90:545-546,563-607; "
        "const/public/const_def.f90:39"
    ),
    "controls": (
        "star/private/ctrls_io.f90:628-638,665-708; "
        "const/public/const_def.f90:39"
    ),
    "eos": (
        "eos/private/eos_ctrls_io.f90:298-355; const/public/const_def.f90:39"
    ),
    "kap": (
        "kap/private/kap_ctrls_io.f90:161-217; const/public/const_def.f90:39"
    ),
    "colors": (
        "colors/private/colors_ctrls_io.f90:86-143; "
        "const/public/const_def.f90:39"
    ),
    "pgstar": (
        "star/private/pgstar_ctrls_io.f90:3089-3133; "
        "const/public/const_def.f90:39"
    ),
    "binary_job": (
        "binary/private/binary_job_ctrls_io.f90:96-140; "
        "const/public/const_def.f90:39"
    ),
    "binary_controls": (
        "binary/private/binary_ctrls_io.f90:284-328; "
        "const/public/const_def.f90:39"
    ),
    "pgbinary": (
        "binary/private/pgbinary_ctrls_io.f90:1394-1435; "
        "const/public/const_def.f90:39"
    ),
    "astero_search_controls": (
        "astero/public/astero_def.f90:862-905; const/public/const_def.f90:39"
    ),
    "astero_pgstar_controls": (
        "astero/public/astero_def.f90:965-1007; const/public/const_def.f90:39"
    ),
}

# Readers that catch IOSTAT_END, print WARNING, preserve stored controls,
# and return with ierr = 0 without descending into extra inlist slots.
MISSING_GROUP_WARN_SECTIONS: frozenset[str] = frozenset(
    {"eos", "kap", "colors"}
)

SECTION_INCLUDE_PREFIX: dict[str, str] = {
    "star_job": "star_job",
    "controls": "controls",
    "eos": "eos",
    "kap": "kap",
    "colors": "colors",
    "pgstar": "pgstar",
    "binary_job": "binary_job",
    "binary_controls": "binary_controls",
    "pgbinary": "pgbinary",
    "astero_search_controls": "astero_search",
    "astero_pgstar_controls": "astero_pgstar",
    "simplex_search_controls": "simplex_search",
}

INCLUDE_PREFIX_SECTION: dict[str, str] = {
    v: k for k, v in SECTION_INCLUDE_PREFIX.items()
}

DEFAULT_FILE_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "star_job",
        (
            "star/defaults/star_job.defaults",
            "star/defaults/star_job_dev.defaults",
        ),
    ),
    (
        "controls",
        (
            "star/defaults/controls.defaults",
            "star/defaults/controls_dev.defaults",
        ),
    ),
    ("eos", ("eos/defaults/eos.defaults",)),
    ("kap", ("kap/defaults/kap.defaults",)),
    ("colors", ("colors/defaults/colors.defaults",)),
    ("pgstar", ("star/defaults/pgstar.defaults",)),
    ("binary_job", ("binary/defaults/binary_job.defaults",)),
    ("binary_controls", ("binary/defaults/binary_controls.defaults",)),
    ("pgbinary", ("binary/defaults/pgbinary.defaults",)),
    ("astero_search_controls", ("astero/defaults/astero_search.defaults",)),
    ("astero_pgstar_controls", ("astero/defaults/astero_pgstar.defaults",)),
)

GUI_SECTIONS: frozenset[str] = frozenset(
    {"pgstar", "pgbinary", "astero_pgstar_controls"}
)

ZERO_BASED_DIM0_KEYS: frozenset[tuple[str, str]] = frozenset(
    {
        ("astero_search_controls", "nl"),
        ("astero_search_controls", "iscan_factor"),
        ("astero_search_controls", "freq_target"),
        ("astero_search_controls", "freq_sigma"),
    }
)

SYMBOLIC_UPPER_BOUNDS: dict[str, int] = {
    "num_x_ctrls": 100,
    "binary_num_x_ctrls": 10,
}

CANONICAL_SECTION_ORDER: tuple[str, ...] = (
    "star_job",
    "binary_job",
    "eos",
    "kap",
    "colors",
    "controls",
    "binary_controls",
    "astero_search_controls",
    "simplex_search_controls",
    "pgstar",
    "pgbinary",
    "astero_pgstar_controls",
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_EXP_RE = re.compile(
    r"^[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eEdD][+-]?[0-9]+)?(?:_[A-Za-z0-9_]+)?$"
)
_REPEAT_RE = re.compile(r"^([0-9]+)\*(.*)$", re.DOTALL)


class InlistResolutionError(Exception):
    """Base error raised for fatal static inlist resolution failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "CFG-ERR-001",
        source: SourceLocation | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.source = source
        self.details = dict(details) if details else {}


class NamelistParseError(InlistResolutionError):
    """Raised on malformed Fortran namelist or defaults syntax."""


class CyclicIncludeError(InlistResolutionError):
    """Raised when ``read_extra_*_inlist`` forms an include cycle."""


class IncludeDepthError(InlistResolutionError):
    """Raised when ``read_extra_*_inlist`` nesting reaches depth limit."""


class MissingIncludeError(InlistResolutionError):
    """Raised in strict mode when an included inlist file is missing."""


class UnknownControlError(InlistResolutionError):
    """Raised in strict unknown-control mode for uncatalogued keys."""


class WriteKind(StrEnum):
    """Origin classification for a provenance write event."""

    MESA_DEFAULT = "MesaDefault"
    INLIST_ASSIGNMENT = "InlistAssignment"
    STAGE_DEFAULT = "StageDefault"
    STAR_JOB_ACTION = "StarJobAction"
    EXPLICIT_OVERRIDE = "ExplicitOverride"
    EXTRAS_HOOK = "ExtrasHook"
    MESA_INTERNAL_WRITE = "MesaInternalWrite"

    # PascalCase aliases matching settings-contract.md Section 3.
    MesaDefault = "MesaDefault"
    InlistAssignment = "InlistAssignment"
    StageDefault = "StageDefault"
    StarJobAction = "StarJobAction"
    ExplicitOverride = "ExplicitOverride"
    ExtrasHook = "ExtrasHook"
    MesaInternalWrite = "MesaInternalWrite"


@dataclass(frozen=True)
class SourceLocation:
    """Exact source origin of a parsed control write or default."""

    file: str
    line: int | None
    namelist: str
    include_chain: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize source location to a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "file": self.file,
            "line": self.line,
            "namelist": self.namelist,
        }
        if self.include_chain:
            data["include_chain"] = list(self.include_chain)
        return data


@dataclass(frozen=True)
class WriteEvent:
    """One chronological write in a control's provenance history."""

    seq: int
    stage_id: str
    model_number: int | None
    kind: WriteKind
    subscript: str | None
    value: ControlScalar
    raw_token: str
    source: SourceLocation
    reason: str | None = None
    actor: str | None = None
    is_slice: bool = False
    slice_spec: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize write event to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "seq": self.seq,
            "stage_id": self.stage_id,
            "kind": str(self.kind),
            "value": self.value,
            "raw_token": self.raw_token,
            "file": self.source.file,
            "line": self.source.line,
            "namelist": self.source.namelist,
        }
        if self.model_number is not None:
            out["model_number"] = self.model_number
        if self.subscript is not None:
            out["subscript"] = self.subscript
        if self.source.include_chain:
            out["include_chain"] = list(self.source.include_chain)
        if self.reason is not None:
            out["reason"] = self.reason
        if self.actor is not None:
            out["actor"] = self.actor
        return out


@dataclass
class ControlProvenance:
    """Resolved value and chronological write history for one control."""

    key: str
    namelist: str
    effective_value: ControlScalar | dict[str, ControlScalar]
    element_values: dict[str, ControlScalar] = field(default_factory=dict)
    history: list[WriteEvent] = field(default_factory=list)
    is_array: bool = False
    display_key: str = ""
    default_slots: set[str] = field(default_factory=set)

    @property
    def qualified_key(self) -> str:
        """Return canonical ``namelist.key`` identifier."""
        return f"{self.namelist}.{self.key}"

    @property
    def is_default_only(self) -> bool:
        """Return True when only MESA defaults wrote this control."""
        return bool(self.history) and all(
            ev.kind == WriteKind.MESA_DEFAULT for ev in self.history
        )

    def slot_history(self, subscript: str | None) -> list[WriteEvent]:
        """Return write events matching a canonical scalar/element slot."""
        return [ev for ev in self.history if ev.subscript == subscript]

    def to_dict(self) -> dict[str, Any]:
        """Serialize control provenance for ``run_record.json``."""
        return {
            "key": self.key,
            "namelist": self.namelist,
            "effective_value": _json_safe_value(self.effective_value),
            "is_array": self.is_array,
            "history": [ev.to_dict() for ev in self.history],
        }


ResolvedEntry = ControlProvenance


@dataclass(frozen=True)
class ConflictWarning:
    """Structured diagnostic emitted under ``CFG-OVR-*`` or ``CFG-STAGE-*``."""

    warning_id: str
    rule: str
    subject: str
    warning_class: str
    severity: str
    stage_id: str
    message: str
    sources: tuple[SourceLocation, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize warning to a JSON-compatible dictionary."""
        return {
            "id": self.warning_id,
            "rule": self.rule,
            "subject": self.subject,
            "class": self.warning_class,
            "severity": self.severity,
            "stage": self.stage_id,
            "message": self.message,
            "sources": [src.to_dict() for src in self.sources],
            "details": _json_safe_value(self.details),
        }


@dataclass(frozen=True)
class StageSpec:
    """Single stage or file copy parsed from MESA ``rn`` / ``re`` scripts."""

    stage_id: str
    op: str
    inlist: str
    output_mod: str = ""
    logs_dir: str = ""
    cp_src: str = ""
    cp_dst: str = ""
    optional: bool = False
    script_file: str = ""
    script_line: int | None = None
    fallback_model: str = ""
    fallback_checkpoint: str = ""


@dataclass
class StageResolution:
    """Resolved settings, provenance, and warnings for one run stage."""

    stage_id: str
    spec: StageSpec
    entry_inlist: str
    include_graph: dict[str, list[str]]
    resolved: dict[tuple[str, str], ControlProvenance]
    warnings: list[ConflictWarning]
    errors: list[dict[str, Any]]
    config_digest_sha256: str
    inputs: list[dict[str, Any]]
    components: dict[str, StageResolution] = field(default_factory=dict)

    def get(
        self,
        namelist: str,
        key: str,
        default: ControlScalar | dict[str, ControlScalar] = None,
    ) -> ControlScalar | dict[str, ControlScalar]:
        """Return resolved effective value for ``(namelist, key)``."""
        entry = self.resolved.get((namelist.lower(), key.lower()))
        if entry is None:
            return default
        return entry.effective_value

    def by_namelist(self, namelist: str) -> dict[str, ControlProvenance]:
        """Return mapping of lowercase key -> provenance for a namelist."""
        nl = namelist.lower()
        return {k: v for (sec, k), v in self.resolved.items() if sec == nl}

    def effective_dict(
        self,
        namelist: str | None = None,
        *,
        include_defaults: bool = False,
    ) -> dict[str, Any]:
        """Return flattened effective values for comparison and hashing."""
        out: dict[str, Any] = {}
        nl_filter = namelist.lower() if namelist is not None else None
        for (sec, key), entry in sorted(self.resolved.items()):
            if nl_filter is not None and sec != nl_filter:
                continue
            if not include_defaults and entry.is_default_only:
                continue
            qkey = f"{sec}.{key}"
            out[qkey] = _json_safe_value(entry.effective_value)
        return out


@dataclass
class ResolutionResult:
    """Aggregate resolution result for an entry inlist or multi-stage case."""

    root: str
    stages: list[StageResolution]
    resolved: dict[tuple[str, str], ControlProvenance]
    warnings: list[ConflictWarning]
    errors: list[dict[str, Any]]
    include_graph: dict[str, list[str]]
    config_digest_sha256: str
    inputs: list[dict[str, Any]]
    restart_info: dict[str, Any] = field(default_factory=dict)
    policy_mode: str = "warn"
    acknowledged: tuple[str, ...] = ()
    policy_source: SourceLocation | None = None

    def get(
        self,
        namelist: str,
        key: str,
        default: ControlScalar | dict[str, ControlScalar] = None,
    ) -> ControlScalar | dict[str, ControlScalar]:
        """Return effective value from primary/final resolved stage."""
        entry = self.resolved.get((namelist.lower(), key.lower()))
        if entry is None:
            return default
        return entry.effective_value

    def by_namelist(self, namelist: str) -> dict[str, ControlProvenance]:
        """Return resolved controls for ``namelist`` on the primary stage."""
        nl = namelist.lower()
        return {k: v for (sec, k), v in self.resolved.items() if sec == nl}

    def effective_dict(
        self,
        namelist: str | None = None,
        *,
        include_defaults: bool = False,
    ) -> dict[str, Any]:
        """Return sorted dict of ``namelist.key`` -> effective value."""
        out: dict[str, Any] = {}
        nl_filter = namelist.lower() if namelist is not None else None
        for (sec, key), entry in sorted(self.resolved.items()):
            if nl_filter is not None and sec != nl_filter:
                continue
            if not include_defaults and entry.is_default_only:
                continue
            out[f"{sec}.{key}"] = _json_safe_value(entry.effective_value)
        return out

    def to_run_record_dict(
        self,
        *,
        include_defaults: bool = False,
        acknowledged: Sequence[str] | None = None,
        policy_mode: str | None = None,
    ) -> dict[str, Any]:
        """Format result matching ``spyres-run-record/1``."""
        from spyres.migrate.conflict_rules import evaluate_policy

        raw_acks = self.acknowledged if acknowledged is None else acknowledged
        effective_mode = (
            self.policy_mode if policy_mode is None else policy_mode
        )
        ack_list = sorted({item.strip() for item in raw_acks if item.strip()})
        emitted, acked, stale, _policy_warns = evaluate_policy(
            self.warnings,
            acknowledged=raw_acks,
            policy_source=self.policy_source,
        )
        prov: dict[str, Any] = {}
        for (_sec, _key), ctrl in sorted(self.resolved.items()):
            if not include_defaults and ctrl.is_default_only:
                continue
            if include_defaults:
                hist = ctrl.history
            else:
                hist = [
                    ev
                    for ev in ctrl.history
                    if ev.kind != WriteKind.MESA_DEFAULT
                ]
                if not hist:
                    continue
            prov[ctrl.qualified_key] = {
                "effective_value": _json_safe_value(ctrl.effective_value),
                "history": [ev.to_dict() for ev in hist],
            }

        return {
            "schema": "spyres-run-record/1",
            "spyres_version": "0.2.0",
            "mesa_release": "26.4.1",
            "strict_numerics": True,
            "config_digest_sha256": self.config_digest_sha256,
            "policy": {
                "mode": effective_mode,
                "acknowledged_ids": ack_list,
            },
            "inputs": list(self.inputs),
            "warnings_emitted": emitted,
            "warnings_acknowledged": acked,
            "stale_acknowledgements": stale,
            "errors": list(self.errors),
            "provenance": prov,
        }

    def to_dict(self, *, include_defaults: bool = False) -> dict[str, Any]:
        """Serialize full multi-stage resolution result."""
        stages_out: list[dict[str, Any]] = []
        for st in self.stages:
            st_prov = {
                ctrl.qualified_key: ctrl.to_dict()
                for (_sec, _k), ctrl in sorted(st.resolved.items())
                if include_defaults or not ctrl.is_default_only
            }
            stages_out.append(
                {
                    "stage_id": st.stage_id,
                    "op": st.spec.op,
                    "inlist": st.spec.inlist,
                    "output_mod": st.spec.output_mod,
                    "logs_dir": st.spec.logs_dir,
                    "include_graph": st.include_graph,
                    "config_digest_sha256": st.config_digest_sha256,
                    "warnings": [w.to_dict() for w in st.warnings],
                    "errors": list(st.errors),
                    "provenance": st_prov,
                }
            )
        return {
            "root": self.root,
            "config_digest_sha256": self.config_digest_sha256,
            "include_graph": self.include_graph,
            "inputs": list(self.inputs),
            "stages": stages_out,
            "warnings": [w.to_dict() for w in self.warnings],
            "errors": list(self.errors),
            "restart_info": dict(self.restart_info),
            "run_record": self.to_run_record_dict(
                include_defaults=include_defaults
            ),
        }


@dataclass(frozen=True)
class ParsedAssignment:
    """Single expanded slot assignment parsed from namelist or defaults."""

    key: str
    display_key: str
    subscript: str | None
    type_tag: str
    value: ControlScalar
    raw_token: str
    line: int
    is_null: bool = False
    is_slice: bool = False
    slice_spec: str | None = None


@dataclass(frozen=True)
class ParsedBlock:
    """One ``&namelist ... /`` block parsed from a Fortran namelist file."""

    namelist: str
    line: int
    assignments: tuple[ParsedAssignment, ...]


@dataclass(frozen=True)
class _LexToken:
    kind: str  # IDENT, STRING, ATOM, LPAREN, RPAREN, COMMA, EQ, SLASH, AMPEND
    text: str
    line: int
    raw: str


@dataclass(frozen=True)
class _RhsSlot:
    is_null: bool
    type_tag: str
    value: ControlScalar
    raw_token: str
    is_repeat: bool = False


@dataclass(frozen=True)
class _DimSpec:
    is_point: bool
    start: int | None
    stop: int | None
    stride: int = 1
    symbolic_stop: str | None = None

    def concrete_start(self, lower_bound: int) -> int:
        return lower_bound if self.start is None else self.start

    def concrete_stride(self) -> int:
        return self.stride

    def concrete_stop(self) -> int | None:
        if self.stop is not None:
            return self.stop
        if self.symbolic_stop is not None:
            return SYMBOLIC_UPPER_BOUNDS.get(self.symbolic_stop.lower())
        return None

    def capacity(self, lower_bound: int) -> int | None:
        if self.is_point:
            return 1
        stop = self.concrete_stop()
        if stop is None:
            return None
        start = self.concrete_start(lower_bound)
        if self.stride > 0:
            if stop < start:
                return 0
            return (stop - start) // self.stride + 1
        if self.stride < 0:
            if stop > start:
                return 0
            return (start - stop) // (-self.stride) + 1
        return 0

    def index_at(self, offset: int, lower_bound: int) -> int:
        start = self.concrete_start(lower_bound)
        return start + offset * self.stride


def _json_safe_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _json_safe_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe_value(v) for v in val]
    return val


def _lower_bound_for(section: str, key: str, dim: int) -> int:
    if dim == 0 and (section.lower(), key.lower()) in ZERO_BASED_DIM0_KEYS:
        return 0
    return 1


def _array_lower_bound_slot(
    section: str,
    key: str,
    entry: ControlProvenance,
) -> str:
    int_keys = [
        int(slot, 10) for slot in entry.element_values if _INT_RE.match(slot)
    ]
    if int_keys:
        return str(min(int_keys))
    return str(_lower_bound_for(section, key, 0))


def _canonical_slot_key(subscript: str | None) -> str:
    return "" if subscript is None else subscript


def _subject_for_key(
    namelist: str,
    key: str,
    subscript: str | None = None,
) -> str:
    if subscript is not None:
        return f"{namelist}.{key}({subscript})"
    return f"{namelist}.{key}"


def _match_acknowledgement(
    warning: ConflictWarning,
    ack_set: set[str],
) -> str | None:
    if warning.warning_id in ack_set:
        return warning.warning_id
    lower_map = {item.lower(): item for item in ack_set}
    wid_l = warning.warning_id.lower()
    if wid_l in lower_map:
        return lower_map[wid_l]
    if "->" in warning.subject or "+" in warning.subject:
        alt_subj = (
            warning.subject.replace("+", "->")
            if "+" in warning.subject
            else warning.subject.replace("->", "+")
        )
        alt_id = f"{warning.rule}:{alt_subj}".lower()
        if alt_id in lower_map:
            return lower_map[alt_id]
    if warning.rule in ack_set:
        return warning.rule
    # Allow acknowledging scalar or unsubscripted rule+namelist.key targets.
    if "(" in warning.subject:
        base_subject = warning.subject.split("(", 1)[0]
        base_id = f"{warning.rule}:{base_subject}"
        if base_id in ack_set:
            return base_id
        if base_id.lower() in lower_map:
            return lower_map[base_id.lower()]
    return None


def _strip_comments_and_lex(
    text: str,
    *,
    file_label: str = "<namelist>",
) -> list[_LexToken]:
    """Lex Fortran namelist text into tokens while tracking 1-based lines."""
    tokens: list[_LexToken] = []
    n = len(text)
    i = 0
    line = 1

    while i < n:
        ch = text[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in " \t\r\v\f":
            i += 1
            continue
        if ch == "!":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            start_line = line
            buf: list[str] = []
            raw_chars: list[str] = [ch]
            i += 1
            closed = False
            while i < n:
                c = text[i]
                raw_chars.append(c)
                if c == "\n":
                    line += 1
                if c == quote:
                    if i + 1 < n and text[i + 1] == quote:
                        buf.append(quote)
                        raw_chars.append(quote)
                        i += 2
                        continue
                    closed = True
                    i += 1
                    break
                buf.append(c)
                i += 1
            if not closed:
                raise NamelistParseError(
                    f"{file_label}:{start_line}: unterminated string literal",
                    source=SourceLocation(file_label, start_line, ""),
                )
            tokens.append(
                _LexToken(
                    "STRING", "".join(buf), start_line, "".join(raw_chars)
                )
            )
            continue

        if ch in ("(", ")", ",", "="):
            kind_map = {
                "(": "LPAREN",
                ")": "RPAREN",
                ",": "COMMA",
                "=": "EQ",
            }
            tokens.append(_LexToken(kind_map[ch], ch, line, ch))
            i += 1
            continue

        if ch == "/":
            tokens.append(_LexToken("SLASH", "/", line, "/"))
            i += 1
            continue

        if ch == "&":
            start = i
            start_line = line
            i += 1
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
            name = text[start + 1 : i]
            if not name:
                # Line continuation '&' outside string: ignore as whitespace.
                continue
            if name.lower() == "end":
                tokens.append(
                    _LexToken("AMPEND", "&end", start_line, text[start:i])
                )
            else:
                tokens.append(
                    _LexToken(
                        "AMPNAME",
                        name.lower(),
                        start_line,
                        text[start:i],
                    )
                )
            continue

        # General unquoted atom (ident, number, boolean, or r*val / r*).
        start = i
        start_line = line
        while i < n:
            c = text[i]
            if c in " \t\r\n\v\f!,=/()":
                break
            if c in ("'", '"') and i > start and text[i - 1] == "*":
                # Attach quoted literal right after repeat count (e.g. 3*'x').
                quote = c
                i += 1
                closed = False
                while i < n:
                    qc = text[i]
                    if qc == "\n":
                        line += 1
                    if qc == quote:
                        if i + 1 < n and text[i + 1] == quote:
                            i += 2
                            continue
                        closed = True
                        i += 1
                        break
                    i += 1
                if not closed:
                    raise NamelistParseError(
                        f"{file_label}:{start_line}: "
                        "unterminated repeated string literal",
                        source=SourceLocation(file_label, start_line, ""),
                    )
                break
            i += 1
        atom = text[start:i]
        kind = "IDENT" if _IDENT_RE.match(atom) else "ATOM"
        tokens.append(_LexToken(kind, atom, start_line, atom))

    return tokens


def _parse_scalar_token(
    raw: str,
    *,
    file_label: str,
    line: int,
    section: str,
) -> tuple[str, ControlScalar]:
    """Parse one non-repeat scalar Fortran namelist value token."""
    if len(raw) >= 2 and raw[0] in ("'", '"') and raw[-1] == raw[0]:
        q = raw[0]
        inner = raw[1:-1].replace(q + q, q)
        return ("string", inner)

    low = raw.lower()
    if low in (".true.", ".true", ".t.", "t"):
        return ("logical", True)
    if low in (".false.", ".false", ".f.", "f"):
        return ("logical", False)

    if _INT_RE.match(raw):
        try:
            return ("integer", int(raw, 10))
        except ValueError as exc:
            raise NamelistParseError(
                f"{file_label}:{line}: invalid integer {raw!r}",
                source=SourceLocation(file_label, line, section),
            ) from exc

    if _FLOAT_EXP_RE.match(raw):
        cleaned = re.sub(r"_[A-Za-z0-9_]+$", "", raw)
        cleaned = cleaned.replace("d", "e").replace("D", "e")
        try:
            return ("float", float(cleaned))
        except ValueError as exc:
            raise NamelistParseError(
                f"{file_label}:{line}: invalid float {raw!r}",
                source=SourceLocation(file_label, line, section),
            ) from exc

    raise NamelistParseError(
        f"{file_label}:{line}: unrecognized Fortran namelist token {raw!r}",
        source=SourceLocation(file_label, line, section),
    )


def _parse_rhs_tokens(
    rhs_tokens: Sequence[_LexToken],
    *,
    file_label: str,
    line: int,
    section: str,
) -> tuple[_RhsSlot, ...]:
    """Convert RHS tokens into expanded repeat/null value slots."""
    slots: list[_RhsSlot] = []
    saw_comma = False
    has_any_non_comma = False

    for idx, tok in enumerate(rhs_tokens):
        if tok.kind == "COMMA":
            if not has_any_non_comma or saw_comma:
                slots.append(_RhsSlot(True, "null", None, "", False))
            saw_comma = True
            continue

        saw_comma = False
        has_any_non_comma = True
        if tok.kind == "STRING":
            slots.append(_RhsSlot(False, "string", tok.text, tok.raw, False))
            continue

        raw = tok.raw
        rep_match = _REPEAT_RE.match(raw)
        if rep_match:
            count = int(rep_match.group(1), 10)
            if count < 1 or count > MAX_REPEAT_COUNT:
                raise NamelistParseError(
                    f"{file_label}:{tok.line}: repeat count {count} "
                    f"out of range [1, {MAX_REPEAT_COUNT}]",
                    source=SourceLocation(file_label, tok.line, section),
                )
            rest = rep_match.group(2)
            if not rest:
                for _ in range(count):
                    slots.append(_RhsSlot(True, "null", None, raw, True))
            else:
                tag, val = _parse_scalar_token(
                    rest,
                    file_label=file_label,
                    line=tok.line,
                    section=section,
                )
                for _ in range(count):
                    slots.append(_RhsSlot(False, tag, val, raw, True))
            continue

        # Handle colon or unexpected punctuation glued inside atom safely.
        tag, val = _parse_scalar_token(
            raw,
            file_label=file_label,
            line=tok.line,
            section=section,
        )
        slots.append(_RhsSlot(False, tag, val, raw, False))

        # Suppress unused index lint cleanly.
        _ = idx

    return tuple(slots)


def _parse_dim_spec(
    raw_dim: str,
    *,
    file_label: str,
    line: int,
    section: str,
    allow_symbolic: bool = False,
) -> _DimSpec:
    dim = raw_dim.strip()
    if ":" not in dim:
        try:
            idx = int(dim, 10)
        except ValueError as exc:
            raise NamelistParseError(
                f"{file_label}:{line}: invalid array index {raw_dim!r}",
                source=SourceLocation(file_label, line, section),
            ) from exc
        return _DimSpec(is_point=True, start=idx, stop=idx)

    parts = [p.strip() for p in dim.split(":")]
    if len(parts) > 3:
        raise NamelistParseError(
            f"{file_label}:{line}: too many colons in slice {raw_dim!r}",
            source=SourceLocation(file_label, line, section),
        )
    start = int(parts[0], 10) if parts[0] else None
    stop: int | None = None
    symbolic_stop: str | None = None
    if len(parts) >= 2 and parts[1]:
        if _INT_RE.match(parts[1]):
            stop = int(parts[1], 10)
        elif allow_symbolic and _IDENT_RE.match(parts[1]):
            symbolic_stop = parts[1]
        else:
            raise NamelistParseError(
                f"{file_label}:{line}: invalid slice upper bound {parts[1]!r}",
                source=SourceLocation(file_label, line, section),
            )
    stride = 1
    if len(parts) == 3 and parts[2]:
        stride = int(parts[2], 10)
        if stride == 0:
            raise NamelistParseError(
                f"{file_label}:{line}: zero slice stride in {raw_dim!r}",
                source=SourceLocation(file_label, line, section),
            )
    return _DimSpec(
        is_point=False,
        start=start,
        stop=stop,
        stride=stride,
        symbolic_stop=symbolic_stop,
    )


def _expand_assignment_slots(
    *,
    section: str,
    key: str,
    display_key: str,
    sub_raw: str | None,
    rhs_slots: Sequence[_RhsSlot],
    line: int,
    file_label: str,
    broadcast_defaults: bool = False,
) -> list[ParsedAssignment]:
    """Expand scalar or 1D/2D Fortran subscript assignments to slot writes."""
    key_l = key.lower()
    sec_l = section.lower()
    lb0 = _lower_bound_for(sec_l, key_l, 0)
    lb1 = _lower_bound_for(sec_l, key_l, 1)

    if sub_raw is None:
        if not rhs_slots or all(s.is_null for s in rhs_slots):
            raw_tok = rhs_slots[0].raw_token if rhs_slots else ""
            return [
                ParsedAssignment(
                    key=key_l,
                    display_key=display_key,
                    subscript=None,
                    type_tag="null",
                    value=None,
                    raw_token=raw_tok,
                    line=line,
                    is_null=True,
                )
            ]
        if len(rhs_slots) == 1 and not rhs_slots[0].is_repeat:
            slot = rhs_slots[0]
            return [
                ParsedAssignment(
                    key=key_l,
                    display_key=display_key,
                    subscript=None,
                    type_tag=slot.type_tag,
                    value=slot.value,
                    raw_token=slot.raw_token,
                    line=line,
                )
            ]
        out: list[ParsedAssignment] = []
        for k, slot in enumerate(rhs_slots):
            if slot.is_null:
                continue
            out.append(
                ParsedAssignment(
                    key=key_l,
                    display_key=display_key,
                    subscript=str(lb0 + k),
                    type_tag=slot.type_tag,
                    value=slot.value,
                    raw_token=slot.raw_token,
                    line=line,
                    is_slice=len(rhs_slots) > 1 or slot.is_repeat,
                    slice_spec=None,
                )
            )
        return out

    dims_raw = [d.strip() for d in sub_raw.split(",")]
    if len(dims_raw) > 2:
        raise NamelistParseError(
            f"{file_label}:{line}: >2D subscript "
            f"'{key}({sub_raw})' unsupported",
            source=SourceLocation(file_label, line, sec_l),
        )

    dims = [
        _parse_dim_spec(
            d,
            file_label=file_label,
            line=line,
            section=sec_l,
            allow_symbolic=broadcast_defaults,
        )
        for d in dims_raw
    ]

    if len(dims) == 1:
        d0 = dims[0]
        if broadcast_defaults and not d0.is_point and len(rhs_slots) == 1:
            cap = d0.capacity(lb0)
            if cap is not None and cap > 0 and not rhs_slots[0].is_null:
                slot = rhs_slots[0]
                return [
                    ParsedAssignment(
                        key=key_l,
                        display_key=display_key,
                        subscript=str(d0.index_at(k, lb0)),
                        type_tag=slot.type_tag,
                        value=slot.value,
                        raw_token=slot.raw_token,
                        line=line,
                        is_slice=True,
                        slice_spec=sub_raw,
                    )
                    for k in range(cap)
                ]

        if not d0.is_point:
            cap = d0.capacity(lb0)
            if cap is not None and len(rhs_slots) > cap:
                raise NamelistParseError(
                    f"{file_label}:{line}: too many values ({len(rhs_slots)}) "
                    f"for '{key}({sub_raw})' (capacity {cap})",
                    source=SourceLocation(file_label, line, sec_l),
                )

        if not rhs_slots or all(s.is_null for s in rhs_slots):
            idx0 = d0.index_at(0, lb0)
            return [
                ParsedAssignment(
                    key=key_l,
                    display_key=display_key,
                    subscript=str(idx0),
                    type_tag="null",
                    value=None,
                    raw_token=rhs_slots[0].raw_token if rhs_slots else "",
                    line=line,
                    is_null=True,
                    is_slice=not d0.is_point,
                    slice_spec=sub_raw if not d0.is_point else None,
                )
            ]

        is_trailing_multi = d0.is_point and len(rhs_slots) > 1
        out = []
        for k, slot in enumerate(rhs_slots):
            if slot.is_null:
                continue
            idx = d0.index_at(k, lb0)
            out.append(
                ParsedAssignment(
                    key=key_l,
                    display_key=display_key,
                    subscript=str(idx),
                    type_tag=slot.type_tag,
                    value=slot.value,
                    raw_token=slot.raw_token,
                    line=line,
                    is_slice=(not d0.is_point) or is_trailing_multi,
                    slice_spec=(
                        sub_raw
                        if not d0.is_point
                        else (f"{idx}.." if is_trailing_multi else None)
                    ),
                )
            )
        return out

    # 2D array subscripts (column-major Fortran layout).
    d0, d1 = dims
    cap2d: int | None
    if d0.is_point and d1.is_point:
        cap2d = 1
    elif d0.is_point and not d1.is_point:
        cap2d = d1.capacity(lb1)
    elif not d0.is_point and d1.is_point:
        cap2d = d0.capacity(lb0)
    else:
        r0 = d0.capacity(lb0)
        c1 = d1.capacity(lb1)
        if r0 is not None and c1 is not None:
            cap2d = r0 * c1
        elif len(rhs_slots) <= 1:
            cap2d = None
        else:
            raise NamelistParseError(
                f"{file_label}:{line}: 2D slice '{key}({sub_raw})' with "
                "multiple values requires bounded first dimension",
                source=SourceLocation(file_label, line, sec_l),
            )

    if cap2d is not None and len(rhs_slots) > cap2d:
        raise NamelistParseError(
            f"{file_label}:{line}: too many values ({len(rhs_slots)}) for "
            f"'{key}({sub_raw})' (capacity {cap2d})",
            source=SourceLocation(file_label, line, sec_l),
        )

    is_slice = (not d0.is_point) or (not d1.is_point)
    if not rhs_slots or all(s.is_null for s in rhs_slots):
        i0 = d0.index_at(0, lb0)
        j0 = d1.index_at(0, lb1)
        return [
            ParsedAssignment(
                key=key_l,
                display_key=display_key,
                subscript=f"{i0},{j0}",
                type_tag="null",
                value=None,
                raw_token=rhs_slots[0].raw_token if rhs_slots else "",
                line=line,
                is_null=True,
                is_slice=is_slice,
                slice_spec=sub_raw if is_slice else None,
            )
        ]

    out = []
    rows0 = d0.capacity(lb0) or 1
    for k, slot in enumerate(rhs_slots):
        if slot.is_null:
            continue
        if d0.is_point and d1.is_point:
            i_idx = d0.index_at(0, lb0)
            j_idx = d1.index_at(0, lb1)
        elif d0.is_point:
            i_idx = d0.index_at(0, lb0)
            j_idx = d1.index_at(k, lb1)
        elif d1.is_point:
            i_idx = d0.index_at(k, lb0)
            j_idx = d1.index_at(0, lb1)
        else:
            i_idx = d0.index_at(k % rows0, lb0)
            j_idx = d1.index_at(k // rows0, lb1)
        out.append(
            ParsedAssignment(
                key=key_l,
                display_key=display_key,
                subscript=f"{i_idx},{j_idx}",
                type_tag=slot.type_tag,
                value=slot.value,
                raw_token=slot.raw_token,
                line=line,
                is_slice=is_slice,
                slice_spec=sub_raw if is_slice else None,
            )
        )
    return out


def _match_lhs_at(
    tokens: Sequence[_LexToken],
    pos: int,
) -> tuple[str, str | None, int, int] | None:
    """If ``tokens[pos:]`` begins an assignment LHS, return metadata."""
    n = len(tokens)
    if pos >= n or tokens[pos].kind != "IDENT":
        return None
    ident = tokens[pos]
    cur = pos + 1
    sub_raw: str | None = None
    if cur < n and tokens[cur].kind == "LPAREN":
        cur += 1
        sub_parts: list[str] = []
        depth = 1
        while cur < n and depth > 0:
            t = tokens[cur]
            if t.kind == "LPAREN":
                depth += 1
                sub_parts.append(t.text)
            elif t.kind == "RPAREN":
                depth -= 1
                if depth > 0:
                    sub_parts.append(t.text)
            else:
                sub_parts.append(t.text)
            cur += 1
        if depth != 0:
            return None
        sub_raw = "".join(sub_parts).strip()
    if cur < n and tokens[cur].kind == "EQ":
        return (ident.text, sub_raw, cur + 1, ident.line)
    return None


def parse_fortran_namelist(
    text: str,
    *,
    file_label: str = "<namelist>",
) -> list[ParsedBlock]:
    """Parse Fortran ``-std=f2008`` namelist blocks into assignments.

    Args:
        text: Raw Fortran namelist source text.
        file_label: Label used in diagnostics for line/source references.

    Returns:
        Ordered list of ``ParsedBlock`` values matching file block order.

    Raises:
        NamelistParseError: On unclosed blocks, invalid subscripts, or bad RHS
            literals.
    """
    tokens = _strip_comments_and_lex(text, file_label=file_label)
    blocks: list[ParsedBlock] = []
    n = len(tokens)
    i = 0

    while i < n:
        tok = tokens[i]
        if tok.kind != "AMPNAME":
            i += 1
            continue

        sec = tok.text
        block_line = tok.line
        i += 1
        assigns: list[ParsedAssignment] = []
        closed = False

        while i < n:
            cur = tokens[i]
            if cur.kind in ("SLASH", "AMPEND"):
                closed = True
                i += 1
                break
            if cur.kind == "COMMA":
                i += 1
                continue

            lhs = _match_lhs_at(tokens, i)
            if lhs is None:
                raise NamelistParseError(
                    f"{file_label}:{cur.line}: unexpected token {cur.raw!r} "
                    f"inside &{sec}",
                    source=SourceLocation(file_label, cur.line, sec),
                )
            display_key, sub_raw, rhs_start, key_line = lhs
            rhs_end = rhs_start
            while rhs_end < n:
                rt = tokens[rhs_end]
                if rt.kind in ("SLASH", "AMPEND"):
                    break
                if rt.kind == "AMPNAME":
                    raise NamelistParseError(
                        f"{file_label}:{rt.line}: nested block '&{rt.text}' "
                        f"before closing '&{sec}'",
                        source=SourceLocation(file_label, rt.line, sec),
                    )
                if _match_lhs_at(tokens, rhs_end) is not None:
                    break
                rhs_end += 1

            rhs_slice = tokens[rhs_start:rhs_end]
            rhs_slots = _parse_rhs_tokens(
                rhs_slice,
                file_label=file_label,
                line=key_line,
                section=sec,
            )
            assigns.extend(
                _expand_assignment_slots(
                    section=sec,
                    key=display_key,
                    display_key=display_key,
                    sub_raw=sub_raw,
                    rhs_slots=rhs_slots,
                    line=key_line,
                    file_label=file_label,
                )
            )
            i = rhs_end

        if not closed:
            raise NamelistParseError(
                f"{file_label}:{block_line}: unclosed namelist '&{sec}'",
                source=SourceLocation(file_label, block_line, sec),
            )
        blocks.append(ParsedBlock(sec, block_line, tuple(assigns)))

    return blocks


def parse_mesa_defaults(
    text: str,
    *,
    namelist: str,
    file_label: str = "<defaults>",
) -> list[ParsedAssignment]:
    """Parse a MESA ``.defaults`` file into baseline assignments.

    MESA ``.defaults`` files use Fortran assignment statements without outer
    ``&namelist ... /`` wrappers and occasionally reference symbolic bounds such
    as ``num_x_ctrls`` or ``binary_num_x_ctrls``.

    Args:
        text: Raw ``.defaults`` file contents.
        namelist: Target namelist section name (e.g. ``"controls"``).
        file_label: Display path used in diagnostics and ``SourceLocation``.

    Returns:
        Expanded ``ParsedAssignment`` records in file order.
    """
    sec = namelist.lower()
    tokens = _strip_comments_and_lex(text, file_label=file_label)
    out: list[ParsedAssignment] = []
    n = len(tokens)
    i = 0

    while i < n:
        tok = tokens[i]
        if tok.kind in ("COMMA", "SLASH", "AMPEND"):
            i += 1
            continue
        lhs = _match_lhs_at(tokens, i)
        if lhs is None:
            i += 1
            continue
        display_key, sub_raw, rhs_start, key_line = lhs
        rhs_end = rhs_start
        while rhs_end < n:
            if tokens[rhs_end].kind in ("SLASH", "AMPEND"):
                break
            if _match_lhs_at(tokens, rhs_end) is not None:
                break
            rhs_end += 1
        rhs_slots = _parse_rhs_tokens(
            tokens[rhs_start:rhs_end],
            file_label=file_label,
            line=key_line,
            section=sec,
        )
        out.extend(
            _expand_assignment_slots(
                section=sec,
                key=display_key,
                display_key=display_key,
                sub_raw=sub_raw,
                rhs_slots=rhs_slots,
                line=key_line,
                file_label=file_label,
                broadcast_defaults=True,
            )
        )
        i = rhs_end
    return out


def discover_mesa_dir(mesa_dir: Path | str | None = None) -> Path | None:
    """Resolve an optional MESA root directory without requiring env vars."""
    if mesa_dir is not None:
        candidate = Path(mesa_dir)
        return candidate if candidate.exists() else None
    env_dir = os.environ.get("MESA_DIR")
    if env_dir:
        candidate = Path(env_dir)
        if (candidate / "star" / "defaults").is_dir():
            return candidate
    return None


@lru_cache(maxsize=4)
def _load_mesa_defaults_from_root(
    root_str: str,
) -> dict[str, list[tuple[str, list[ParsedAssignment]]]]:
    root = Path(root_str)
    bundle: dict[str, list[tuple[str, list[ParsedAssignment]]]] = {}
    for nl, relpaths in DEFAULT_FILE_SPECS:
        chunks: list[tuple[str, list[ParsedAssignment]]] = []
        for rel in relpaths:
            fpath = root / rel
            if not fpath.is_file():
                continue
            parsed = parse_mesa_defaults(
                fpath.read_text(encoding="utf-8", errors="replace"),
                namelist=nl,
                file_label=rel,
            )
            chunks.append((rel, parsed))
        if chunks:
            bundle[nl] = chunks
    return bundle


def load_mesa_defaults_bundle(
    mesa_dir: Path | str | None = None,
    *,
    defaults_overrides: Mapping[str, str] | None = None,
) -> dict[str, list[tuple[str, list[ParsedAssignment]]]]:
    """Load MESA ``.defaults`` assignments grouped by canonical namelist.

    Args:
        mesa_dir: Optional MESA root containing ``*/defaults/*.defaults``.
        defaults_overrides: Optional mapping of ``namelist`` -> raw text,
            applied after (or in place of) files from ``mesa_dir``.

    Returns:
        Mapping of ``namelist`` -> list of ``(file_label, assignments)``.
    """
    bundle: dict[str, list[tuple[str, list[ParsedAssignment]]]] = {}
    if mesa_dir is not None:
        cached = _load_mesa_defaults_from_root(str(Path(mesa_dir).resolve()))
        for nl, chunks in cached.items():
            bundle[nl] = list(chunks)

    if defaults_overrides:
        for nl, raw_text in defaults_overrides.items():
            nl_l = nl.lower()
            label = f"<defaults:{nl_l}>"
            parsed = parse_mesa_defaults(
                raw_text, namelist=nl_l, file_label=label
            )
            bundle.setdefault(nl_l, []).append((label, parsed))
    return bundle


@lru_cache(maxsize=1)
def _load_known_controls_registry() -> dict[tuple[str, str], dict[str, str]]:
    """Load pure-Python V2-M1 migration map control metadata when available."""
    try:
        from spyres.migrate.store import (
            default_map_dir,
            load_migration_map_with_errors,
        )

        map_dir = default_map_dir()
        if not map_dir.is_dir():
            return {}
        mmap, _errs = load_migration_map_with_errors(map_dir)
    except (ImportError, OSError):
        return {}
    if mmap is None:
        return {}

    registry: dict[tuple[str, str], dict[str, str]] = {}
    for entry in mmap.entries:
        if entry.namelist:
            registry[(entry.namelist.lower(), entry.mesa_name.lower())] = {
                "display_key": entry.mesa_name,
                "status": str(entry.status),
                "read_when": entry.read_when,
                "mesa_source": entry.mesa_source,
            }
    return registry


def _resolve_include_target(
    base_dir: Path,
    target_name: str,
) -> Path:
    """Resolve ``extra_*_inlist_name`` strictly against case work dir.

    Matches MESA's ``open(..., file=trim(filename))`` relative to the process
    working directory (``star/private/ctrls_io.f90:672``).
    """
    return (base_dir / target_name).resolve()


def _parse_include_directive(
    section: str,
    key: str,
    subscript: str | None,
) -> tuple[str, int] | None:
    """Classify ``read_extra_*_inlist`` / ``extra_*_inlist_name`` keys."""
    prefix = SECTION_INCLUDE_PREFIX.get(section, section)
    key_l = key.lower()
    read_base = f"read_extra_{prefix}_inlist"
    name_base = f"extra_{prefix}_inlist"

    if key_l == read_base:
        slot = int(subscript, 10) if subscript and subscript.isdigit() else 1
        if 1 <= slot <= MAX_INCLUDE_SLOTS:
            return ("read", slot)
        return None
    if key_l == f"{name_base}_name":
        slot = int(subscript, 10) if subscript and subscript.isdigit() else 1
        if 1 <= slot <= MAX_INCLUDE_SLOTS:
            return ("name", slot)
        return None

    # Legacy scalar aliases observed in MESA (e.g. simplex_search_controls).
    for slot in range(1, MAX_INCLUDE_SLOTS + 1):
        if key_l == f"{read_base}{slot}":
            return ("read", slot)
        if key_l == f"{name_base}{slot}_name":
            return ("name", slot)
    return None


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display_relpath(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.name


@dataclass
class _ExtraSlots:
    """Shared module-state include slots for one MESA namelist reader.

    MESA keeps ``read_extra_<sec>_inlist(1:5)`` and
    ``extra_<sec>_inlist_name(1:5)`` in module scope across recursive calls:
    each child read overwrites slots in place, and the include loop copies and
    resets each slot immediately before descending into it
    (``star/private/ctrls_io.f90:697-708``;
    ``star/private/star_job_ctrls_io.f90:597-607``;
    ``star/private/pgstar_ctrls_io.f90:3123-3133``;
    ``eos/private/eos_ctrls_io.f90:344-354``;
    ``kap/private/kap_ctrls_io.f90:207-217``;
    ``colors/private/colors_ctrls_io.f90:133-143``).
    """

    read: list[bool] = field(
        default_factory=lambda: [False] * MAX_INCLUDE_SLOTS
    )
    name: list[str] = field(
        default_factory=lambda: ["undefined"] * MAX_INCLUDE_SLOTS
    )
    line: list[int] = field(default_factory=lambda: [0] * MAX_INCLUDE_SLOTS)
    owner: list[Path | None] = field(
        default_factory=lambda: [None] * MAX_INCLUDE_SLOTS
    )
    aborted: bool = False


class _ResolutionSession:
    """Stateful single-stage resolver recording ordered provenance."""

    def __init__(
        self,
        *,
        stage_id: str,
        base_dir: Path,
        defaults_bundle: Mapping[str, list[tuple[str, list[ParsedAssignment]]]],
        registry: Mapping[tuple[str, str], dict[str, str]],
        strict_unknown_controls: bool = False,
        strict_missing_includes: bool = False,
    ) -> None:
        self.stage_id = stage_id
        self.base_dir = base_dir.resolve()
        self.defaults_bundle = defaults_bundle
        self.registry = registry
        self.strict_unknown_controls = strict_unknown_controls
        self.strict_missing_includes = strict_missing_includes
        self._seq = 0
        self.resolved: dict[tuple[str, str], ControlProvenance] = {}
        self.warnings: list[ConflictWarning] = []
        self.errors: list[dict[str, Any]] = []
        self.include_graph: dict[str, list[str]] = {}
        self.inputs_meta: dict[str, dict[str, Any]] = {}
        self._parsed_cache: dict[Path, list[ParsedBlock]] = {}
        self._slot_slices: dict[tuple[str, str, str], bool] = {}
        self._extra_slots: dict[str, _ExtraSlots] = {}

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _get_or_create_entry(
        self,
        namelist: str,
        key: str,
        *,
        display_key: str,
        is_array: bool,
    ) -> ControlProvenance:
        nl = namelist.lower()
        k = key.lower()
        pair = (nl, k)
        entry = self.resolved.get(pair)
        if entry is None:
            reg_info = self.registry.get(pair, {})
            dkey = reg_info.get("display_key") or display_key or key
            entry = ControlProvenance(
                key=k,
                namelist=nl,
                effective_value={} if is_array else None,
                element_values={},
                history=[],
                is_array=is_array,
                display_key=dkey,
            )
            self.resolved[pair] = entry
        elif is_array and not entry.is_array:
            entry.is_array = True
            if not isinstance(entry.effective_value, dict):
                entry.effective_value = dict(entry.element_values)
        return entry

    def _apply_defaults_for_section(self, section: str) -> None:
        sec_l = section.lower()
        for file_label, assigns in self.defaults_bundle.get(sec_l, ()):
            for item in assigns:
                src = SourceLocation(file_label, item.line, sec_l)
                is_arr = item.subscript is not None
                entry = self._get_or_create_entry(
                    sec_l,
                    item.key,
                    display_key=item.display_key,
                    is_array=is_arr,
                )
                effective_sub = item.subscript
                if effective_sub is None and (
                    entry.is_array or entry.element_values
                ):
                    effective_sub = _array_lower_bound_slot(
                        sec_l, item.key, entry
                    )
                ev = WriteEvent(
                    seq=self._next_seq(),
                    stage_id=self.stage_id,
                    model_number=None,
                    kind=WriteKind.MESA_DEFAULT,
                    subscript=effective_sub,
                    value=item.value,
                    raw_token=item.raw_token,
                    source=src,
                    is_slice=item.is_slice,
                    slice_spec=item.slice_spec,
                )
                entry.history.append(ev)
                if not item.is_null:
                    if effective_sub is not None:
                        entry.element_values[effective_sub] = item.value
                        entry.effective_value = dict(entry.element_values)
                        entry.default_slots.add(effective_sub)
                    else:
                        entry.effective_value = item.value
                        entry.default_slots.add("")

    def _record_assignment(
        self,
        *,
        section: str,
        item: ParsedAssignment,
        source: SourceLocation,
        kind: WriteKind,
        seen_in_block: set[tuple[str, str | None]],
        reason: str | None = None,
        actor: str | None = None,
    ) -> None:
        sec_l = section.lower()
        if (
            self.strict_unknown_controls
            and self.registry
            and (sec_l, item.key) not in self.registry
            and _parse_include_directive(sec_l, item.key, item.subscript)
            is None
        ):
            raise UnknownControlError(
                f"{source.file}:{item.line}: unknown control "
                f"'{sec_l}.{item.key}'",
                code="CFG-ERR-002",
                source=source,
            )

        is_arr = item.subscript is not None
        entry = self._get_or_create_entry(
            sec_l,
            item.key,
            display_key=item.display_key,
            is_array=is_arr,
        )
        effective_sub = item.subscript
        if effective_sub is None and (entry.is_array or entry.element_values):
            effective_sub = _array_lower_bound_slot(sec_l, item.key, entry)
        prior_same_slot = entry.slot_history(effective_sub)
        non_default_prior = [
            p for p in prior_same_slot if p.kind != WriteKind.MESA_DEFAULT
        ]
        default_prior = [
            p for p in prior_same_slot if p.kind == WriteKind.MESA_DEFAULT
        ]

        ev = WriteEvent(
            seq=self._next_seq(),
            stage_id=self.stage_id,
            model_number=None,
            kind=kind,
            subscript=effective_sub,
            value=item.value,
            raw_token=item.raw_token,
            source=source,
            reason=reason,
            actor=actor,
            is_slice=item.is_slice,
            slice_spec=item.slice_spec,
        )
        entry.history.append(ev)

        if not item.is_null:
            if effective_sub is not None:
                entry.element_values[effective_sub] = item.value
                entry.effective_value = dict(entry.element_values)
            else:
                entry.effective_value = item.value

        # Skip CFG-OVR-002/003 chatter for shared include trigger variables;
        # intra-block duplicates on them still trigger CFG-OVR-001.
        is_inc_directive = (
            _parse_include_directive(sec_l, item.key, effective_sub) is not None
        )
        slot_id = _canonical_slot_key(effective_sub)
        subject = _subject_for_key(sec_l, item.key, effective_sub)

        if kind == WriteKind.EXPLICIT_OVERRIDE:
            if prior_same_slot:
                prev = prior_same_slot[-1]
                self.warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-OVR-004:{subject}",
                        rule="CFG-OVR-004",
                        subject=subject,
                        warning_class="overwrite",
                        severity="warn",
                        stage_id=self.stage_id,
                        message=(
                            f"Explicit override replaces {subject} "
                            f"({prev.value!r} -> {item.value!r})"
                        ),
                        sources=(prev.source, source),
                        details={
                            "effective_value": item.value,
                            "old_value": prev.value,
                            "new_value": item.value,
                            "reason": reason,
                            "actor": actor,
                            "upstream_ref": "star/private/ctrls_io.f90:1505",
                        },
                    )
                )
            return

        if non_default_prior:
            prev = non_default_prior[-1]
            same_file_same_block = (item.key, item.subscript) in seen_in_block
            any_slice = item.is_slice or prev.is_slice
            cross_include = (
                source.include_chain != prev.source.include_chain
                or source.file != prev.source.file
            )

            if is_arr and any_slice and not is_inc_directive:
                self.warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-OVR-003:{subject}",
                        rule="CFG-OVR-003",
                        subject=subject,
                        warning_class="overwrite",
                        severity="warn",
                        stage_id=self.stage_id,
                        message=(
                            f"Overlapping array slice/element write on "
                            f"{subject} ({prev.value!r} -> {item.value!r})"
                        ),
                        sources=(prev.source, source),
                        details={
                            "effective_value": item.value,
                            "subscript": item.subscript,
                            "old_slice": prev.slice_spec,
                            "new_slice": item.slice_spec,
                            "old_value": prev.value,
                            "new_value": item.value,
                            "upstream_ref": (
                                "star/defaults/controls.defaults:2713"
                            ),
                        },
                    )
                )
            elif cross_include and not is_inc_directive:
                self.warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-OVR-002:{subject}",
                        rule="CFG-OVR-002",
                        subject=subject,
                        warning_class="overwrite",
                        severity="warn",
                        stage_id=self.stage_id,
                        message=(
                            f"Include traversal overwrites {subject} across "
                            f"{prev.source.file} -> {source.file} "
                            f"({prev.value!r} -> {item.value!r})"
                        ),
                        sources=(prev.source, source),
                        details={
                            "effective_value": item.value,
                            "old_value": prev.value,
                            "new_value": item.value,
                            "include_chain": list(source.include_chain),
                            "upstream_ref": (
                                "star/private/ctrls_io.f90:698-706"
                            ),
                        },
                    )
                )
            elif same_file_same_block:
                self.warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-OVR-001:{subject}",
                        rule="CFG-OVR-001",
                        subject=subject,
                        warning_class="overwrite",
                        severity="warn",
                        stage_id=self.stage_id,
                        message=(
                            f"Repeated assignment to {subject} in "
                            f"{source.file} ({prev.value!r} -> {item.value!r})"
                        ),
                        sources=(prev.source, source),
                        details={
                            "effective_value": item.value,
                            "old_value": prev.value,
                            "new_value": item.value,
                            "upstream_ref": (
                                "star/private/ctrls_io.f90:677,694"
                            ),
                        },
                    )
                )
        elif (
            is_arr
            and default_prior
            and not is_inc_directive
            and _is_defaults_slice_conflict(default_prior, item)
        ):
            prev = default_prior[-1]
            self.warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-OVR-003:{subject}",
                    rule="CFG-OVR-003",
                    subject=subject,
                    warning_class="overwrite",
                    severity="warn",
                    stage_id=self.stage_id,
                    message=(
                        f"Inlist array write overrides MESA defaults slice "
                        f"on {subject} ({prev.value!r} -> {item.value!r})"
                    ),
                    sources=(prev.source, source),
                    details={
                        "effective_value": item.value,
                        "subscript": item.subscript,
                        "old_slice": prev.slice_spec,
                        "new_slice": item.slice_spec,
                        "old_value": prev.value,
                        "new_value": item.value,
                        "upstream_ref": "star/defaults/controls.defaults:2713",
                    },
                )
            )

        self._slot_slices[(sec_l, item.key, slot_id)] = (
            self._slot_slices.get((sec_l, item.key, slot_id), False)
            or item.is_slice
        )
        seen_in_block.add((item.key, item.subscript))

    def _read_blocks(self, path: Path) -> list[ParsedBlock]:
        resolved = path.resolve()
        cached = self._parsed_cache.get(resolved)
        if cached is not None:
            return cached
        rel = _display_relpath(resolved, self.base_dir)
        blocks = parse_fortran_namelist(
            resolved.read_text(encoding="utf-8", errors="replace"),
            file_label=rel,
        )
        self._parsed_cache[resolved] = blocks
        self.inputs_meta.setdefault(
            rel,
            {
                "stage": self.stage_id,
                "kind": "inlist",
                "path": rel,
                "sha256": _file_sha256(resolved),
                "includes": [],
            },
        )
        return blocks

    def resolve_section_dfs(
        self,
        section: str,
        file_path: Path,
        *,
        depth: int,
        include_chain: tuple[str, ...],
        active_stack: tuple[Path, ...],
        gui_active: bool,
    ) -> None:
        """Resolve one namelist section using MESA's shared 5-slot reader.

        Starts at ``depth = 1`` and errors at ``depth >= 10`` (at most 9 nested
        files), matching ``star/private/ctrls_io.f90:628,665`` and the other
        readers listed in ``NAMELIST_READER_REFS``.
        """
        sec_l = section.lower()
        slots = self._extra_slots.setdefault(sec_l, _ExtraSlots())
        if slots.aborted:
            return

        reader_ref = NAMELIST_READER_REFS.get(
            sec_l, NAMELIST_READER_REFS["controls"]
        )
        resolved_path = file_path.resolve()
        rel_file = _display_relpath(resolved_path, self.base_dir)

        if depth >= MAX_INCLUDE_DEPTH:
            raise IncludeDepthError(
                f"Include depth {depth} reached MESA limit "
                f"({MAX_INCLUDE_DEPTH}) for '{rel_file}'",
                code="CFG-ERR-004",
                source=SourceLocation(rel_file, 1, sec_l, include_chain),
                details={
                    "depth": depth,
                    "include_chain": list(include_chain),
                    "upstream_ref": reader_ref,
                },
            )

        blocks = self._read_blocks(resolved_path)

        # Fortran `READ(unit, nml=sec)` consumes the first matching block.
        matching_block: ParsedBlock | None = None
        for blk in blocks:
            if blk.namelist == sec_l:
                matching_block = blk
                break
        if matching_block is None:
            if sec_l in GUI_SECTIONS and not gui_active:
                return
            if sec_l in MISSING_GROUP_WARN_SECTIONS:
                # eos/kap/colors treat IOSTAT_END as a WARNING, keep stored
                # controls, and return with ierr = 0 without running includes.
                self.warnings.append(
                    ConflictWarning(
                        warning_id=f"CFG-INC-002:{sec_l}.{rel_file}",
                        rule="CFG-INC-002",
                        subject=f"{sec_l}.{rel_file}",
                        warning_class="include",
                        severity="warn",
                        stage_id=self.stage_id,
                        message=(
                            f"WARNING: Failed to find {sec_l} namelist in "
                            f"file: {rel_file}"
                        ),
                        sources=(
                            SourceLocation(rel_file, 1, sec_l, include_chain),
                        ),
                        details={"upstream_ref": reader_ref},
                    )
                )
                return
            # Other readers treat IOSTAT_END as ierr /= 0 and stop further
            # reads for this namelist (star/private/ctrls_io.f90:677-691,706).
            slots.aborted = True
            self.errors.append(
                {
                    "id": f"CFG-INC-003:{sec_l}.{rel_file}",
                    "severity": "error",
                    "stage": self.stage_id,
                    "message": (
                        f"Failed to find {sec_l} namelist in file: {rel_file}"
                    ),
                    "source": SourceLocation(
                        rel_file, 1, sec_l, include_chain
                    ).to_dict(),
                    "details": {"upstream_ref": reader_ref},
                }
            )
            return

        seen_in_block: set[tuple[str, str | None]] = set()
        for item in matching_block.assignments:
            src = SourceLocation(
                file=rel_file,
                line=item.line,
                namelist=sec_l,
                include_chain=include_chain,
            )
            self._record_assignment(
                section=sec_l,
                item=item,
                source=src,
                kind=WriteKind.INLIST_ASSIGNMENT,
                seen_in_block=seen_in_block,
            )
            inc = _parse_include_directive(sec_l, item.key, item.subscript)
            if inc is not None:
                kind_tag, slot = inc
                idx = slot - 1
                if kind_tag == "read" and isinstance(item.value, bool):
                    slots.read[idx] = item.value
                    slots.line[idx] = item.line
                    slots.owner[idx] = (
                        file_path.resolve() if item.value else None
                    )
                elif kind_tag == "name" and isinstance(item.value, str):
                    slots.name[idx] = item.value
                    if slots.line[idx] == 0:
                        slots.line[idx] = item.line
                    slots.owner[idx] = file_path.resolve()

        prefix = SECTION_INCLUDE_PREFIX.get(sec_l, sec_l)
        # Shared module-state copy-and-reset loop (ctrls_io.f90:697-708;
        # pgstar_ctrls_io.f90:3123-3133; star_job_ctrls_io.f90:597-607;
        # eos_ctrls_io.f90:344-354; kap_ctrls_io.f90:207-217).
        for slot in range(1, MAX_INCLUDE_SLOTS + 1):
            idx = slot - 1
            read_flag = slots.read[idx]
            slots.read[idx] = False
            raw_target = slots.name[idx].strip()
            slots.name[idx] = "undefined"
            trig_line = slots.line[idx] or matching_block.line
            slots.line[idx] = 0
            owner_file = slots.owner[idx]
            slots.owner[idx] = None

            if not read_flag:
                continue
            # Only blank filenames are skipped by Fortran len_trim(filename)>0
            # (ctrls_io.f90:671); 'undefined' is opened like any other name.
            if not raw_target:
                continue

            target_path = _resolve_include_target(self.base_dir, raw_target)
            hop = (
                f"{rel_file}:{trig_line} -> read_extra_{prefix}_inlist({slot})"
            )
            next_chain = (*include_chain, hop)

            # An inherited slot armed by an ancestor and already cleared above
            # terminates finitely (e.g. 20M_pre_ms_to_core_collapse pgstar
            # slots 2 and 3); only a slot armed by file_path pointing back into
            # active_stack forms a true cycle.
            if target_path in active_stack and (
                owner_file == file_path.resolve()
            ):
                cycle_rel = _display_relpath(target_path, self.base_dir)
                raise CyclicIncludeError(
                    f"Cyclic read_extra_{prefix}_inlist include detected: "
                    f"{' | '.join(next_chain)} -> {cycle_rel}",
                    code="CFG-ERR-003",
                    source=SourceLocation(
                        rel_file, trig_line, sec_l, next_chain
                    ),
                    details={
                        "include_chain": list(next_chain),
                        "cycle_target": cycle_rel,
                        "upstream_ref": reader_ref,
                    },
                )

            next_depth = depth + 1
            if next_depth >= MAX_INCLUDE_DEPTH:
                raise IncludeDepthError(
                    f"Include depth {next_depth} reached MESA limit "
                    f"({MAX_INCLUDE_DEPTH}) for '{raw_target}'",
                    code="CFG-ERR-004",
                    source=SourceLocation(
                        rel_file, trig_line, sec_l, next_chain
                    ),
                    details={
                        "depth": next_depth,
                        "include_chain": list(next_chain),
                        "upstream_ref": reader_ref,
                    },
                )

            if not target_path.is_file():
                if sec_l in GUI_SECTIONS and not gui_active:
                    continue
                msg = (
                    f"{rel_file}:{trig_line}: missing included inlist "
                    f"'{raw_target}' for &{sec_l}"
                )
                if self.strict_missing_includes:
                    raise MissingIncludeError(
                        msg,
                        code="CFG-ERR-005",
                        source=SourceLocation(
                            rel_file, trig_line, sec_l, next_chain
                        ),
                        details={"upstream_ref": reader_ref},
                    )
                # `if (ierr /= 0) return` stops further reads in this namelist
                # at every enclosing level (ctrls_io.f90:672-676,706).
                slots.aborted = True
                self.errors.append(
                    {
                        "id": f"CFG-INC-001:{sec_l}.{raw_target}",
                        "severity": "error",
                        "stage": self.stage_id,
                        "message": msg,
                        "source": SourceLocation(
                            rel_file, trig_line, sec_l, next_chain
                        ).to_dict(),
                        "details": {"upstream_ref": reader_ref},
                    }
                )
                return

            target_rel = _display_relpath(target_path, self.base_dir)
            self.include_graph.setdefault(rel_file, [])
            if target_rel not in self.include_graph[rel_file]:
                self.include_graph[rel_file].append(target_rel)
            meta = self.inputs_meta.get(rel_file)
            if meta is not None and target_rel not in meta["includes"]:
                meta["includes"].append(target_rel)

            self.resolve_section_dfs(
                sec_l,
                target_path,
                depth=next_depth,
                include_chain=next_chain,
                active_stack=(*active_stack, target_path),
                gui_active=gui_active,
            )
            if slots.aborted:
                return


def _is_defaults_slice_conflict(
    default_events: Sequence[WriteEvent],
    item: ParsedAssignment,
) -> bool:
    """Detect intentional override of multi-slot ``.defaults`` slice writes."""
    if not default_events:
        return False
    # Ignore empty/zero sentinel defaults (e.g. xa_function_species(:) = '').
    non_empty_slice = any(
        ev.is_slice and ev.value not in ("", None) for ev in default_events
    )
    if non_empty_slice:
        return True
    # Also warn when .defaults itself overrode an earlier .defaults slice and
    # the user writes that specific slot with a different value.
    return len(default_events) >= 2 and any(
        ev.is_slice for ev in default_events
    )


def _parse_override_arg(spec: str) -> RawOverride:
    """Parse ``namelist.key=val`` or ``namelist.key(sub)=val`` override."""
    if "=" not in spec:
        raise InlistResolutionError(
            f"Invalid override {spec!r}; expected namelist.key=value"
        )
    lhs, raw_val = spec.split("=", 1)
    if "." not in lhs:
        raise InlistResolutionError(
            f"Invalid override target {lhs!r}; expected namelist.key"
        )
    nl, rest = lhs.strip().split(".", 1)
    sub: str | None = None
    key = rest
    if "(" in rest:
        if not rest.endswith(")"):
            raise InlistResolutionError(
                f"Malformed subscript in override target {lhs!r}"
            )
        key, sub_part = rest[:-1].split("(", 1)
        sub = sub_part.strip()
    _tag, val = _parse_scalar_token(
        raw_val.strip(),
        file_label="<override>",
        line=1,
        section=nl.lower(),
    )
    return (nl.lower(), key.strip().lower(), sub, val)


def _normalize_overrides(
    overrides: Sequence[RawOverride | str] | Mapping[str, Any] | None,
) -> list[tuple[str, str, str | None, ControlScalar, str]]:
    out: list[tuple[str, str, str | None, ControlScalar, str]] = []
    if overrides is None:
        return out
    if isinstance(overrides, Mapping):
        for target, val in overrides.items():
            nl, key, sub, _unused = _parse_override_arg(f"{target}=0")
            if isinstance(val, str) and (
                val.startswith(("'", '"'))
                or val.lower() in (".true.", ".false.", "t", "f")
            ):
                _t, parsed = _parse_scalar_token(
                    val, file_label="<override>", line=1, section=nl
                )
                out.append((nl, key, sub, parsed, val))
            else:
                out.append((nl, key, sub, val, repr(val)))
        return out

    for item in overrides:
        if isinstance(item, str):
            nl, key, sub, val = _parse_override_arg(item)
            raw_val = item.split("=", 1)[1].strip()
            out.append((nl, key, sub, val, raw_val))
        else:
            nl, key, sub, val = item
            out.append((nl.lower(), key.lower(), sub, val, repr(val)))
    return out


def _compute_digest(
    resolved: Mapping[tuple[str, str], ControlProvenance],
) -> str:
    """Compute canonical SHA-256 over sorted effective settings."""
    h = hashlib.sha256()
    for (sec, key), entry in sorted(resolved.items()):
        payload = f"{sec}.{key}={entry.effective_value!r}\n"
        h.update(payload.encode("utf-8"))
    return h.hexdigest()


def resolve_inlist(
    inlist_path: Path | str,
    *,
    mesa_dir: Path | str | None = None,
    defaults_bundle: Mapping[str, list[tuple[str, list[ParsedAssignment]]]]
    | None = None,
    defaults_overrides: Mapping[str, str] | None = None,
    overrides: Sequence[RawOverride | str] | Mapping[str, Any] | None = None,
    override_actor: str = "cli:--override",
    stage_id: str = "stage_1",
    base_dir: Path | None = None,
    sections: Sequence[str] | None = None,
    strict_unknown_controls: bool = False,
    strict_missing_includes: bool = False,
    validate_registry: bool = True,
    run_conflict_rules: bool = True,
    apply_workspace_config: bool = True,
) -> ResolutionResult:
    """Resolve one entry MESA inlist and record full provenance and conflicts.

    Args:
        inlist_path: Path to entry inlist (e.g. ``inlist_project``).
        mesa_dir: Optional MESA installation root for ``.defaults`` baselines.
        defaults_bundle: Preloaded ``.defaults`` bundle to avoid re-parsing.
        defaults_overrides: Optional inline ``.defaults`` text by namelist.
        overrides: Optional programmatic/CLI override layer (``CFG-OVR-004``).
        override_actor: Actor label recorded on explicit overrides.
        stage_id: Stage identifier stored in emitted ``WriteEvent`` objects.
        base_dir: Base directory for relative paths (defaults to parent dir).
        sections: Optional subset of namelist sections to resolve.
        strict_unknown_controls: Raise ``UnknownControlError`` on unknown keys.
        strict_missing_includes: Raise ``MissingIncludeError`` on missing active
            ``read_extra_*_inlist`` files.
        validate_registry: Consult V2-M1 migration map registry when available.
        run_conflict_rules: Evaluate Class 2 & Class 3 rules after DFS.
        apply_workspace_config: Load optional ``spyres.toml`` and
            ``cli_overrides.toml`` files from ``base_dir``.

    Returns:
        ``ResolutionResult`` with effective settings, histories, and warnings.
    """
    from spyres.migrate.conflict_rules import (
        evaluate_stage_conflicts,
        load_cli_overrides,
        load_spyres_config,
    )

    entry_path = Path(inlist_path).resolve()
    if not entry_path.is_file():
        raise InlistResolutionError(f"Inlist file not found: {entry_path}")

    root_dir = (base_dir or entry_path.parent).resolve()
    m_dir = discover_mesa_dir(mesa_dir)
    if defaults_bundle is None:
        loaded_defaults = load_mesa_defaults_bundle(
            m_dir, defaults_overrides=defaults_overrides
        )
    else:
        loaded_defaults = dict(defaults_bundle)

    registry = _load_known_controls_registry() if validate_registry else {}
    session = _ResolutionSession(
        stage_id=stage_id,
        base_dir=root_dir,
        defaults_bundle=loaded_defaults,
        registry=registry,
        strict_unknown_controls=strict_unknown_controls,
        strict_missing_includes=strict_missing_includes,
    )

    blocks = session._read_blocks(entry_path)
    present_sections: list[str] = []
    for blk in blocks:
        if blk.namelist not in present_sections:
            present_sections.append(blk.namelist)
    extra_sections = [s for s in loaded_defaults if s not in present_sections]

    ordered: list[str] = []
    for sec in CANONICAL_SECTION_ORDER:
        if sec in present_sections or sec in extra_sections:
            ordered.append(sec)
    for sec in present_sections:
        if sec not in ordered:
            ordered.append(sec)
    if sections is not None:
        wanted = {s.lower() for s in sections}
        ordered = [s for s in ordered if s in wanted]

    for sec in ordered:
        session._apply_defaults_for_section(sec)

    # Resolve job sections first so pgstar_flag / pgbinary_flag are known.
    for sec in ordered:
        gui_active = False
        if sec == "pgstar":
            entry = session.resolved.get(("star_job", "pgstar_flag"))
            gui_active = bool(entry and entry.effective_value is True)
        elif sec == "pgbinary":
            entry = session.resolved.get(("binary_job", "pgbinary_flag"))
            gui_active = bool(entry and entry.effective_value is True)
        elif sec == "astero_pgstar_controls":
            entry = session.resolved.get(
                ("astero_search_controls", "use_pgstar")
            )
            gui_active = bool(entry and entry.effective_value is True)

        if sec in present_sections:
            session.resolve_section_dfs(
                sec,
                entry_path,
                depth=1,
                include_chain=(),
                active_stack=(entry_path,),
                gui_active=gui_active,
            )

    # Apply optional spyres.toml base config and cli_overrides.toml files.
    policy_mode = "warn"
    acknowledged_ids: tuple[str, ...] = ()
    policy_src: SourceLocation | None = None
    wanted_secs = (
        {s.lower() for s in sections} if sections is not None else None
    )
    if apply_workspace_config:
        spyres_cfg = load_spyres_config(
            root_dir / "spyres.toml", base_dir=root_dir
        )
        if spyres_cfg is not None:
            policy_mode = spyres_cfg.policy_mode
            acknowledged_ids = spyres_cfg.acknowledge
            policy_src = SourceLocation(
                file=spyres_cfg.rel_path,
                line=spyres_cfg.acknowledge_line,
                namelist="policy",
            )
            for nl, raw_k, val, line_no, raw_ln in spyres_cfg.section_entries:
                if wanted_secs is not None and nl not in wanted_secs:
                    continue
                if nl not in ordered and nl in loaded_defaults:
                    session._apply_defaults_for_section(nl)
                item = ParsedAssignment(
                    key=raw_k.lower(),
                    display_key=raw_k,
                    subscript=None,
                    type_tag="toml",
                    value=val,
                    raw_token=raw_ln,
                    line=line_no,
                )
                session._record_assignment(
                    section=nl,
                    item=item,
                    source=SourceLocation(spyres_cfg.rel_path, line_no, nl),
                    kind=WriteKind.INLIST_ASSIGNMENT,
                    seen_in_block=set(),
                )

        cli_ov_entries = load_cli_overrides(
            root_dir / "cli_overrides.toml", base_dir=root_dir
        )
        for nl, raw_k, val, raw_ln, cli_rel, line_no in cli_ov_entries:
            if wanted_secs is not None and nl not in wanted_secs:
                continue
            if nl not in ordered and nl in loaded_defaults:
                session._apply_defaults_for_section(nl)
            item = ParsedAssignment(
                key=raw_k.lower(),
                display_key=raw_k,
                subscript=None,
                type_tag="override",
                value=val,
                raw_token=raw_ln,
                line=line_no,
            )
            session._record_assignment(
                section=nl,
                item=item,
                source=SourceLocation(cli_rel, line_no, nl),
                kind=WriteKind.EXPLICIT_OVERRIDE,
                seen_in_block=set(),
                reason="CLI override via cli_overrides.toml",
                actor="cli:--set",
            )

    # Apply explicit programmatic / CLI override layer (CFG-OVR-004).
    for nl, key, sub, val, raw_val in _normalize_overrides(overrides):
        if nl not in ordered and nl in loaded_defaults:
            session._apply_defaults_for_section(nl)
        item = ParsedAssignment(
            key=key,
            display_key=key,
            subscript=sub,
            type_tag="override",
            value=val,
            raw_token=raw_val,
            line=1,
        )
        src = SourceLocation(override_actor, None, nl)
        session._record_assignment(
            section=nl,
            item=item,
            source=src,
            kind=WriteKind.EXPLICIT_OVERRIDE,
            seen_in_block=set(),
            reason=f"explicit override via {override_actor}",
            actor=override_actor,
        )

    rel_entry = _display_relpath(entry_path, root_dir)
    digest = _compute_digest(session.resolved)
    spec = StageSpec(stage_id=stage_id, op="inlist", inlist=rel_entry)
    stage_res = StageResolution(
        stage_id=stage_id,
        spec=spec,
        entry_inlist=rel_entry,
        include_graph=session.include_graph,
        resolved=session.resolved,
        warnings=session.warnings,
        errors=session.errors,
        config_digest_sha256=digest,
        inputs=list(session.inputs_meta.values()),
    )
    if run_conflict_rules:
        extra_warns, _ = evaluate_stage_conflicts(
            stage_res, base_dir=root_dir, mesa_dir=m_dir
        )
        stage_res.warnings.extend(extra_warns)

    return ResolutionResult(
        root=rel_entry,
        stages=[stage_res],
        resolved=session.resolved,
        warnings=list(stage_res.warnings),
        errors=list(session.errors),
        include_graph=session.include_graph,
        config_digest_sha256=digest,
        inputs=list(session.inputs_meta.values()),
        policy_mode=policy_mode,
        acknowledged=acknowledged_ids,
        policy_source=policy_src,
    )


def _eval_shell_cond(cond: str, skip_optional: bool) -> bool:
    """Evaluate common MESA ``rn`` ``MESA_SKIP_OPTIONAL`` conditionals."""
    norm = " ".join(cond.replace('"', "").replace("'", "").split())
    if "MESA_SKIP_OPTIONAL" in norm:
        if "!" in norm or "-z " in norm:
            return not skip_optional
        return skip_optional
    if "MESA_RUN_OPTIONAL" in norm:
        if "!" in norm or "-z " in norm:
            return skip_optional
        return not skip_optional
    return True


def _resolve_multi_stars_stages(
    case_dir: Path,
    *,
    script_file: str,
    script_line: int,
) -> list[StageSpec]:
    """Mirror MESA ``inlist_multi_stars_job`` discovery (e.g. twin_studies)."""
    multi_path = case_dir / "inlist_multi_stars_job"
    if not multi_path.is_file():
        return []
    blocks = parse_fortran_namelist(
        multi_path.read_text(encoding="utf-8", errors="replace"),
        file_label="inlist_multi_stars_job",
    )
    num_stars = 0
    fnames: dict[str, str] = {}
    for blk in blocks:
        if blk.namelist != "multi_stars_job":
            continue
        for item in blk.assignments:
            if item.key == "num_stars" and isinstance(item.value, int):
                num_stars = item.value
            elif item.key in ("inlist_names", "inlist_fname") and isinstance(
                item.value, str
            ):
                slot = item.subscript or "1"
                fnames[slot] = item.value
    if num_stars <= 0:
        num_stars = len(fnames)
    out: list[StageSpec] = []
    for idx in range(1, num_stars + 1):
        inl = fnames.get(str(idx))
        if inl:
            out.append(
                StageSpec(
                    stage_id=f"stage_{idx}",
                    op="do_one",
                    inlist=inl,
                    output_mod="",
                    logs_dir="",
                    script_file=script_file,
                    script_line=script_line,
                )
            )
    return out


def parse_rn_stages(
    case_dir: Path | str,
    *,
    skip_optional: bool = True,
) -> list[StageSpec]:
    """Discover ordered stages and ``cp`` operations from a MESA ``rn`` script.

    Matches MESA's ``test_suite_helpers`` ``do_one``, ``cp``, and conditional
    ``MESA_SKIP_OPTIONAL`` / ``MESA_RUN_OPTIONAL`` branching behavior.

    Args:
        case_dir: Path to MESA run or test suite directory.
        skip_optional: Whether ``MESA_SKIP_OPTIONAL`` branches are skipped.

    Returns:
        Ordered list of ``StageSpec`` entries.
    """
    cdir = Path(case_dir)
    rn_path = cdir / "rn"
    if not rn_path.is_file():
        if (cdir / "inlist").is_file():
            return [StageSpec("stage_1", "inlist", "inlist")]
        return []

    raw_lines = rn_path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines()
    cond_stack: list[tuple[bool, bool, bool]] = []  # (parent_on, taken, is_opt)
    skipped_opt_cps: list[dict[str, str]] = []
    block_stage_indices: list[list[int]] = []
    active_flags: list[bool] = [True]
    raw_ops: list[StageSpec] = []
    effective_skip = skip_optional
    stage_idx = 0

    for lineno, raw_line in enumerate(raw_lines, 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Handle inline assignment overriding MESA_SKIP_OPTIONAL in script.
        if active_flags[-1] and re.match(
            r"^(?:export\s+)?MESA_SKIP_OPTIONAL=", stripped
        ):
            val = stripped.split("=", 1)[1].strip().strip("\"'")
            effective_skip = bool(val)
            continue
        if active_flags[-1] and re.match(
            r"^(?:export\s+)?MESA_RUN_OPTIONAL=", stripped
        ):
            val = stripped.split("=", 1)[1].strip().strip("\"'")
            effective_skip = not bool(val)
            continue

        if stripped.startswith("if "):
            parent_on = active_flags[-1]
            cond_expr = stripped[3:].rstrip(";").strip()
            if cond_expr.endswith(" then"):
                cond_expr = cond_expr[:-5].strip()
            cond_val = _eval_shell_cond(cond_expr, effective_skip)
            is_opt = _eval_shell_cond(cond_expr, True) != _eval_shell_cond(
                cond_expr, False
            )
            take = parent_on and cond_val
            cond_stack.append((parent_on, take, is_opt))
            skipped_opt_cps.append({})
            block_stage_indices.append([])
            active_flags.append(take)
            continue
        if stripped.startswith("elif "):
            if cond_stack:
                parent_on, taken, is_opt = cond_stack.pop()
                cond_expr = stripped[5:].rstrip(";").strip()
                if cond_expr.endswith(" then"):
                    cond_expr = cond_expr[:-5].strip()
                cond_val = _eval_shell_cond(cond_expr, effective_skip)
                is_opt = is_opt or (
                    _eval_shell_cond(cond_expr, True)
                    != _eval_shell_cond(cond_expr, False)
                )
                take = parent_on and (not taken) and cond_val
                cond_stack.append((parent_on, taken or take, is_opt))
                active_flags[-1] = take
            continue
        if stripped == "else" or stripped.startswith("else "):
            if cond_stack:
                parent_on, taken, _is_opt = cond_stack[-1]
                active_flags[-1] = parent_on and (not taken)
            continue
        if stripped == "fi" or stripped.startswith("fi "):
            if cond_stack:
                _parent_on, _taken, is_opt = cond_stack.pop()
                fb_cps = skipped_opt_cps.pop()
                st_idxs = block_stage_indices.pop()
                active_flags.pop()
                if is_opt and not effective_skip and fb_cps:
                    for op_i in st_idxs:
                        spec = raw_ops[op_i]
                        fb = fb_cps.get(spec.output_mod)
                        if fb:
                            raw_ops[op_i] = replace(spec, fallback_model=fb)
            continue

        if not active_flags[-1]:
            if (
                cond_stack
                and cond_stack[-1][0]
                and cond_stack[-1][2]
                and not effective_skip
            ):
                try:
                    skip_parts = shlex.split(stripped, comments=True)
                except ValueError:
                    skip_parts = stripped.split()
                if len(skip_parts) >= 3 and skip_parts[0] == "cp":
                    skipped_opt_cps[-1][skip_parts[2]] = skip_parts[1]
            continue

        try:
            parts = shlex.split(stripped, comments=True)
        except ValueError:
            parts = stripped.split()
        if not parts:
            continue

        cmd = parts[0]
        if cmd == "do_one":
            inl = parts[1] if len(parts) > 1 else "inlist"
            out_mod = parts[2] if len(parts) > 2 else ""
            logs = parts[3] if len(parts) > 3 else ""
            if len(parts) == 1 and (cdir / "inlist_multi_stars_job").is_file():
                multi = _resolve_multi_stars_stages(
                    cdir, script_file="rn", script_line=lineno
                )
                if multi:
                    raw_ops.extend(multi)
                    continue
            stage_idx += 1
            raw_ops.append(
                StageSpec(
                    stage_id=f"stage_{stage_idx}",
                    op="do_one",
                    inlist=inl,
                    output_mod=out_mod,
                    logs_dir=logs,
                    optional=bool(cond_stack),
                    script_file="rn",
                    script_line=lineno,
                )
            )
            for idxs in block_stage_indices:
                idxs.append(len(raw_ops) - 1)
        elif cmd == "do_one_binary":
            inl = parts[1] if len(parts) > 1 else "inlist"
            stage_idx += 1
            raw_ops.append(
                StageSpec(
                    stage_id=f"stage_{stage_idx}",
                    op="do_one_binary",
                    inlist=inl,
                    optional=bool(cond_stack),
                    script_file="rn",
                    script_line=lineno,
                )
            )
            for idxs in block_stage_indices:
                idxs.append(len(raw_ops) - 1)
        elif cmd == "cp" and len(parts) >= 3:
            raw_ops.append(
                StageSpec(
                    stage_id=f"cp_{lineno}",
                    op="cp",
                    inlist="",
                    cp_src=parts[1],
                    cp_dst=parts[2],
                    optional=bool(cond_stack),
                    script_file="rn",
                    script_line=lineno,
                )
            )
        elif cmd in ("./star", "./binary", "./rn1"):
            if (cdir / "inlist").is_file():
                stage_idx += 1
                raw_ops.append(
                    StageSpec(
                        stage_id=f"stage_{stage_idx}",
                        op=cmd,
                        inlist="inlist",
                        optional=bool(cond_stack),
                        script_file="rn",
                        script_line=lineno,
                    )
                )

    return raw_ops


def discover_restart_info(case_dir: Path | str) -> dict[str, Any]:
    """Inspect a MESA ``re`` restart script for photo checkpoint semantics."""
    cdir = Path(case_dir)
    re_path = cdir / "re"
    if not re_path.is_file():
        return {"has_re": False}
    text = re_path.read_text(encoding="utf-8", errors="replace")
    is_binary = "b_$photo" in text or "1_$photo" in text
    photo_dir = "photos"
    m = re.search(r"photo_directory=([^\s]+)", text)
    if m:
        photo_dir = m.group(1).strip("\"'")
    has_photos_on_disk = (cdir / photo_dir).is_dir() and any(
        (cdir / photo_dir).iterdir()
    )
    return {
        "has_re": True,
        "photo_directory": photo_dir,
        "is_binary_photo": is_binary,
        "has_restart_photo": (cdir / "restart_photo").is_file(),
        "has_photos_on_disk": has_photos_on_disk,
    }


def _emit_stage_warnings(
    *,
    prev_stage: StageResolution,
    next_stage: StageResolution,
    copied_mods: Mapping[str, str],
    case_dir: Path,
) -> list[ConflictWarning]:
    """Compute ``CFG-STAGE-001`` and ``CFG-STAGE-002`` transitions."""
    warnings: list[ConflictWarning] = []
    s_from = prev_stage.stage_id
    s_to = next_stage.stage_id

    # CFG-STAGE-001: Compare every key touched by either stage's inlists.
    all_keys = sorted(
        set(prev_stage.resolved.keys()) | set(next_stage.resolved.keys())
    )
    for pair in all_keys:
        sec, key = pair
        e_prev = prev_stage.resolved.get(pair)
        e_next = next_stage.resolved.get(pair)
        if _parse_include_directive(sec, key, "1") is not None:
            continue
        prev_touched = e_prev is not None and not e_prev.is_default_only
        next_touched = e_next is not None and not e_next.is_default_only
        if not (prev_touched or next_touched):
            continue

        old_val = e_prev.effective_value if e_prev is not None else None
        new_val = e_next.effective_value if e_next is not None else None
        if old_val == new_val:
            continue

        old_src = (
            e_prev.history[-1].source
            if e_prev is not None and e_prev.history
            else SourceLocation(prev_stage.entry_inlist, None, sec)
        )
        new_src = (
            e_next.history[-1].source
            if e_next is not None and e_next.history
            else SourceLocation(next_stage.entry_inlist, None, sec)
        )
        subject = f"{s_from}+{s_to}:{sec}.{key}"
        warnings.append(
            ConflictWarning(
                warning_id=f"CFG-STAGE-001:{subject}",
                rule="CFG-STAGE-001",
                subject=subject,
                warning_class="stage",
                severity="warn",
                stage_id=s_to,
                message=(
                    f"Control {sec}.{key} changes from {s_from} "
                    f"({old_val!r}) to {s_to} ({new_val!r})"
                ),
                sources=(old_src, new_src),
                details={
                    "effective_value": new_val,
                    "stage_from": s_from,
                    "stage_to": s_to,
                    "key": f"{sec}.{key}",
                    "old_value": old_val,
                    "new_value": new_val,
                    "upstream_ref": "star/private/ctrls_io.f90:677,1505",
                },
            )
        )

    # CFG-STAGE-002: Stage state handoff ambiguity checks.
    prev_save_flag = bool(
        prev_stage.get("star_job", "save_model_when_terminate", False)
    )
    prev_save_file = prev_stage.get("star_job", "save_model_filename", "")
    prev_expected = (
        str(prev_save_file)
        if prev_save_flag and isinstance(prev_save_file, str) and prev_save_file
        else prev_stage.spec.output_mod
    )
    # Propagate expected model if an intermediate `cp prev_expected dst` ran.
    expected_after_cp = copied_mods.get(prev_expected, prev_expected)

    next_load_flag = bool(next_stage.get("star_job", "load_saved_model", False))
    next_load_file = str(
        next_stage.get("star_job", "load_model_filename", "") or ""
    )
    next_fresh_flag = bool(
        next_stage.get("star_job", "create_pre_main_sequence_model", False)
        or next_stage.get("star_job", "create_initial_model", False)
        or next_stage.get("star_job", "create_rsp_model", False)
    )

    if prev_expected and next_fresh_flag:
        src_p = SourceLocation(prev_stage.entry_inlist, None, "star_job")
        src_n = SourceLocation(next_stage.entry_inlist, None, "star_job")
        subject = f"{s_from}+{s_to}:fresh_model_reset"
        warnings.append(
            ConflictWarning(
                warning_id=f"CFG-STAGE-002:{subject}",
                rule="CFG-STAGE-002",
                subject=subject,
                warning_class="stage",
                severity="warn",
                stage_id=s_to,
                message=(
                    f"Stage {s_to} creates a fresh model instead of loading "
                    f"{s_from} output '{prev_expected}'"
                ),
                sources=(src_p, src_n),
                details={
                    "stage_from": s_from,
                    "stage_to": s_to,
                    "model_handoff_kind": "fresh_model_reset",
                    "expected_path": prev_expected,
                    "actual_path": next_load_file or "(fresh)",
                },
            )
        )
    elif next_load_flag:
        produced_targets = {prev_expected, expected_after_cp} | set(
            copied_mods.keys()
        )
        produced_targets.discard("")
        if (
            prev_expected
            and next_load_file
            and next_load_file not in produced_targets
        ):
            src_p = SourceLocation(prev_stage.entry_inlist, None, "star_job")
            src_n = SourceLocation(next_stage.entry_inlist, None, "star_job")
            subject = f"{s_from}+{s_to}:model_path_mismatch"
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-STAGE-002:{subject}",
                    rule="CFG-STAGE-002",
                    subject=subject,
                    warning_class="stage",
                    severity="warn",
                    stage_id=s_to,
                    message=(
                        f"Stage {s_to} loads '{next_load_file}' which differs "
                        f"from {s_from} output '{prev_expected}'"
                    ),
                    sources=(src_p, src_n),
                    details={
                        "effective_value": next_load_file,
                        "stage_from": s_from,
                        "stage_to": s_to,
                        "model_handoff_kind": "model_path_mismatch",
                        "expected_path": prev_expected,
                        "actual_path": next_load_file,
                        "upstream_ref": (
                            "star/job/run_star_support.f90:1629; "
                            "star/defaults/star_job.defaults:260,359"
                        ),
                    },
                )
            )
        elif (
            not prev_expected
            and not prev_save_flag
            and next_load_file
            and next_load_file not in copied_mods
            and not (case_dir / next_load_file).is_file()
        ):
            src_p = SourceLocation(prev_stage.entry_inlist, None, "star_job")
            src_n = SourceLocation(next_stage.entry_inlist, None, "star_job")
            subject = f"{s_from}+{s_to}:unsaved_prior_stage"
            warnings.append(
                ConflictWarning(
                    warning_id=f"CFG-STAGE-002:{subject}",
                    rule="CFG-STAGE-002",
                    subject=subject,
                    warning_class="stage",
                    severity="warn",
                    stage_id=s_to,
                    message=(
                        f"Stage {s_to} sets load_saved_model=.true. "
                        f"('{next_load_file}') but {s_from} does not save "
                        "a model"
                    ),
                    sources=(src_p, src_n),
                    details={
                        "stage_from": s_from,
                        "stage_to": s_to,
                        "model_handoff_kind": "unsaved_prior_stage",
                        "expected_path": "",
                        "actual_path": next_load_file,
                    },
                )
            )

    # Check photo checkpoint / restart boundary ambiguity across stages.
    photo_cp = any(
        "photo" in src or "restart_photo" in dst
        for dst, src in copied_mods.items()
    )
    if photo_cp:
        src_p = SourceLocation(prev_stage.entry_inlist, None, "star_job")
        src_n = SourceLocation(next_stage.entry_inlist, None, "star_job")
        subject = f"{s_from}+{s_to}:photo_boundary"
        warnings.append(
            ConflictWarning(
                warning_id=f"CFG-STAGE-002:{subject}",
                rule="CFG-STAGE-002",
                subject=subject,
                warning_class="stage",
                severity="warn",
                stage_id=s_to,
                message=(
                    f"Photo restart/checkpoint copy between {s_from} and "
                    f"{s_to} may silently restore or reset controls"
                ),
                sources=(src_p, src_n),
                details={
                    "stage_from": s_from,
                    "stage_to": s_to,
                    "model_handoff_kind": "photo_boundary",
                },
            )
        )

    return warnings


def resolve_case(
    case_dir: Path | str,
    *,
    mesa_dir: Path | str | None = None,
    defaults_overrides: Mapping[str, str] | None = None,
    overrides: Sequence[RawOverride | str] | Mapping[str, Any] | None = None,
    override_actor: str = "cli:--override",
    skip_optional: bool = True,
    strict_unknown_controls: bool = False,
    strict_missing_includes: bool = False,
    validate_registry: bool = True,
    run_conflict_rules: bool = True,
) -> ResolutionResult:
    """Resolve all ``rn`` stages and ``re`` restart context for a MESA case.

    Args:
        case_dir: Directory containing ``rn`` (and/or ``inlist``).
        mesa_dir: Optional MESA installation root for ``.defaults`` baselines.
        defaults_overrides: Optional inline ``.defaults`` text by namelist.
        overrides: Optional explicit CLI/API override layer (``CFG-OVR-004``).
        override_actor: Actor label recorded on explicit overrides.
        skip_optional: Follow MESA ``MESA_SKIP_OPTIONAL`` branches in ``rn``.
        strict_unknown_controls: Raise on unknown controls.
        strict_missing_includes: Raise on missing active include targets.
        validate_registry: Consult V2-M1 migration map registry when available.
        run_conflict_rules: Evaluate Class 2 & Class 3 conflict rules cleanly.

    Returns:
        Multi-stage ``ResolutionResult`` combining per-stage resolved values
        and cross-stage ``CFG-STAGE-*`` warnings.
    """
    from spyres.migrate.conflict_rules import (
        ModModelHeader,
        evaluate_stage_conflicts,
        load_spyres_config,
        parse_mod_header,
    )

    cdir = Path(case_dir).resolve()
    if not cdir.is_dir():
        raise InlistResolutionError(f"Case directory not found: {cdir}")

    m_dir = discover_mesa_dir(mesa_dir)
    defaults_bundle = load_mesa_defaults_bundle(
        m_dir, defaults_overrides=defaults_overrides
    )

    ops = parse_rn_stages(cdir, skip_optional=skip_optional)
    restart_info = discover_restart_info(cdir)
    stages: list[StageResolution] = []
    all_warnings: list[ConflictWarning] = []
    all_errors: list[dict[str, Any]] = []
    merged_graph: dict[str, list[str]] = {}
    all_inputs: list[dict[str, Any]] = []

    pending_cps: dict[str, str] = {}
    prior_mods: dict[str, ModModelHeader] = {}

    spyres_cfg = load_spyres_config(cdir / "spyres.toml", base_dir=cdir)
    policy_mode = spyres_cfg.policy_mode if spyres_cfg is not None else "warn"
    acknowledged_ids = spyres_cfg.acknowledge if spyres_cfg is not None else ()
    policy_src = (
        SourceLocation(
            file=spyres_cfg.rel_path,
            line=spyres_cfg.acknowledge_line,
            namelist="policy",
        )
        if spyres_cfg is not None
        else None
    )

    # A multi_stars_job directory (e.g. twin_studies) executes all listed star
    # inlists concurrently as one multi_stars run, not separate stages
    # (star/job/multi_stars_extras.inc:35-61).
    if (cdir / "inlist_multi_stars_job").is_file() and ops:
        multi_spec = StageSpec(
            stage_id="stage_1",
            op="multi_stars",
            inlist="inlist_multi_stars_job",
            script_file=ops[0].script_file,
            script_line=ops[0].script_line,
        )
        multi_components: dict[str, StageResolution] = {}
        multi_warnings: list[ConflictWarning] = []
        multi_errors: list[dict[str, Any]] = []
        multi_inputs: list[dict[str, Any]] = []
        multi_graph: dict[str, list[str]] = {}
        for idx, spec in enumerate(ops, start=1):
            if spec.op == "cp":
                continue
            comp_path = cdir / spec.inlist
            if not comp_path.is_file():
                multi_errors.append(
                    {
                        "id": f"CFG-STAGE-ERR:stage_1:star_{idx}",
                        "severity": "error",
                        "stage": "stage_1",
                        "message": (
                            f"Missing multi_stars inlist '{spec.inlist}'"
                        ),
                    }
                )
                continue
            comp_res = resolve_inlist(
                comp_path,
                mesa_dir=m_dir,
                defaults_bundle=defaults_bundle,
                overrides=overrides,
                override_actor=override_actor,
                stage_id=f"stage_1:star_{idx}",
                base_dir=cdir,
                strict_unknown_controls=strict_unknown_controls,
                strict_missing_includes=strict_missing_includes,
                validate_registry=validate_registry,
                run_conflict_rules=run_conflict_rules,
            )
            multi_components[f"star_{idx}"] = comp_res.stages[0]
            multi_warnings.extend(comp_res.warnings)
            multi_errors.extend(comp_res.errors)
            multi_inputs.extend(comp_res.inputs)
            for src_k, dsts in comp_res.include_graph.items():
                multi_graph.setdefault(src_k, [])
                for d in dsts:
                    if d not in multi_graph[src_k]:
                        multi_graph[src_k].append(d)
        digest_h = hashlib.sha256()
        for ckey, cst in sorted(multi_components.items()):
            digest_h.update(f"{ckey}:{cst.config_digest_sha256}\n".encode())
        primary_comp = multi_components.get("star_1")
        stages.append(
            StageResolution(
                stage_id="stage_1",
                spec=multi_spec,
                entry_inlist="inlist_multi_stars_job",
                include_graph=multi_graph,
                resolved=primary_comp.resolved if primary_comp else {},
                warnings=multi_warnings,
                errors=multi_errors,
                config_digest_sha256=digest_h.hexdigest(),
                inputs=multi_inputs,
                components=multi_components,
            )
        )
        all_warnings.extend(multi_warnings)
        all_errors.extend(multi_errors)
        all_inputs.extend(multi_inputs)
        merged_graph = multi_graph
        ops = []

    for spec in ops:
        if spec.op == "cp":
            pending_cps[spec.cp_dst] = spec.cp_src
            if spec.cp_src in prior_mods:
                prior_mods[spec.cp_dst] = prior_mods[spec.cp_src]
            else:
                cp_src_path = Path(spec.cp_src)
                if not cp_src_path.is_absolute():
                    cp_src_path = cdir / spec.cp_src
                parsed_cp = parse_mod_header(cp_src_path, base_dir=cdir)
                if parsed_cp is not None:
                    prior_mods[spec.cp_dst] = parsed_cp
            continue

        entry_path = cdir / spec.inlist
        if not entry_path.is_file():
            all_errors.append(
                {
                    "id": f"CFG-STAGE-ERR:{spec.stage_id}",
                    "severity": "error",
                    "stage": spec.stage_id,
                    "message": f"Missing stage inlist '{spec.inlist}'",
                }
            )
            continue

        res = resolve_inlist(
            entry_path,
            mesa_dir=m_dir,
            defaults_bundle=defaults_bundle,
            overrides=overrides,
            override_actor=override_actor,
            stage_id=spec.stage_id,
            base_dir=cdir,
            strict_unknown_controls=strict_unknown_controls,
            strict_missing_includes=strict_missing_includes,
            validate_registry=validate_registry,
            run_conflict_rules=False,
            apply_workspace_config=True,
        )
        st = res.stages[0]
        # Attach actual rn stage spec (including output_mod and logs_dir).
        st = StageResolution(
            stage_id=spec.stage_id,
            spec=spec,
            entry_inlist=st.entry_inlist,
            include_graph=st.include_graph,
            resolved=st.resolved,
            warnings=st.warnings,
            errors=st.errors,
            config_digest_sha256=st.config_digest_sha256,
            inputs=st.inputs,
        )

        # Also resolve astero companion inlist if applicable and distinct.
        astero_inl = cdir / "inlist_astero_search_controls"
        if (
            astero_inl.is_file()
            and entry_path.resolve() != astero_inl.resolve()
            and astero_inl.name not in st.include_graph.get(st.entry_inlist, [])
        ):
            ast_res = resolve_inlist(
                astero_inl,
                mesa_dir=m_dir,
                defaults_bundle=defaults_bundle,
                overrides=overrides,
                override_actor=override_actor,
                stage_id=spec.stage_id,
                base_dir=cdir,
                sections=("astero_search_controls", "astero_pgstar_controls"),
                strict_unknown_controls=strict_unknown_controls,
                strict_missing_includes=strict_missing_includes,
                validate_registry=validate_registry,
                run_conflict_rules=False,
                apply_workspace_config=False,
            )
            st.resolved.update(ast_res.resolved)
            st.warnings.extend(ast_res.warnings)
            st.errors.extend(ast_res.errors)
            for k_g, vals_g in ast_res.include_graph.items():
                st.include_graph.setdefault(k_g, []).extend(
                    v for v in vals_g if v not in st.include_graph.get(k_g, [])
                )
            st.inputs.extend(ast_res.inputs)
            st.config_digest_sha256 = _compute_digest(st.resolved)

        # Resolve binary component star inlists (inlist_names(1..2)) cleanly.
        bin_names = st.resolved.get(("binary_job", "inlist_names"))
        if bin_names is not None and any(
            sec in ("binary_job", "binary_controls")
            for sec, _ in st.resolved
            if not st.resolved[(sec, _)].is_default_only
        ):
            for slot in sorted(bin_names.element_values):
                fname = bin_names.element_values[slot]
                if not isinstance(fname, str) or not fname:
                    continue
                comp_path = cdir / fname
                if (
                    comp_path.is_file()
                    and comp_path.resolve() != entry_path.resolve()
                ):
                    comp_res = resolve_inlist(
                        comp_path,
                        mesa_dir=m_dir,
                        defaults_bundle=defaults_bundle,
                        overrides=overrides,
                        override_actor=override_actor,
                        stage_id=f"{spec.stage_id}:star_{slot}",
                        base_dir=cdir,
                        strict_unknown_controls=strict_unknown_controls,
                        strict_missing_includes=strict_missing_includes,
                        validate_registry=validate_registry,
                        run_conflict_rules=False,
                        apply_workspace_config=False,
                    )
                    st.components[f"star_{slot}"] = comp_res.stages[0]
                    st.warnings.extend(comp_res.warnings)
                    st.errors.extend(comp_res.errors)

        if stages:
            stage_warns = _emit_stage_warnings(
                prev_stage=stages[-1],
                next_stage=st,
                copied_mods=pending_cps,
                case_dir=cdir,
            )
            st.warnings.extend(stage_warns)

        if run_conflict_rules:
            rule_warns, produced = evaluate_stage_conflicts(
                st,
                base_dir=cdir,
                mesa_dir=m_dir,
                prior_mods=prior_mods,
            )
            st.warnings.extend(rule_warns)
            if produced is not None:
                prior_mods[produced.rel_path] = produced
                if spec.output_mod:
                    prior_mods[spec.output_mod] = produced

        pending_cps = {}
        stages.append(st)
        all_warnings.extend(st.warnings)
        all_errors.extend(st.errors)
        all_inputs.extend(st.inputs)
        for src_k, dsts in st.include_graph.items():
            merged_graph.setdefault(src_k, [])
            for d in dsts:
                if d not in merged_graph[src_k]:
                    merged_graph[src_k].append(d)

    # Check single-stage restart ambiguity if restart_photo exists on disk.
    if (
        len(stages) == 1
        and restart_info.get("has_restart_photo")
        and bool(stages[0].get("star_job", "load_saved_model", False))
    ):
        st0 = stages[0]
        w_photo = ConflictWarning(
            warning_id=f"CFG-STAGE-002:{st0.stage_id}:photo_restart_present",
            rule="CFG-STAGE-002",
            subject=f"{st0.stage_id}:photo_restart_present",
            warning_class="stage",
            severity="warn",
            stage_id=st0.stage_id,
            message=(
                "restart_photo exists alongside load_saved_model=.true.; "
                "photo restart vs saved .mod state may conflict"
            ),
            sources=(SourceLocation(st0.entry_inlist, None, "star_job"),),
            details={"model_handoff_kind": "photo_boundary"},
        )
        st0.warnings.append(w_photo)
        all_warnings.append(w_photo)

    if stages:
        primary = stages[-1]
        digest_h = hashlib.sha256()
        for st in stages:
            digest_h.update(
                f"{st.stage_id}:{st.config_digest_sha256}\n".encode()
            )
        overall_digest = digest_h.hexdigest()
        resolved_map = primary.resolved
    else:
        overall_digest = hashlib.sha256(b"").hexdigest()
        resolved_map = {}

    return ResolutionResult(
        root=_display_relpath(cdir / "rn", cdir)
        if (cdir / "rn").is_file()
        else _display_relpath(cdir, cdir.parent),
        stages=stages,
        resolved=resolved_map,
        warnings=all_warnings,
        errors=all_errors,
        include_graph=merged_graph,
        config_digest_sha256=overall_digest,
        inputs=all_inputs,
        restart_info=restart_info,
        policy_mode=policy_mode,
        acknowledged=acknowledged_ids,
        policy_source=policy_src,
    )


def resolve_target(
    target: Path | str,
    *,
    mesa_dir: Path | str | None = None,
    overrides: Sequence[RawOverride | str] | Mapping[str, Any] | None = None,
    skip_optional: bool = True,
    strict_unknown_controls: bool = False,
    strict_missing_includes: bool = False,
    run_conflict_rules: bool = True,
) -> ResolutionResult:
    """Resolve either an entry inlist file or a MESA case directory."""
    path = Path(target)
    if path.is_dir():
        return resolve_case(
            path,
            mesa_dir=mesa_dir,
            overrides=overrides,
            skip_optional=skip_optional,
            strict_unknown_controls=strict_unknown_controls,
            strict_missing_includes=strict_missing_includes,
            run_conflict_rules=run_conflict_rules,
        )
    return resolve_inlist(
        path,
        mesa_dir=mesa_dir,
        overrides=overrides,
        strict_unknown_controls=strict_unknown_controls,
        strict_missing_includes=strict_missing_includes,
        run_conflict_rules=run_conflict_rules,
    )


def iter_case_manifest_dirs(
    repo_root: Path,
    mesa_dir: Path | str,
) -> Iterable[tuple[str, str, Path]]:
    """Yield ``(suite, case_name, case_dir)`` from ``case_manifest.toml``."""
    import tomllib

    manifest_path = (
        repo_root / "benchmarks" / "history_harness" / "case_manifest.toml"
    )
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(mesa_dir)
    for row in data.get("cases", []):
        suite = str(row["suite"])
        case = str(row["case"])
        yield (suite, case, root / suite / "test_suite" / case)
