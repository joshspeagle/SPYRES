# SPDX-License-Identifier: GPL-3.0-or-later
"""Experiment ledger ``spyres-exp-ledger/1`` (``#2212``).

Python writer and reader for the ledger of the ``v0.3.0`` lab. The schema
is documented in ``docs/design/experiment-ledger-v1.md``; the Rust writer
in the ``spyres-next-lab`` crate emits byte-identical rows, and both sides
apply the same validity rules.

A ledger is a JSONL file with one canonical JSON object per line, of three
kinds: ``registration`` (an experiment's hypothesis, arms, metrics and kill
criterion, hashed with SHA-256 before any run), ``run_started`` and
``run_finished``. A run counts only if its registration appears earlier in
the file, is stamped no later than the run start, and has the hash the run
names. :func:`summarize` reports runs started against runs finished, so runs
that never logged a result stay visible.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import os
import pathlib
import re
import subprocess
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import spyres

SCHEMA = "spyres-exp-ledger/1"
"""Schema identifier written in every row."""

DEFAULT_LEDGER = "spyres-exp-ledger.jsonl"
"""Ledger file used when neither a path nor :data:`LEDGER_ENV` is given."""

LEDGER_ENV = "SPYRES_LAB_LEDGER"
"""Environment variable naming the ledger file."""

EXIT_STATUSES = ("ok", "failed", "timeout", "killed")
"""Allowed values of ``exit_status`` in ``run_finished`` rows."""

MAX_DEPTH = 64
"""Deepest array or object nesting accepted in a row."""

_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1

_HASHED_KEYS = (
    "arms",
    "author",
    "experiment",
    "hypothesis",
    "kill_criterion",
    "metrics",
    "registered_at",
    "schema",
)
_REGISTRATION_KEYS = frozenset((*_HASHED_KEYS, "hash", "kind", "writer"))
_REQUEST_KEYS = frozenset(_HASHED_KEYS) - {"registered_at", "schema"}
_STARTED_KEYS = frozenset(
    (
        "arm",
        "experiment",
        "git_commit",
        "kind",
        "recipe",
        "registration_hash",
        "run",
        "schema",
        "started_at",
        "writer",
    )
)
_FINISHED_KEYS = frozenset(
    (
        "arm",
        "cost",
        "exit_status",
        "experiment",
        "finished_at",
        "kind",
        "metrics",
        "registration_hash",
        "run",
        "schema",
        "writer",
    )
)
_NAMED_KEYS = frozenset(("description", "name"))
_TIMESTAMP_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z", re.ASCII
)
_HASH_RE = re.compile(r"[0-9a-f]{64}")
_RUN_COUNTER = itertools.count()


class LedgerError(ValueError):
    """A ledger row or request breaks the schema."""


def writer_tag() -> str:
    """Return the writer tag recorded in rows written by this module.

    Returns:
        ``"spyres.lab.ledger <version>"``.
    """
    return f"spyres.lab.ledger {spyres.__version__}"


def resolve_path(path: str | os.PathLike[str] | None = None) -> pathlib.Path:
    """Resolve the ledger path.

    Args:
        path: Explicit path, if any.

    Returns:
        ``path`` if given, else ``$SPYRES_LAB_LEDGER``, else
        :data:`DEFAULT_LEDGER` in the current directory.
    """
    if path is not None:
        return pathlib.Path(path)
    env = os.environ.get(LEDGER_ENV)
    return pathlib.Path(env) if env else pathlib.Path(DEFAULT_LEDGER)


# ---------------------------------------------------------------- JSON ----


def _check_value(value: Any, depth: int = 0) -> None:
    """Reject values outside the canonical subset shared with Rust."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int):
        if not _I64_MIN <= value <= _I64_MAX:
            raise LedgerError(f"integer outside i64: {value}")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise LedgerError(f"non-finite float {value}")
    elif isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise LedgerError("lone surrogate in string") from exc
    elif isinstance(value, list | tuple):
        if depth + 1 > MAX_DEPTH:
            raise LedgerError("nesting too deep")
        for item in value:
            _check_value(item, depth + 1)
    elif isinstance(value, dict):
        if depth + 1 > MAX_DEPTH:
            raise LedgerError("nesting too deep")
        for key, item in value.items():
            if not isinstance(key, str):
                raise LedgerError(f"object key {key!r} is not a string")
            _check_value(key, depth)
            _check_value(item, depth + 1)
    else:
        raise LedgerError(f"value of type {type(value).__name__} is not JSON")


def canonical_json(value: Any) -> str:
    """Return the canonical JSON text of ``value``.

    Keys sorted by code point, no whitespace, UTF-8 text with only ``"``,
    ``\\`` and control characters escaped, floats as ``repr`` writes them.

    Args:
        value: A JSON-compatible value (no NaN or infinity, integers within
            ``i64``).

    Returns:
        The canonical text, without a trailing newline.

    Raises:
        LedgerError: If ``value`` is outside the canonical subset.
    """
    _check_value(value)
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise LedgerError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _no_constant(name: str) -> Any:
    raise LedgerError(f"invalid literal {name}")


def loads(text: str) -> Any:
    """Parse JSON text with the rules of the Rust reader.

    Args:
        text: One JSON document.

    Returns:
        The parsed value.

    Raises:
        LedgerError: For malformed JSON, duplicate keys, ``NaN`` or
            infinity, float overflow, integers outside ``i64``, lone
            surrogates, or nesting deeper than :data:`MAX_DEPTH`.
    """
    try:
        value = json.loads(
            text,
            object_pairs_hook=_unique_pairs,
            parse_constant=_no_constant,
        )
    except json.JSONDecodeError as exc:
        raise LedgerError(str(exc)) from exc
    except RecursionError as exc:
        raise LedgerError("nesting too deep") from exc
    _check_value(value)
    return value


# ---------------------------------------------------------------- time ----


def utc_now() -> str:
    """Return the current UTC time as ``YYYY-MM-DDTHH:MM:SS.ffffffZ``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def is_timestamp(value: object) -> bool:
    """Check the ledger timestamp format.

    Args:
        value: Candidate timestamp.

    Returns:
        True for a string ``YYYY-MM-DDTHH:MM:SS.ffffffZ`` with month 1-12,
        day 1-31, hour below 24, minute and second below 60. Timestamps of
        this fixed width order chronologically as strings.
    """
    if not isinstance(value, str) or not _TIMESTAMP_RE.fullmatch(value):
        return False
    month, day = int(value[5:7]), int(value[8:10])
    hour, minute, sec = int(value[11:13]), int(value[14:16]), int(value[17:19])
    return (
        1 <= month <= 12
        and 1 <= day <= 31
        and hour < 24
        and minute < 60
        and sec < 60
    )


def new_run_id() -> str:
    """Return a fresh run id, ``run-<unix ns, hex>-<pid>-<counter>``."""
    return f"run-{time.time_ns():x}-{os.getpid()}-{next(_RUN_COUNTER)}"


def current_git_commit() -> str | None:
    """Return the ``HEAD`` commit of the current directory's checkout.

    Returns:
        The full commit hash, or None outside a git checkout.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and sha else None


# ---------------------------------------------------------------- rows ----


def _check_keys(row: Mapping[str, Any], expected: frozenset[str]) -> None:
    for key in sorted(expected):
        if key not in row:
            raise LedgerError(f"missing key `{key}`")
    for key in sorted(row):
        if key not in expected:
            raise LedgerError(f"unknown key `{key}`")


def _get_str(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str):
        raise LedgerError(f"`{key}` is missing or not a string")
    return value


def _get_nonempty(row: Mapping[str, Any], key: str) -> str:
    value = _get_str(row, key)
    if not value:
        raise LedgerError(f"`{key}` is empty")
    return value


def _get_time(row: Mapping[str, Any], key: str) -> str:
    value = _get_str(row, key)
    if not is_timestamp(value):
        raise LedgerError(f"`{key}` is not a ledger timestamp")
    return value


def _get_hash(row: Mapping[str, Any], key: str) -> str:
    value = _get_str(row, key)
    if not _HASH_RE.fullmatch(value):
        raise LedgerError(f"`{key}` is not 64 lowercase hex digits")
    return value


def _get_named_list(row: Mapping[str, Any], key: str) -> list[dict[str, str]]:
    items = row.get(key)
    if not isinstance(items, list):
        raise LedgerError(f"`{key}` is not an array")
    out = []
    for item in items:
        if not isinstance(item, dict):
            raise LedgerError(f"`{key}` entry is not an object")
        try:
            _check_keys(item, _NAMED_KEYS)
        except LedgerError as exc:
            raise LedgerError(f"`{key}` entry: {exc}") from exc
        out.append(
            {
                "name": _get_str(item, "name"),
                "description": _get_str(item, "description"),
            }
        )
    return out


def _check_registration(reg: Mapping[str, Any]) -> None:
    for field in ("experiment", "hypothesis", "kill_criterion", "author"):
        if not reg[field].strip():
            raise LedgerError(f"`{field}` is empty")
    for field in ("arms", "metrics"):
        if not reg[field]:
            raise LedgerError(f"`{field}` is empty")
        seen: set[str] = set()
        for entry in reg[field]:
            name = entry["name"]
            if not name.strip():
                raise LedgerError(f"`{field}` has an empty name")
            if name in seen:
                raise LedgerError(f"`{field}` repeats the name `{name}`")
            seen.add(name)
    if not is_timestamp(reg["registered_at"]):
        raise LedgerError("`registered_at` is not a ledger timestamp")


def _registration_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    reg = {
        "experiment": _get_str(row, "experiment"),
        "hypothesis": _get_str(row, "hypothesis"),
        "arms": _get_named_list(row, "arms"),
        "metrics": _get_named_list(row, "metrics"),
        "kill_criterion": _get_str(row, "kill_criterion"),
        "author": _get_str(row, "author"),
        "registered_at": _get_str(row, "registered_at"),
    }
    _check_registration(reg)
    return reg


def registration_hash(row: Mapping[str, Any]) -> str:
    """Return the SHA-256 hash of a registration's hashed fields.

    Args:
        row: Registration fields or a full registration row; ``hash``,
            ``kind`` and ``writer`` are ignored.

    Returns:
        Lowercase hex digest of the canonical JSON of ``schema``,
        ``experiment``, ``hypothesis``, ``arms``, ``metrics``,
        ``kill_criterion``, ``author`` and ``registered_at`` (``schema`` is
        always :data:`SCHEMA`).
    """
    fields = {key: row[key] for key in _HASHED_KEYS if key != "schema"}
    fields["schema"] = SCHEMA
    return hashlib.sha256(canonical_json(fields).encode("utf-8")).hexdigest()


def make_registration(
    request: Mapping[str, Any],
    *,
    registered_at: str | None = None,
    writer: str | None = None,
) -> dict[str, Any]:
    """Build a registration row from a request.

    Args:
        request: Exactly ``experiment``, ``hypothesis``, ``arms`` and
            ``metrics`` (lists of ``{"name", "description"}`` objects),
            ``kill_criterion`` and ``author``.
        registered_at: Registration time; defaults to now.
        writer: Writer tag; defaults to :func:`writer_tag`.

    Returns:
        The registration row, with its ``hash``.

    Raises:
        LedgerError: For missing, extra or mistyped fields, empty text,
            empty or repeated names.
    """
    _check_keys(request, _REQUEST_KEYS)
    row: dict[str, Any] = dict(request)
    row["registered_at"] = registered_at or utc_now()
    reg = _registration_fields(row)
    return {
        **reg,
        "schema": SCHEMA,
        "kind": "registration",
        "hash": registration_hash(reg),
        "writer": writer or writer_tag(),
    }


def make_run_start(
    experiment: str,
    registration_hash: str,
    arm: str,
    recipe: Any,
    *,
    run: str | None = None,
    started_at: str | None = None,
    git_commit: str | None = None,
    writer: str | None = None,
) -> dict[str, Any]:
    """Build a ``run_started`` row.

    Args:
        experiment: Experiment id.
        registration_hash: Hash of the registration the run runs under.
        arm: Arm name.
        recipe: Recipe or settings of the run (any JSON value).
        run: Run id; defaults to :func:`new_run_id`.
        started_at: Start time; defaults to now.
        git_commit: Commit of the running code; when None,
            :func:`current_git_commit` is recorded.
        writer: Writer tag; defaults to :func:`writer_tag`.

    Returns:
        The row.
    """
    return {
        "schema": SCHEMA,
        "kind": "run_started",
        "experiment": experiment,
        "registration_hash": registration_hash,
        "run": run or new_run_id(),
        "arm": arm,
        "started_at": started_at or utc_now(),
        "git_commit": git_commit or current_git_commit(),
        "recipe": recipe,
        "writer": writer or writer_tag(),
    }


def make_run_end(
    start: Mapping[str, Any],
    exit_status: str,
    metrics: Mapping[str, Any],
    *,
    cost: Mapping[str, int] | None = None,
    finished_at: str | None = None,
    writer: str | None = None,
) -> dict[str, Any]:
    """Build the ``run_finished`` row of a started run.

    Args:
        start: The run's ``run_started`` row.
        exit_status: One of :data:`EXIT_STATUSES`.
        metrics: Values keyed by registered metric name.
        cost: Work counters keyed by counter name (the fields of the Rust
            ``CostCounters``, non-negative integers), or None when not
            measured.
        finished_at: End time; defaults to now.
        writer: Writer tag; defaults to :func:`writer_tag`.

    Returns:
        The row.
    """
    return {
        "schema": SCHEMA,
        "kind": "run_finished",
        "experiment": start["experiment"],
        "registration_hash": start["registration_hash"],
        "run": start["run"],
        "arm": start["arm"],
        "finished_at": finished_at or utc_now(),
        "exit_status": exit_status,
        "cost": None if cost is None else dict(cost),
        "metrics": dict(metrics),
        "writer": writer or writer_tag(),
    }


def _check_cost(cost: Any) -> None:
    if cost is None:
        return
    if not isinstance(cost, dict):
        raise LedgerError("`cost` is neither an object nor null")
    for key in sorted(cost):
        value = cost[key]
        if not key:
            raise LedgerError("`cost` has an empty counter name")
        if type(value) is not int:
            raise LedgerError(f"`cost.{key}` is not an integer")
        if value < 0:
            raise LedgerError(f"`cost.{key}` is negative")


def validate_row(row: Any) -> dict[str, Any]:
    """Check a parsed row against the schema.

    Args:
        row: A parsed JSON value.

    Returns:
        The row, unchanged.

    Raises:
        LedgerError: For a wrong schema, unknown kind, missing or extra
            keys, mistyped fields, or malformed timestamps and hashes.
    """
    if not isinstance(row, dict):
        raise LedgerError("row is not a JSON object")
    _check_value(row)
    if row.get("schema") != SCHEMA:
        raise LedgerError(f"`schema` is not `{SCHEMA}`")
    kind = _get_str(row, "kind")
    if kind == "registration":
        _check_keys(row, _REGISTRATION_KEYS)
        _registration_fields(row)
        _get_hash(row, "hash")
    elif kind == "run_started":
        _check_keys(row, _STARTED_KEYS)
        if row["git_commit"] is not None and not isinstance(
            row["git_commit"], str
        ):
            raise LedgerError("`git_commit` is neither a string nor null")
        _get_str(row, "experiment")
        _get_hash(row, "registration_hash")
        _get_nonempty(row, "run")
        _get_str(row, "arm")
        _get_time(row, "started_at")
    elif kind == "run_finished":
        _check_keys(row, _FINISHED_KEYS)
        status = _get_str(row, "exit_status")
        if status not in EXIT_STATUSES:
            raise LedgerError(f"unknown `exit_status` `{status}`")
        _check_cost(row["cost"])
        if not isinstance(row["metrics"], dict):
            raise LedgerError("`metrics` is not an object")
        _get_str(row, "experiment")
        _get_hash(row, "registration_hash")
        _get_nonempty(row, "run")
        _get_str(row, "arm")
        _get_time(row, "finished_at")
    else:
        raise LedgerError(f"unknown `kind` `{kind}`")
    _get_str(row, "writer")
    return row


def parse_row(line: str) -> dict[str, Any]:
    """Parse and validate one ledger line.

    Args:
        line: One JSONL line.

    Returns:
        The row as a dictionary.

    Raises:
        LedgerError: If the line is not a valid row.
    """
    return validate_row(loads(line))


def parse_lines(text: str) -> list[tuple[int, dict[str, Any] | LedgerError]]:
    """Parse ledger text, skipping blank lines.

    Args:
        text: Whole ledger text.

    Returns:
        ``(line number from 1, row or the error)`` per non-blank line.
    """
    out: list[tuple[int, dict[str, Any] | LedgerError]] = []
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip(" \t\r"):
            continue
        try:
            out.append((number, parse_row(line)))
        except LedgerError as exc:
            out.append((number, exc))
    return out


# ------------------------------------------------------------- summary ----


@dataclasses.dataclass(frozen=True)
class ExperimentSummary:
    """Counts for one experiment.

    Attributes:
        experiment: Experiment id.
        registered: Whether a valid registration exists in the ledger.
        started: Valid runs started.
        finished: Valid runs with a valid result.
        no_result: Valid runs started but with no result.
        invalid: Runs with any invalid row.
    """

    experiment: str
    registered: bool
    started: int
    finished: int
    no_result: int
    invalid: int


@dataclasses.dataclass(frozen=True)
class Problem:
    """A problem found in one ledger line.

    Attributes:
        line: Line number from 1.
        message: What is wrong.
    """

    line: int
    message: str


@dataclasses.dataclass(frozen=True)
class Summary:
    """Summary of a whole ledger.

    Attributes:
        rows: Non-blank rows read.
        experiments: Per-experiment counts, in order of first appearance.
        problems: Problems in line order.
    """

    rows: int
    experiments: tuple[ExperimentSummary, ...]
    problems: tuple[Problem, ...]


@dataclasses.dataclass
class _Run:
    experiment: str
    start: dict[str, Any] | None = None
    finished: bool = False
    invalid: bool = False


def _check_start(
    row: Mapping[str, Any], line: int, reg: tuple[int, dict[str, Any]] | None
) -> str | None:
    if reg is None:
        return "run of an unregistered experiment"
    reg_line, reg_row = reg
    if reg_line > line:
        return "registration comes after the run start (late registration)"
    if reg_row["registered_at"] > row["started_at"]:
        return "registration time is after the run start (late registration)"
    if reg_row["hash"] != row["registration_hash"]:
        return "registration hash mismatch"
    if not any(a["name"] == row["arm"] for a in reg_row["arms"]):
        return f"unknown arm `{row['arm']}`"
    return None


def _check_finish(
    row: Mapping[str, Any],
    state: _Run,
    reg: tuple[int, dict[str, Any]] | None,
) -> str | None:
    if state.invalid:
        return "result for an invalid run"
    start = state.start
    if start is None:
        return "result without a run start"
    if any(start[k] != row[k] for k in ("experiment", "arm")) or (
        start["registration_hash"] != row["registration_hash"]
    ):
        return "result does not match its run start"
    if row["finished_at"] < start["started_at"]:
        return "result predates its run start"
    if state.finished:
        return "duplicate result for the run"
    if reg is None:
        return "run of an unregistered experiment"
    names = {m["name"] for m in reg[1]["metrics"]}
    for key in sorted(row["metrics"]):
        if key not in names:
            return f"unregistered metric `{key}`"
    return None


def summarize(text: str) -> Summary:
    """Summarize ledger text with the validity rules of the schema.

    Args:
        text: Whole ledger text.

    Returns:
        Per-experiment counts and the problem list.
    """
    parsed = parse_lines(text)
    regs: dict[str, tuple[int, dict[str, Any]]] = {}
    for line, row in parsed:
        if isinstance(row, dict) and row["kind"] == "registration":
            exp = row["experiment"]
            if row["hash"] == registration_hash(row) and exp not in regs:
                regs[exp] = (line, row)

    order: list[str] = []
    runs: dict[str, _Run] = {}
    problems: list[Problem] = []
    for line, row in parsed:
        if isinstance(row, LedgerError):
            problems.append(Problem(line, f"malformed row: {row}"))
            continue
        exp = row["experiment"]
        if exp not in order:
            order.append(exp)
        message: str | None
        if row["kind"] == "registration":
            if row["hash"] != registration_hash(row):
                message = "registration hash does not match its fields"
            elif regs[exp][0] != line:
                message = "duplicate registration of the experiment"
            else:
                message = None
        else:
            state = runs.setdefault(row["run"], _Run(experiment=exp))
            if row["kind"] == "run_started":
                if state.start is not None or state.invalid or state.finished:
                    message = "duplicate run id"
                else:
                    message = _check_start(row, line, regs.get(exp))
                if message is None:
                    state.start = row
            else:
                message = _check_finish(row, state, regs.get(exp))
                if message is None:
                    state.finished = True
            if message is not None:
                state.invalid = True
        if message is not None:
            problems.append(Problem(line, message))

    experiments = []
    for exp in order:
        started = finished = invalid = 0
        for state in runs.values():
            if state.experiment != exp:
                continue
            if state.invalid:
                invalid += 1
            elif state.start is not None:
                started += 1
                finished += int(state.finished)
        experiments.append(
            ExperimentSummary(
                experiment=exp,
                registered=exp in regs,
                started=started,
                finished=finished,
                no_result=started - finished,
                invalid=invalid,
            )
        )
    return Summary(len(parsed), tuple(experiments), tuple(problems))


# -------------------------------------------------------------- writing ----


class Ledger:
    """An append-only ledger file.

    Args:
        path: Ledger file; resolved with :func:`resolve_path`.
    """

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = resolve_path(path)

    def read_text(self) -> str:
        """Return the ledger text; an absent file reads as empty."""
        try:
            return self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def summary(self) -> Summary:
        """Return :func:`summarize` of the ledger."""
        return summarize(self.read_text())

    def append(self, row: Mapping[str, Any]) -> None:
        """Validate ``row`` and append it as one canonical line.

        Args:
            row: A complete row.

        Raises:
            LedgerError: If the row breaks the schema.
        """
        line = canonical_json(validate_row(dict(row))) + "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)

    def register(
        self, request: Mapping[str, Any], *, registered_at: str | None = None
    ) -> str:
        """Append a registration and return its hash.

        Args:
            request: See :func:`make_registration`.
            registered_at: Registration time; defaults to now.

        Returns:
            The registration hash.

        Raises:
            LedgerError: If the request is invalid or the experiment id
                already has a registration row.
        """
        row = make_registration(request, registered_at=registered_at)
        for _, old in parse_lines(self.read_text()):
            if (
                isinstance(old, dict)
                and old["kind"] == "registration"
                and old["experiment"] == row["experiment"]
            ):
                raise LedgerError(
                    f"experiment `{row['experiment']}` is already registered"
                )
        self.append(row)
        return str(row["hash"])

    def start_run(self, row: Mapping[str, Any]) -> None:
        """Append a ``run_started`` row (see :func:`make_run_start`).

        The row is written even when the run is not valid under the schema,
        so that every run stays visible.

        Args:
            row: The row.
        """
        self.append(row)

    def finish_run(self, row: Mapping[str, Any]) -> None:
        """Append a ``run_finished`` row (see :func:`make_run_end`).

        Args:
            row: The row.
        """
        self.append(row)


__all__ = [
    "DEFAULT_LEDGER",
    "EXIT_STATUSES",
    "LEDGER_ENV",
    "MAX_DEPTH",
    "SCHEMA",
    "ExperimentSummary",
    "Ledger",
    "LedgerError",
    "Problem",
    "Summary",
    "canonical_json",
    "current_git_commit",
    "is_timestamp",
    "loads",
    "make_registration",
    "make_run_end",
    "make_run_start",
    "new_run_id",
    "parse_lines",
    "parse_row",
    "registration_hash",
    "resolve_path",
    "summarize",
    "utc_now",
    "validate_row",
    "writer_tag",
]
