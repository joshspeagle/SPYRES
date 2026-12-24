# SPDX-License-Identifier: GPL-3.0-or-later
"""Science-target notes: schema, validation, canonical hash and pins.

A science-target note (schema ``spyres-drift-target/1``) is a TOML file
that states what one canary's upstream test is for and derives from that
purpose the observables the ``spyres`` engine is judged on. The note is
hash-pinned before any ``spyres``-engine run (``#2216``): its
``spec_sha256`` is the SHA-256 of its canonical content, and
``pins.toml`` in the same directory repeats the hash. :func:`check_pins`
fails when a note changed after its pin.

Canonical content: the note is parsed with :mod:`tomllib`, the top-level
``spec_sha256`` key is removed, and the remaining document is serialised
as JSON with sorted keys, no insignificant whitespace, ``ensure_ascii``
off and non-finite floats rejected; the hash is taken over its UTF-8
bytes. Comments and layout therefore do not enter the hash, while every
value, including the purpose text and floor reasons, does.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib
import re
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.lab.drift import expr

__all__ = [
    "NOTE_SCHEMA",
    "PINS_SCHEMA",
    "Clock",
    "Note",
    "Observable",
    "SpecError",
    "Termination",
    "Window",
    "canonical_sha256",
    "check_pins",
    "load_note",
    "load_pins",
    "note_from_dict",
    "pin_notes",
]

NOTE_SCHEMA = "spyres-drift-target/1"
PINS_SCHEMA = "spyres-drift-pins/1"
PINS_FILE = "pins.toml"

OBSERVABLE_KINDS = ("event", "extremum", "derived", "testhub")
TERMINATION_CLASSES = (
    "physical_threshold",
    "fixed_age",
    "extras",
    "fixed_model_number",
)


class SpecError(ValueError):
    """Raised when a note or a pin file breaks the schema."""


@dataclasses.dataclass(frozen=True)
class Termination:
    """How a window ends upstream.

    Attributes:
        kind: Termination class, one of :data:`TERMINATION_CLASSES`.
        code: MESA termination code string the run must report.
        pinned: Quantities fixed by the termination condition itself;
            they are never scored.
        description: Plain-text statement of the condition.
    """

    kind: str
    code: str
    pinned: tuple[str, ...]
    description: str


@dataclasses.dataclass(frozen=True)
class Window:
    """One scored part of one upstream case.

    Attributes:
        id: Window identifier, unique in the note.
        suite: Upstream suite (``star`` or ``binary``).
        case: Upstream case directory name.
        reference_part: 1-based ``rn`` part the stored reference covers.
        stage_inlist: Inlist name of that part; selects the matching
            ``stage_logs/part_*_<stage_inlist>/`` directory and
            ``testhub.yml`` block when present.
        histories: Mapping from history key to the history file path
            relative to a run directory; the first key is the default.
        termination: Upstream termination of the part.
    """

    id: str
    suite: str
    case: str
    reference_part: int
    stage_inlist: str
    histories: dict[str, str]
    termination: Termination

    @property
    def default_history(self) -> str:
        """Return the first history key, used when none is named."""
        return next(iter(self.histories))


@dataclasses.dataclass(frozen=True)
class Clock:
    """A physical clock reading: a row position inside one history.

    Either ``at`` is ``"start"`` or ``"end"`` (the first or last row), or
    the clock is the first crossing of ``quantity`` through ``value`` in
    ``direction`` after the clock named by ``after`` (or after the first
    row).

    Attributes:
        name: Clock name, unique in the note.
        window: Window identifier.
        history: History key inside the window.
        at: ``"start"``, ``"end"`` or ``""`` for a crossing clock.
        quantity: Expression over history columns (crossing clocks).
        value: Crossing value, in the units of ``quantity``.
        direction: ``"falling"`` or ``"rising"``.
        interp: ``"linear"`` or ``"log10"``; the space in which the
            crossing is located between the two bracketing rows.
        after: Name of a clock that must come first, or ``""``.
        description: Plain-text definition.
    """

    name: str
    window: str
    history: str
    at: str
    quantity: str
    value: float
    direction: str
    interp: str
    after: str
    description: str


@dataclasses.dataclass(frozen=True)
class Observable:
    """One scored or reported quantity.

    Attributes:
        name: Observable name, unique in the note and a valid identifier.
        tier: ``1`` (gates the band) or ``2`` (reported only).
        kind: One of :data:`OBSERVABLE_KINDS`.
        window: Window identifier.
        units: Units of the value.
        floor: Absolute floor of the scoring scale, in ``units``; ``0``
            means no floor (tier 2 only).
        floor_reason: Why the floor has this value.
        description: Plain-text definition.
        history: History key (``event`` and ``extremum``).
        quantity: Expression over history columns (``event``,
            ``extremum``).
        clock: Clock name (``event``).
        op: ``"max"`` or ``"min"`` (``extremum``).
        segment: Two clock names bounding the rows searched
            (``extremum``).
        expression: Expression over other observables (``derived``).
        extra: Name in ``extra_testhub_names`` (``testhub``).
        better: ``"lower"`` or ``"higher"`` for conservation gates, else
            ``""``.
    """

    name: str
    tier: int
    kind: str
    window: str
    units: str
    floor: float
    floor_reason: str
    description: str
    history: str = ""
    quantity: str = ""
    clock: str = ""
    op: str = ""
    segment: tuple[str, str] = ("", "")
    expression: str = ""
    extra: str = ""
    better: str = ""


@dataclasses.dataclass(frozen=True)
class Note:
    """A validated science-target note.

    Attributes:
        path: File the note was read from.
        canary: Canary identifier.
        spec_sha256: Hash recorded in the note (may be empty if unpinned).
        computed_sha256: Hash of the note's canonical content.
        purpose: The ``[purpose]`` table.
        windows: Windows in file order.
        clocks: Clocks keyed by name.
        observables: Observables in file order.
        conservation: Names of observables used as conservation gates.
    """

    path: pathlib.Path
    canary: str
    spec_sha256: str
    computed_sha256: str
    purpose: dict[str, Any]
    windows: tuple[Window, ...]
    clocks: dict[str, Clock]
    observables: tuple[Observable, ...]
    conservation: tuple[str, ...]

    def window(self, window_id: str) -> Window:
        """Return the window with this identifier.

        Raises:
            SpecError: If no window has that identifier.
        """
        for win in self.windows:
            if win.id == window_id:
                return win
        raise SpecError(f"{self.path.name}: no window {window_id!r}")

    def observables_in(self, window_id: str) -> tuple[Observable, ...]:
        """Return the observables of one window, in file order."""
        return tuple(o for o in self.observables if o.window == window_id)


def canonical_sha256(doc: Mapping[str, Any]) -> str:
    """Return the SHA-256 of a parsed note's canonical content.

    Args:
        doc: Parsed TOML document; a top-level ``spec_sha256`` is ignored.

    Returns:
        Lower-case hexadecimal digest.
    """
    body = {k: v for k, v in doc.items() if k != "spec_sha256"}
    text = json.dumps(
        body,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _req(tbl: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in tbl:
        raise SpecError(f"{where}: missing key {key!r}")
    return tbl[key]


def _str(tbl: Mapping[str, Any], key: str, where: str) -> str:
    val = _req(tbl, key, where)
    if not isinstance(val, str) or not val.strip():
        raise SpecError(f"{where}: {key!r} must be a non-empty string")
    return val


def _opt_str(tbl: Mapping[str, Any], key: str, where: str) -> str:
    val = tbl.get(key, "")
    if not isinstance(val, str):
        raise SpecError(f"{where}: {key!r} must be a string")
    return val


def _check_expr(text: str, where: str) -> frozenset[str]:
    try:
        return expr.names_in(text)
    except expr.ExpressionError as exc:
        raise SpecError(f"{where}: {exc}") from exc


def _parse_window(raw: Mapping[str, Any], where: str) -> Window:
    wid = _str(raw, "id", where)
    hist = _req(raw, "histories", where)
    if not isinstance(hist, dict) or not hist:
        raise SpecError(f"{where}: 'histories' must be a non-empty table")
    for key, rel in hist.items():
        if not isinstance(rel, str) or not rel or rel.startswith("/"):
            raise SpecError(f"{where}: history {key!r} must be relative")
    term = _req(raw, "termination", where)
    if not isinstance(term, dict):
        raise SpecError(f"{where}: 'termination' must be a table")
    tclass = _str(term, "class", f"{where}.termination")
    if tclass not in TERMINATION_CLASSES:
        raise SpecError(f"{where}: unknown termination class {tclass!r}")
    pinned = term.get("pinned", [])
    if not isinstance(pinned, list) or not all(
        isinstance(p, str) for p in pinned
    ):
        raise SpecError(f"{where}: 'pinned' must be a list of strings")
    part = _req(raw, "reference_part", where)
    if not isinstance(part, int) or part < 1:
        raise SpecError(f"{where}: 'reference_part' must be >= 1")
    return Window(
        id=wid,
        suite=_str(raw, "suite", where),
        case=_str(raw, "case", where),
        reference_part=part,
        stage_inlist=_str(raw, "stage_inlist", where),
        histories={str(k): str(v) for k, v in hist.items()},
        termination=Termination(
            kind=tclass,
            code=_str(term, "code", f"{where}.termination"),
            pinned=tuple(pinned),
            description=_str(term, "description", f"{where}.termination"),
        ),
    )


def _parse_clock(
    raw: Mapping[str, Any], where: str, windows: Mapping[str, Window]
) -> Clock:
    name = _str(raw, "name", where)
    win_id = _str(raw, "window", where)
    if win_id not in windows:
        raise SpecError(f"{where}: unknown window {win_id!r}")
    win = windows[win_id]
    history = _opt_str(raw, "history", where) or win.default_history
    if history not in win.histories:
        raise SpecError(f"{where}: unknown history {history!r}")
    at = _opt_str(raw, "at", where)
    desc = _str(raw, "description", where)
    if at:
        if at not in ("start", "end"):
            raise SpecError(f"{where}: 'at' must be 'start' or 'end'")
        return Clock(name, win_id, history, at, "", 0.0, "", "", "", desc)
    quantity = _str(raw, "quantity", where)
    _check_expr(quantity, where)
    value = _req(raw, "value", where)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"{where}: 'value' must be a number")
    direction = _str(raw, "direction", where)
    if direction not in ("falling", "rising"):
        raise SpecError(f"{where}: 'direction' must be falling or rising")
    interp = _opt_str(raw, "interp", where) or "linear"
    if interp not in ("linear", "log10"):
        raise SpecError(f"{where}: 'interp' must be linear or log10")
    return Clock(
        name=name,
        window=win_id,
        history=history,
        at="",
        quantity=quantity,
        value=float(value),
        direction=direction,
        interp=interp,
        after=_opt_str(raw, "after", where),
        description=desc,
    )


def _parse_observable(
    raw: Mapping[str, Any],
    where: str,
    windows: Mapping[str, Window],
    clocks: Mapping[str, Clock],
) -> Observable:
    name = _str(raw, "name", where)
    if not _IDENT.match(name):
        raise SpecError(f"{where}: name {name!r} is not an identifier")
    tier = _req(raw, "tier", where)
    if tier not in (1, 2) or isinstance(tier, bool):
        raise SpecError(f"{where}: 'tier' must be 1 or 2")
    kind = _str(raw, "kind", where)
    if kind not in OBSERVABLE_KINDS:
        raise SpecError(f"{where}: unknown kind {kind!r}")
    win_id = _str(raw, "window", where)
    if win_id not in windows:
        raise SpecError(f"{where}: unknown window {win_id!r}")
    win = windows[win_id]
    floor = raw.get("floor", 0.0)
    if (
        isinstance(floor, bool)
        or not isinstance(floor, (int, float))
        or not math.isfinite(float(floor))
        or float(floor) < 0.0
    ):
        raise SpecError(f"{where}: 'floor' must be a finite number >= 0")
    floor_reason = _opt_str(raw, "floor_reason", where)
    if tier == 1 and (float(floor) <= 0.0 or not floor_reason.strip()):
        raise SpecError(
            f"{where}: a tier-1 observable needs floor > 0 and floor_reason"
        )
    better = _opt_str(raw, "better", where)
    if better not in ("", "lower", "higher"):
        raise SpecError(f"{where}: 'better' must be lower or higher")
    obs = Observable(
        name=name,
        tier=int(tier),
        kind=kind,
        window=win_id,
        units=_str(raw, "units", where),
        floor=float(floor),
        floor_reason=floor_reason,
        description=_str(raw, "description", where),
        better=better,
    )

    def _clock_ref(cname: str) -> str:
        if cname not in clocks:
            raise SpecError(f"{where}: unknown clock {cname!r}")
        if clocks[cname].window != win_id:
            raise SpecError(f"{where}: clock {cname!r} is in another window")
        return cname

    if kind in ("event", "extremum"):
        history = _opt_str(raw, "history", where) or win.default_history
        if history not in win.histories:
            raise SpecError(f"{where}: unknown history {history!r}")
        quantity = _str(raw, "quantity", where)
        _check_expr(quantity, where)
        obs = dataclasses.replace(obs, history=history, quantity=quantity)
        if kind == "event":
            clk = _clock_ref(_str(raw, "clock", where))
            return dataclasses.replace(obs, clock=clk)
        else:
            op = _str(raw, "op", where)
            if op not in ("max", "min"):
                raise SpecError(f"{where}: 'op' must be max or min")
            seg = _req(raw, "segment", where)
            if (
                not isinstance(seg, list)
                or len(seg) != 2
                or not all(isinstance(s, str) for s in seg)
            ):
                raise SpecError(f"{where}: 'segment' must be two clock names")
            segment = (_clock_ref(seg[0]), _clock_ref(seg[1]))
            return dataclasses.replace(obs, op=op, segment=segment)
    elif kind == "derived":
        expression = _str(raw, "expression", where)
        _check_expr(expression, where)
        return dataclasses.replace(obs, expression=expression)
    return dataclasses.replace(obs, extra=_str(raw, "extra", where))


def _check_acyclic(
    edges: Mapping[str, Sequence[str]], what: str, path: pathlib.Path
) -> None:
    state: dict[str, int] = {}

    def _visit(node: str) -> None:
        if state.get(node) == 1:
            raise SpecError(f"{path.name}: {what} cycle through {node!r}")
        if state.get(node) == 2:
            return
        state[node] = 1
        for nxt in edges.get(node, ()):
            _visit(nxt)
        state[node] = 2

    for node in edges:
        _visit(node)


def note_from_dict(doc: Mapping[str, Any], path: pathlib.Path) -> Note:
    """Validate a parsed note.

    Args:
        doc: Parsed TOML document.
        path: File it came from (used in messages).

    Returns:
        The validated :class:`Note`.

    Raises:
        SpecError: If the document breaks the schema.
    """
    where = path.name
    if doc.get("schema") != NOTE_SCHEMA:
        raise SpecError(f"{where}: schema must be {NOTE_SCHEMA!r}")
    canary = _str(doc, "canary", where)
    purpose = _req(doc, "purpose", where)
    if not isinstance(purpose, dict):
        raise SpecError(f"{where}: 'purpose' must be a table")
    _str(purpose, "summary", f"{where}.purpose")
    sources = _req(purpose, "sources", f"{where}.purpose")
    if not isinstance(sources, list) or not sources:
        raise SpecError(f"{where}: purpose.sources must be a non-empty list")

    windows: dict[str, Window] = {}
    for idx, raw in enumerate(_req(doc, "windows", where)):
        win = _parse_window(raw, f"{where}: windows[{idx}]")
        if win.id in windows:
            raise SpecError(f"{where}: duplicate window {win.id!r}")
        windows[win.id] = win
    if not windows:
        raise SpecError(f"{where}: at least one window is required")

    clocks: dict[str, Clock] = {}
    for idx, raw in enumerate(_req(doc, "clocks", where)):
        clk = _parse_clock(raw, f"{where}: clocks[{idx}]", windows)
        if clk.name in clocks:
            raise SpecError(f"{where}: duplicate clock {clk.name!r}")
        clocks[clk.name] = clk
    for clk in clocks.values():
        if clk.after:
            if clk.after not in clocks:
                raise SpecError(f"{where}: unknown 'after' {clk.after!r}")
            prev = clocks[clk.after]
            if (prev.window, prev.history) != (clk.window, clk.history):
                raise SpecError(
                    f"{where}: clock {clk.name!r} follows a clock of "
                    "another window or history"
                )
    _check_acyclic(
        {c.name: [c.after] if c.after else [] for c in clocks.values()},
        "clock 'after'",
        path,
    )

    observables: list[Observable] = []
    names: set[str] = set()
    for idx, raw in enumerate(_req(doc, "observables", where)):
        obs = _parse_observable(
            raw, f"{where}: observables[{idx}]", windows, clocks
        )
        if obs.name in names:
            raise SpecError(f"{where}: duplicate observable {obs.name!r}")
        names.add(obs.name)
        observables.append(obs)
    by_name = {o.name: o for o in observables}
    deps: dict[str, list[str]] = {}
    for obs in observables:
        if obs.kind != "derived":
            continue
        refs = sorted(expr.names_in(obs.expression))
        for ref in refs:
            if ref not in by_name:
                raise SpecError(
                    f"{where}: {obs.name!r} reads unknown observable {ref!r}"
                )
            if by_name[ref].window != obs.window:
                raise SpecError(
                    f"{where}: {obs.name!r} reads {ref!r} of another window"
                )
        deps[obs.name] = refs
    _check_acyclic(deps, "derived observable", path)
    for win_id in windows:
        if not any(o.tier == 1 and o.window == win_id for o in observables):
            raise SpecError(f"{where}: window {win_id!r} has no tier-1")

    gates = doc.get("gates", {})
    if not isinstance(gates, dict):
        raise SpecError(f"{where}: 'gates' must be a table")
    conservation = gates.get("conservation", [])
    if not isinstance(conservation, list):
        raise SpecError(f"{where}: gates.conservation must be a list")
    for cname in conservation:
        if cname not in by_name or not by_name[cname].better:
            raise SpecError(
                f"{where}: conservation gate {cname!r} must name an "
                "observable with 'better' set"
            )

    sha = doc.get("spec_sha256", "")
    if not isinstance(sha, str):
        raise SpecError(f"{where}: 'spec_sha256' must be a string")
    return Note(
        path=path,
        canary=canary,
        spec_sha256=sha,
        computed_sha256=canonical_sha256(doc),
        purpose=dict(purpose),
        windows=tuple(windows.values()),
        clocks=clocks,
        observables=tuple(observables),
        conservation=tuple(str(c) for c in conservation),
    )


def load_note(path: pathlib.Path | str) -> Note:
    """Read and validate one science-target note.

    Args:
        path: Note file.

    Returns:
        The validated :class:`Note`.

    Raises:
        SpecError: If the note breaks the schema.
    """
    fpath = pathlib.Path(path)
    with fpath.open("rb") as fh:
        doc = tomllib.load(fh)
    return note_from_dict(doc, fpath)


def _note_paths(directory: pathlib.Path) -> list[pathlib.Path]:
    out = []
    for path in sorted(directory.glob("*.toml")):
        with path.open("rb") as fh:
            doc = tomllib.load(fh)
        if doc.get("schema") == NOTE_SCHEMA:
            out.append(path)
    return out


def load_pins(directory: pathlib.Path | str) -> dict[str, dict[str, str]]:
    """Read ``pins.toml`` from a note directory.

    Args:
        directory: Directory holding the notes and ``pins.toml``.

    Returns:
        Mapping from canary to its pin table (``file``, ``spec_sha256``,
        ``pinned_on``); empty when the file does not exist.

    Raises:
        SpecError: If the file breaks the pin schema.
    """
    path = pathlib.Path(directory) / PINS_FILE
    if not path.is_file():
        return {}
    with path.open("rb") as fh:
        doc = tomllib.load(fh)
    if doc.get("schema") != PINS_SCHEMA:
        raise SpecError(f"{PINS_FILE}: schema must be {PINS_SCHEMA!r}")
    pins = doc.get("pins", {})
    out: dict[str, dict[str, str]] = {}
    for canary, tbl in pins.items():
        for key in ("file", "spec_sha256", "pinned_on"):
            if not isinstance(tbl.get(key), str):
                raise SpecError(f"{PINS_FILE}: pin {canary!r} lacks {key!r}")
        out[str(canary)] = {k: str(v) for k, v in tbl.items()}
    return out


def check_pins(directory: pathlib.Path | str) -> list[str]:
    """Check every note in a directory against its pin.

    A note fails when it does not validate, when its recorded
    ``spec_sha256`` differs from the hash of its canonical content, when
    ``pins.toml`` has no entry for it or a different hash, or when a pin
    names a missing note.

    Args:
        directory: Directory holding the notes and ``pins.toml``.

    Returns:
        Problem descriptions; empty when every note matches its pin.
    """
    ddir = pathlib.Path(directory)
    problems: list[str] = []
    try:
        pins = load_pins(ddir)
    except SpecError as exc:
        return [str(exc)]
    seen: set[str] = set()
    for path in _note_paths(ddir):
        try:
            note = load_note(path)
        except SpecError as exc:
            problems.append(str(exc))
            continue
        seen.add(note.canary)
        if note.spec_sha256 != note.computed_sha256:
            problems.append(
                f"{path.name}: content hash {note.computed_sha256} differs "
                f"from its spec_sha256 {note.spec_sha256 or '(empty)'}; the "
                "note changed after it was pinned"
            )
        pin = pins.get(note.canary)
        if pin is None:
            problems.append(f"{path.name}: no pin for {note.canary!r}")
            continue
        if pin["file"] != path.name:
            problems.append(f"{path.name}: pin names file {pin['file']!r}")
        if pin["spec_sha256"] != note.computed_sha256:
            problems.append(
                f"{path.name}: content hash {note.computed_sha256} differs "
                f"from the pinned {pin['spec_sha256']}"
            )
    for canary in sorted(set(pins) - seen):
        problems.append(f"{PINS_FILE}: pin {canary!r} has no note")
    return problems


_SHA_LINE = re.compile(r'^spec_sha256\s*=\s*"[0-9a-f]*"\s*$', re.MULTILINE)


def pin_notes(
    directory: pathlib.Path | str,
    files: Sequence[str],
    pinned_on: str,
) -> list[str]:
    """Pin notes that have no pin yet.

    Writes each note's canonical hash into its ``spec_sha256`` line and
    adds an entry to ``pins.toml``. A note that already has a pin is never
    re-pinned: a pinned spec is not edited (``#2216``).

    Args:
        directory: Directory holding the notes and ``pins.toml``.
        files: Note file names inside ``directory``.
        pinned_on: ISO date recorded with each new pin.

    Returns:
        Canary identifiers pinned by this call.

    Raises:
        SpecError: If a note is invalid, already pinned, or lacks a
            ``spec_sha256 = "..."`` line.
    """
    ddir = pathlib.Path(directory)
    pins = load_pins(ddir)
    new: list[tuple[str, str, str]] = []
    for name in files:
        path = ddir / name
        note = load_note(path)
        if note.canary in pins:
            raise SpecError(f"{name}: {note.canary!r} is already pinned")
        text = path.read_text(encoding="utf-8")
        if len(_SHA_LINE.findall(text)) != 1:
            raise SpecError(f'{name}: needs one line spec_sha256 = ""')
        text = _SHA_LINE.sub(
            f'spec_sha256 = "{note.computed_sha256}"', text, count=1
        )
        path.write_text(text, encoding="utf-8")
        if load_note(path).computed_sha256 != note.computed_sha256:
            raise SpecError(f"{name}: hash changed while pinning")
        new.append((note.canary, name, note.computed_sha256))
    pins_path = ddir / PINS_FILE
    if pins_path.is_file():
        body = pins_path.read_text(encoding="utf-8").rstrip("\n") + "\n"
    else:
        body = (
            "# Science-target pins (#2216). A pinned note is never edited;\n"
            "# check with: python -m spyres.lab.drift check-pins\n"
            f'schema = "{PINS_SCHEMA}"\n'
        )
    for canary, name, sha in new:
        body += (
            f'\n[pins."{canary}"]\n'
            f'file = "{name}"\n'
            f'spec_sha256 = "{sha}"\n'
            f'pinned_on = "{pinned_on}"\n'
        )
    pins_path.write_text(body, encoding="utf-8")
    return [c for c, _, _ in new]
