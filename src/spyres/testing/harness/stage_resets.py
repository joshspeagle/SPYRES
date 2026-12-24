# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage-boundary ``.defaults`` resets for merged run records (``#2234``).

Each ``do_one`` part of a MESA ``rn`` script runs a new ``./star`` process
(``star/test_suite/test_suite_helpers:25``, ``rn1:6``), and its namelist
readers reset every control to its ``.defaults`` value before reading the
part's inlist (``star/private/ctrls_io.f90:599-600``,
``star/private/star_job_ctrls_io.f90:544``,
``eos/private/eos_ctrls_io.f90:276``, ``kap/private/kap_ctrls_io.f90:144``).
A control written in one stage that the next stage does not load therefore
returns to its default. When per-stage run records are merged, the merge
records that return as a ``MesaDefault`` event so each control's
``effective_value`` is its value in the last stage. The Rust runners record
the same events for multi-stage runs made in one process
(``ProvenanceCollector`` in ``spyres-runner``).

Pure Python: the ``.defaults`` files are parsed with
:mod:`spyres.migrate.resolver`, imported only when a reset needs a value.
"""

from __future__ import annotations

import dataclasses
import pathlib
import struct
from collections.abc import Callable, Mapping
from typing import Any

STAGE_RESET_ACTOR = "stage_defaults_reset"
"""Actor tag on reset events, shared with the Rust ``ProvenanceCollector``."""

STATIC_LOAD_KINDS: frozenset[str] = frozenset(
    {"InlistAssignment", "StageDefault", "MesaDefault"}
)
"""Event kinds that give a control its value when a stage's settings load."""

RESET_REFS: dict[str, str] = {
    "controls": "star/private/ctrls_io.f90:599-600",
    "star_job": "star/private/star_job_ctrls_io.f90:544",
    "eos": "eos/private/eos_ctrls_io.f90:276",
    "kap": "kap/private/kap_ctrls_io.f90:144",
    "binary_controls": "binary/private/binary_ctrls_io.f90:334",
    "binary_job": "binary/private/binary_job_ctrls_io.f90:193",
}


@dataclasses.dataclass(frozen=True)
class DefaultValue:
    """A ``.defaults`` value with the file and line it comes from."""

    value: Any
    file: str
    line: int
    array_slot: str | None = None
    """For an array control looked up without a subscript: the slot an
    unsubscripted assignment writes (the first element), else ``None``."""


_ALL_SLOTS = ":"
"""Table subscript of a ``.defaults`` broadcast ``x(:) = v``."""

DefaultsLookup = Callable[[str, str, str | None], DefaultValue | None]
"""``(namelist, key, subscript) -> DefaultValue`` or ``None`` when unknown."""


def split_qualified_key(qkey: str) -> tuple[str, str, str | None]:
    """Split ``namelist.key(sub)`` into ``(namelist, key, sub)``."""
    namelist, _, rest = qkey.partition(".")
    if rest.endswith(")") and "(" in rest:
        key, _, sub = rest[:-1].partition("(")
        return namelist, key, sub
    return namelist, rest, None


def _events(entry: Any) -> list[Mapping[str, Any]]:
    if not isinstance(entry, Mapping):
        return []
    hist = entry.get("history")
    if not isinstance(hist, list):
        return []
    return [ev for ev in hist if isinstance(ev, Mapping)]


def stage_loaded_keys(provenance: Mapping[str, Any]) -> set[str]:
    """Keys a stage's record gives a value when its settings load."""
    out: set[str] = set()
    for qkey, entry in provenance.items():
        if "__" in qkey:
            continue
        for ev in _events(entry):
            if (
                ev.get("kind") in STATIC_LOAD_KINDS
                and ev.get("model_number") is None
            ):
                out.add(str(qkey))
                break
    return out


def stage_settings_keys(provenance: Mapping[str, Any]) -> set[str]:
    """Keys a stage's own settings load (static events not made by a reset).

    These are namelist members, so the next stage must reset each of them
    it does not load, and a missing ``.defaults`` value is an error. A key
    that a stage only writes while running may instead be engine state
    outside the namelists (``s% do_burn``, ``struct_burn_mix.f90:79``),
    which no reader resets.
    """
    out: set[str] = set()
    for qkey, entry in provenance.items():
        if "__" in qkey:
            continue
        for ev in _events(entry):
            if (
                ev.get("kind") in STATIC_LOAD_KINDS
                and ev.get("model_number") is None
                and ev.get("actor") != STAGE_RESET_ACTOR
            ):
                out.add(str(qkey))
                break
    return out


def stage_written_keys(provenance: Mapping[str, Any]) -> set[str]:
    """Keys a stage's record writes, other than by a stage reset."""
    out: set[str] = set()
    for qkey, entry in provenance.items():
        if "__" in qkey:
            continue
        if any(ev.get("actor") != STAGE_RESET_ACTOR for ev in _events(entry)):
            out.add(str(qkey))
    return out


def _float_bits_hex(value: float) -> str:
    (bits,) = struct.unpack(">Q", struct.pack(">d", value))
    return f"0x{bits:016x}"


def make_reset_event(
    qkey: str,
    default: DefaultValue,
    stage_tag: str,
    seq: int,
    *,
    like: Any = None,
) -> dict[str, Any]:
    """Build a run-record ``MesaDefault`` reset event for ``qkey``.

    Args:
        qkey: Qualified key ``namelist.key(sub)``.
        default: The ``.defaults`` value and its source.
        stage_tag: Stage the reset opens (``stage_N``).
        seq: Sequence number of the event in the merged record.
        like: The control's previous value. An integer default literal of a
            real control (``dxdt_nuc_factor = 1``) is recorded as a float.
    """
    namelist, _key, sub = split_qualified_key(qkey)
    value = default.value
    if (
        isinstance(like, float)
        and isinstance(value, int)
        and not isinstance(value, bool)
    ):
        value = float(value)
    if isinstance(value, bool):
        raw = "true" if value else "false"
    elif isinstance(value, float):
        raw = repr(value)
    else:
        raw = str(value)
    ev: dict[str, Any] = {
        "actor": STAGE_RESET_ACTOR,
        "file": default.file,
        "kind": "MesaDefault",
        "line": default.line,
        "namelist": namelist,
        "raw_token": raw,
        "reason": RESET_REFS.get(namelist, RESET_REFS["controls"]),
        "seq": seq,
        "stage_id": stage_tag,
        "value": value,
    }
    if isinstance(value, float) and not isinstance(value, bool):
        ev["value_bits"] = _float_bits_hex(value)
    if sub is not None:
        ev["subscript"] = sub
    return ev


def discover_defaults_root() -> pathlib.Path | None:
    """MESA root holding ``*/defaults``: ``MESA_DIR``, else the cached MESA
    test inputs, else ``None``."""
    from spyres.data import fetch
    from spyres.migrate import resolver

    found = resolver.discover_mesa_dir()
    if found is not None:
        return found
    cand = fetch.resolve_mesa_test_inputs_dir()
    if (cand / "star" / "defaults" / "controls.defaults").is_file():
        return pathlib.Path(cand)
    return None


def mesa_defaults_lookup(
    mesa_dir: pathlib.Path | str | None = None,
) -> DefaultsLookup:
    """Return a lazy lookup into the MESA ``.defaults`` files.

    Args:
        mesa_dir: MESA root holding ``*/defaults/*.defaults``; discovered
            from ``MESA_DIR`` or the cached MESA test inputs when ``None``.

    Returns:
        Lookup returning the last ``.defaults`` declaration of a slot (array
        keys without a subscript read slot ``1``), or ``None`` when no MESA
        root is found or the key has no declaration.
    """
    table: dict[str, dict[tuple[str, str | None], DefaultValue]] | None = None

    def _load() -> dict[str, dict[tuple[str, str | None], DefaultValue]]:
        from spyres.migrate import resolver

        root = (
            pathlib.Path(mesa_dir)
            if mesa_dir is not None
            else discover_defaults_root()
        )
        out: dict[str, dict[tuple[str, str | None], DefaultValue]] = {}
        if root is None:
            return out
        bundle = resolver.load_mesa_defaults_bundle(root)
        for nl, chunks in bundle.items():
            slots = out.setdefault(nl, {})
            for file_label, assigns in chunks:
                for a in assigns:
                    if a.is_null:
                        continue
                    value = DefaultValue(a.value, file_label, a.line)
                    slots[(a.key.lower(), a.subscript)] = value
                    if a.is_slice and (a.slice_spec or "").strip() == ":":
                        # `x(:) = v` sets every element, but the parser
                        # expands it to slot 1 only when the bound is
                        # unknown; keep it for the other slots.
                        slots[(a.key.lower(), _ALL_SLOTS)] = value
        return out

    def _lookup(
        namelist: str, key: str, subscript: str | None
    ) -> DefaultValue | None:
        nonlocal table
        if table is None:
            table = _load()
        slots = table.get(namelist.lower(), {})
        k = key.lower()
        if subscript is not None:
            return (
                slots.get((k, subscript.strip()))
                or slots.get((k, _ALL_SLOTS))
                or slots.get((k, None))
            )
        scalar = slots.get((k, None))
        if scalar is not None:
            return scalar
        from spyres.migrate import resolver

        first = str(resolver._lower_bound_for(namelist, k, 0))
        element = slots.get((k, first))
        if element is None:
            return None
        return dataclasses.replace(element, array_slot=first)

    return _lookup


def canonical_provenance(
    provenance: Mapping[str, Any], defaults_lookup: DefaultsLookup
) -> dict[str, Any]:
    """Name unsubscripted writes to array controls by their first element.

    A Fortran namelist read of one unsubscripted value into an array sets
    its first element, and the converter records such a write as ``key(1)``
    (``key(0)`` for the zero-based astero arrays); records made without
    ``.defaults`` information may name it ``key``. Renaming makes the two
    spellings one slot, so a stage that writes ``x`` and a later one that
    writes ``x(1)`` neither split the value nor trigger a false reset.

    Args:
        provenance: One record's ``provenance`` map.
        defaults_lookup: ``.defaults`` lookup that reports array controls.

    Returns:
        A new map; renamed entries merge into an existing ``key(slot)``
        entry in ``seq`` order, and their events gain the ``subscript``.
    """
    groups: dict[str, list[tuple[Mapping[str, Any], str | None]]] = {}
    for qkey in sorted(provenance):
        entry = provenance[qkey]
        if not isinstance(entry, Mapping):
            continue
        nl, key, sub = split_qualified_key(str(qkey))
        target, slot = str(qkey), None
        if sub is None and "__" not in key:
            found = defaults_lookup(nl, key, None)
            if found is not None and found.array_slot is not None:
                slot = found.array_slot
                target = f"{nl}.{key}({slot})"
        groups.setdefault(target, []).append((entry, slot))
    out: dict[str, Any] = {}
    for target, parts in groups.items():
        if len(parts) == 1 and parts[0][1] is None:
            out[target] = parts[0][0]
            continue
        events: list[dict[str, Any]] = []
        for entry, slot in parts:
            for ev in _events(entry):
                ev_copy = dict(ev)
                if slot is not None:
                    ev_copy["subscript"] = slot
                events.append(ev_copy)
        events.sort(key=lambda ev: int(ev.get("seq") or 0))
        valued = [ev for ev in events if "value" in ev]
        eff = (
            valued[-1]["value"]
            if valued
            else parts[-1][0].get("effective_value")
        )
        out[target] = {
            **dict(parts[0][0]),
            "effective_value": eff,
            "history": events,
        }
    return out
