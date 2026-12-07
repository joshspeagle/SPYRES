# SPDX-License-Identifier: GPL-3.0-or-later
"""Compares the recycled-``omega`` reads of MESA and SPYRES (`#796`).

In MESA ``26.4.1``, ``adjust1_omega`` blends ``i_rot`` with ``s% omega(k)``
before it sets it (``star/private/mesh_adjust.f90:2101-2103``), and after the
swap of ``remesh`` (``star/private/adjust_mesh.f90:302-319``) that array is
the one the star's previous remesh left in ``other_star_info``. Past the
previous remesh's mesh it holds stale values from an earlier, larger mesh
(``#796``). Both taps list, for every remesh with the tidal
deformation hook (``binary_other_irot``) attached, the faces read past the
previous remesh's mesh and the value read there.

MESA tap (``mesa_omega_tap.patch``), one line per record::

    RESIZE id model nz_new size realloc heldnz hook rotation_flag
    UNSET  id model k nz size realloc*1000+min(heldnz,999) omega_hex

SPYRES tap (see ``README.md``)::

    REMESH star model nz_new prev_nz_old storage_kind
    READ   star model k nz omega_hex|NONE

``id`` and ``star`` are the star index (1 or 2), ``k`` the 1-based face,
``nz``, ``nz_new``, ``size``, ``heldnz`` and ``prev_nz_old`` face counts, and
``omega_hex`` the IEEE-754 binary64 bit pattern of ``omega`` (rad/s) in
hexadecimal. Lines starting with ``#`` are header lines.

Model numbers repeat between the orbit-sync relax and the evolution, so
events are matched in order, star by star, not by model number. An event
counts while its model number is at most ``--limit``; the first event past
the limit ends that star's sequence (relax model numbers stay below it).

Usage::

    python compare_omega_reads.py MESA_TAP SPYRES_TAP [--limit 145]
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import pathlib

COUNT_KEYS: tuple[str, ...] = (
    "hooked_remeshes",
    "mesa_events",
    "mesa_faces",
    "fm_events",
    "fm_faces",
    "events_matched",
    "events_mismatched",
    "faces_bit_equal",
    "faces_mismatched",
    "fm_none_reads",
)


@dataclasses.dataclass
class RemeshEvent:
    """One hooked remesh of one star.

    Attributes:
        model: Model number of the remesh.
        nz: Faces of the new mesh.
        reads: Face ``k`` (1-based) to the ``omega`` bit pattern read there
            (16 hexadecimal digits, or ``NONE`` for a face never written).
    """

    model: int
    nz: int
    reads: dict[int, str] = dataclasses.field(default_factory=dict)


Events = dict[int, list[RemeshEvent]]


@dataclasses.dataclass
class Comparison:
    """Result of :func:`compare`.

    Attributes:
        counts: Totals over both stars, keyed by :data:`COUNT_KEYS`.
            ``*_events`` count remeshes with at least one read past the
            previous mesh; ``*_faces`` count those reads.
        hooked_remeshes_per_star: Star index to ``(MESA, SPYRES)`` numbers
            of hooked remeshes within the limit.
        first_mismatch: ``(star, event index, model, face, MESA hex,
            SPYRES hex, SPYRES model)`` of the first differing read, or
            ``None``.
    """

    counts: dict[str, int]
    hooked_remeshes_per_star: dict[int, tuple[int, int]]
    first_mismatch: tuple[int, int, int, int, str, str | None, int] | None


def _record_lines(path: pathlib.Path) -> list[list[str]]:
    """Returns the whitespace-split record lines of a tap file."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and not parts[0].startswith("#"):
            out.append(parts)
    return out


def _add_read(
    current: dict[int, RemeshEvent], parts: list[str], value: str
) -> None:
    """Adds one face read to the open event of its star."""
    star, model, k, nz = (int(x) for x in parts[1:5])
    event = current.get(star)
    if event is None or (event.model, event.nz) != (model, nz):
        raise ValueError(f"read outside its remesh: {' '.join(parts)}")
    event.reads[k] = value


def read_mesa(path: pathlib.Path) -> Events:
    """Reads the MESA tap.

    Args:
        path: The MESA tap file.

    Returns:
        Star index to its hooked remeshes in run order.

    Raises:
        ValueError: If an ``UNSET`` line does not follow its hooked remesh.
    """
    events: Events = collections.defaultdict(list)
    current: dict[int, RemeshEvent] = {}
    for parts in _record_lines(path):
        if parts[0] == "RESIZE":
            star, model, nz = int(parts[1]), int(parts[2]), int(parts[3])
            if parts[7] == "T":
                event = RemeshEvent(model, nz)
                events[star].append(event)
                current[star] = event
            else:
                current.pop(star, None)
        elif parts[0] == "UNSET":
            _add_read(current, parts, parts[7])
    return dict(events)


def read_spyres(path: pathlib.Path) -> Events:
    """Reads the SPYRES tap.

    Args:
        path: The SPYRES tap file.

    Returns:
        Star index to its hooked remeshes in run order.

    Raises:
        ValueError: If a ``READ`` line does not follow its remesh.
    """
    events: Events = collections.defaultdict(list)
    current: dict[int, RemeshEvent] = {}
    for parts in _record_lines(path):
        if parts[0] == "REMESH":
            star, model, nz = int(parts[1]), int(parts[2]), int(parts[3])
            event = RemeshEvent(model, nz)
            events[star].append(event)
            current[star] = event
        elif parts[0] == "READ":
            _add_read(current, parts, parts[5])
    return dict(events)


def _within(events: list[RemeshEvent], limit: int | None) -> list[RemeshEvent]:
    """Returns the events before the first one past model ``limit``."""
    if limit is None:
        return events
    out = []
    for event in events:
        if event.model > limit:
            break
        out.append(event)
    return out


def compare(mesa: Events, spyres: Events, limit: int | None) -> Comparison:
    """Matches the two taps event by event and face by face.

    Args:
        mesa: Output of :func:`read_mesa`.
        spyres: Output of :func:`read_spyres`.
        limit: Last model number counted, or ``None`` for the whole run.

    Returns:
        The totals, per-star event counts and first mismatch.
    """
    tot = dict.fromkeys(COUNT_KEYS, 0)
    per_star: dict[int, tuple[int, int]] = {}
    first_bad = None
    for star in sorted(set(mesa) | set(spyres)):
        m_ev = _within(mesa.get(star, []), limit)
        f_ev = _within(spyres.get(star, []), limit)
        per_star[star] = (len(m_ev), len(f_ev))
        for i, (me, fe) in enumerate(zip(m_ev, f_ev, strict=False)):
            tot["hooked_remeshes"] += 1
            if me.reads:
                tot["mesa_events"] += 1
                tot["mesa_faces"] += len(me.reads)
            if fe.reads:
                tot["fm_events"] += 1
                tot["fm_faces"] += len(fe.reads)
            same_mesh = (me.model, me.nz) == (fe.model, fe.nz)
            ok_event = same_mesh and set(me.reads) == set(fe.reads)
            for k, hx in me.reads.items():
                if same_mesh and fe.reads.get(k) == hx:
                    tot["faces_bit_equal"] += 1
                else:
                    tot["faces_mismatched"] += 1
                    ok_event = False
                    if first_bad is None:
                        first_bad = (
                            star,
                            i,
                            me.model,
                            k,
                            hx,
                            fe.reads.get(k),
                            fe.model,
                        )
            if me.reads or fe.reads:
                key = "events_matched" if ok_event else "events_mismatched"
                tot[key] += 1
            tot["fm_none_reads"] += sum(
                1 for v in fe.reads.values() if v == "NONE"
            )
    return Comparison(tot, per_star, first_bad)


def main() -> None:
    """Prints the comparison of two tap files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mesa_tap", type=pathlib.Path)
    parser.add_argument("spyres_tap", type=pathlib.Path)
    parser.add_argument(
        "--limit",
        type=int,
        default=145,
        help="Last model number counted (default 145).",
    )
    parser.add_argument(
        "--whole-run",
        action="store_true",
        help="Count every event instead of stopping at --limit.",
    )
    args = parser.parse_args()
    limit = None if args.whole_run else args.limit
    result = compare(
        read_mesa(args.mesa_tap), read_spyres(args.spyres_tap), limit
    )
    print("whole run:" if limit is None else f"through model {limit}:")
    for star, (n_mesa, n_fm) in sorted(result.hooked_remeshes_per_star.items()):
        print(f"  star {star}: {n_mesa} MESA, {n_fm} SPYRES hooked remeshes")
    for key in COUNT_KEYS:
        print(f"  {key}: {result.counts[key]}")
    if result.first_mismatch is not None:
        print(
            "  first mismatch (star, event index, model, face, MESA, "
            f"SPYRES, SPYRES model): {result.first_mismatch}"
        )


if __name__ == "__main__":
    main()
