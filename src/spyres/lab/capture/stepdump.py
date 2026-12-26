# SPDX-License-Identifier: GPL-3.0-or-later
"""Streaming scan and filter of frozen-engine step dumps (``#2219``).

The frozen ``mesa-26.4.1`` engine writes the solver step dump when
``SPYRES_STEPDUMP`` names a file (``crates/spyres-star/src/io/stepdump.rs``;
record layout in ``docs/design/capture-v1.md``). Dumps with full Jacobians
reach gigabytes, so this module reads them line by line and keeps only
counts: which models and solver calls are present, how many zones each
per-zone record covers, which Newton iterations carry complete Jacobian
blocks. The values themselves are read by the Rust loader
(``spyres-next-capture``).

It also rewrites a dump keeping only selected models and the Jacobian
records of the first iterations, to bound the size of a snapshot.
"""

from __future__ import annotations

import dataclasses
import pathlib
import struct
from collections.abc import Callable

ZONE_TAGS = ("STATE", "DM", "AUX", "EQU")
"""Per-zone records, written at the first solver call of a model."""

SOLVER_TAGS = ("CORR", "NEWTON", "FOLD", "TRY", "RESID")
"""Per-iteration scalar records of the Newton loop."""

AUX_WIDTH = 10
"""Values per ``AUX`` record (``Peos`` ... ``Cp``)."""

ROTATION_VARIABLES = frozenset({"omega", "j_rot", "w_div_wc"})
"""Exact ``NAMES`` variable tokens indicating rotation state is captured."""


def jacobian_spec_zones(spec: str, nz: int) -> set[int]:
    """Expands a ``SPYRES_STEPDUMP_XTRA_JAC_ZONES`` spec within ``1..nz``.

    Args:
        spec: Comma-separated 1-based zones and ``a:b`` ranges, or ``""``.
        nz: Zone count of the call.

    Returns:
        Set of 1-based zones in ``1..nz`` covered by ``spec``.
    """
    if not spec or nz <= 0:
        return set()
    zones: set[int] = set()
    for part in spec.split(","):
        a, sep, b = part.partition(":")
        lo = max(int(a), 1)
        hi = min(int(b) if sep else int(a), nz)
        if lo <= hi:
            zones.update(range(lo, hi + 1))
    return zones


@dataclasses.dataclass
class Names:
    """Solver layout of one star from its ``NAMES``/``EQNAMES`` records.

    Attributes:
        variables: Solver variable names in frozen slot order.
        equations: Equation names in frozen slot order.
        nvar_hydro: Structure variables per zone.
        species: Species in the network.
        nz: Zone count when ``NAMES`` was written.
    """

    variables: list[str]
    equations: list[str]
    nvar_hydro: int
    species: int
    nz: int


@dataclasses.dataclass
class CallSummary:
    """Counts for one solver call.

    Attributes:
        star: Star id.
        model: Model number being computed.
        call: 1-based call index within the model.
        dt_bits: IEEE-754 bits of the call's time step (s).
        zone_counts: Records per zone tag (``STATE``, ``DM``, ``AUX``,
            ``EQU``).
        iterations: Iterations with solver scalar records.
        jac_entries: ``iteration -> zone -> [L, D, U]`` entry counts.
    """

    star: int
    model: int
    call: int
    dt_bits: int
    zone_counts: dict[str, int] = dataclasses.field(default_factory=dict)
    iterations: set[int] = dataclasses.field(default_factory=set)
    jac_entries: dict[int, dict[int, list[int]]] = dataclasses.field(
        default_factory=dict
    )
    equ_width: int = 0
    hydro_only: bool = False

    @property
    def dt(self) -> float:
        """Time step of the call (s)."""
        return bits_to_float(self.dt_bits)

    @property
    def nz(self) -> int:
        """Zones covered by the ``STATE`` record (0 when absent)."""
        return self.zone_counts.get("STATE", 0)

    def has_zones(self) -> bool:
        """Whether all four per-zone records cover the same nonzero count."""
        counts = {self.zone_counts.get(t, 0) for t in ZONE_TAGS}
        return len(counts) == 1 and self.nz > 0

    def complete_jacobian_iterations(
        self,
        nvar: int,
        expected_zones: set[int] | None = None,
    ) -> list[int]:
        """Iterations whose Jacobian covers every expected zone of the call.

        Args:
            nvar: Unknowns per zone.
            expected_zones: 1-based zone set required, or ``None`` for all
                zones ``1..nz``.

        Returns:
            Sorted iteration numbers with ``nvar**2`` diagonal entries in
            every expected zone ``z``, lower entries in ``z > 1`` and upper
            entries in ``z < nz``.
        """
        full = nvar * nvar
        nz = self.nz
        if nz == 0:
            return []
        want = (
            set(range(1, nz + 1)) if expected_zones is None else expected_zones
        )
        if not want:
            return []
        out = []
        for it, zones in sorted(self.jac_entries.items()):
            if not want.issubset(zones):
                continue
            ok = all(
                zones[z][1] == full
                and zones[z][0] == (full if z > 1 else 0)
                and zones[z][2] == (full if z < nz else 0)
                for z in want
            )
            if ok:
                out.append(it)
        return out


@dataclasses.dataclass
class DumpSummary:
    """Counts for a whole dump.

    Attributes:
        header: ``#`` lines without the leading ``# ``.
        names: Star id to solver layout.
        calls: Calls in file order.
        runs: ``RUN`` records.
        done: Whether a ``DONE`` record closed the window.
        restarts: ``(star, model, previous, stage)`` per ``RESTART``.
        skipped: Unread record tags with counts.
    """

    header: list[str] = dataclasses.field(default_factory=list)
    names: dict[int, Names] = dataclasses.field(default_factory=dict)
    calls: list[CallSummary] = dataclasses.field(default_factory=list)
    runs: int = 0
    done: bool = False
    restarts: list[tuple[int, int, int, int]] = dataclasses.field(
        default_factory=list
    )
    skipped: dict[str, int] = dataclasses.field(default_factory=dict)

    def models(self, star: int = 1) -> list[int]:
        """Distinct model numbers with a call for ``star``, in order."""
        seen: list[int] = []
        for c in self.calls:
            if c.star == star and (not seen or seen[-1] != c.model):
                if c.model not in seen:
                    seen.append(c.model)
        return seen


def bits_to_float(bits: int) -> float:
    """Returns the binary64 value of a 64-bit pattern."""
    return float(struct.unpack("<d", struct.pack("<Q", bits))[0])


def float_to_hex(x: float) -> str:
    """Returns the upper-case 16-digit hex of a binary64 (``Z16.16``)."""
    return f"{struct.unpack('<Q', struct.pack('<d', x))[0]:016X}"


def _latest(
    calls: list[CallSummary], model: int, star: int | None
) -> CallSummary:
    for c in reversed(calls):
        if c.model == model and (star is None or c.star == star):
            return c
    raise ValueError(f"record of model {model} before its CALL")


def scan(path: pathlib.Path) -> DumpSummary:
    """Scans a step dump without keeping its values.

    Args:
        path: The dump file.

    Returns:
        The counts.

    Raises:
        ValueError: For a record before its ``CALL`` or a malformed line.
    """
    s = DumpSummary()
    with path.open("r", encoding="ascii") as fh:
        for n, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                _scan_line(s, line)
            except (ValueError, IndexError, KeyError) as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
    return s


def _scan_line(s: DumpSummary, line: str) -> None:
    if line.startswith("#"):
        s.header.append(line.lstrip("#").strip())
        return
    p = line.split()
    tag = p[0]
    if tag == "RUN":
        s.runs += 1
    elif tag == "DONE":
        s.done = True
    elif tag == "RESTART":
        s.restarts.append((int(p[1]), int(p[2]), int(p[3]), int(p[4])))
    elif tag == "NAMES":
        star, nvar = int(p[1]), int(p[2])
        if len(p) - 6 != nvar:
            raise ValueError("NAMES variable count differs from nvar")
        old = s.names.get(star)
        s.names[star] = Names(
            variables=p[6:],
            equations=old.equations if old else [],
            nvar_hydro=int(p[3]),
            species=int(p[4]),
            nz=int(p[5]),
        )
    elif tag == "EQNAMES":
        star = int(p[1])
        if star not in s.names:
            raise ValueError("EQNAMES before NAMES")
        s.names[star].equations = p[3:]
    elif tag == "CALL":
        star, model = int(p[1]), int(p[2])
        call = 1 + sum(
            1 for c in s.calls if c.star == star and c.model == model
        )
        s.calls.append(CallSummary(star, model, call, int(p[3], 16)))
    elif tag in ZONE_TAGS:
        star = int(p[1])
        model = int(p[2])
        if star not in s.names:
            raise ValueError(f"record of star {star} before NAMES")
        names = s.names[star]
        c = _latest(s.calls, model, star)
        width = len(p) - 4
        if width < 1:
            raise ValueError(f"{tag} needs at least 4 fields")
        if tag == "STATE":
            expected = names.nvar_hydro + names.species
            if width != expected:
                raise ValueError(
                    f"STATE has {width} values, expected {expected}"
                )
        elif tag == "DM":
            if width != 1:
                raise ValueError(f"DM has {width} values, expected 1")
        elif tag == "AUX":
            if width != AUX_WIDTH:
                raise ValueError(
                    f"AUX has {width} values, expected {AUX_WIDTH}"
                )
        else:
            nvar = len(names.variables)
            nvh = names.nvar_hydro
            if c.equ_width != 0:
                if width != c.equ_width:
                    raise ValueError(
                        f"EQU has {width} values, expected {c.equ_width}"
                    )
            elif width == nvar:
                c.equ_width = nvar
                c.hydro_only = False
            elif 0 < nvh < nvar and width == nvh:
                c.equ_width = nvh
                c.hydro_only = True
            elif 0 < nvh < nvar:
                raise ValueError(
                    f"EQU has {width} values, expected {nvar} "
                    f"(or hydro-only {nvh})"
                )
            else:
                raise ValueError(f"EQU has {width} values, expected {nvar}")
        c.zone_counts[tag] = c.zone_counts.get(tag, 0) + 1
    elif tag in SOLVER_TAGS:
        c = _latest(s.calls, int(p[2]), int(p[1]))
        c.iterations.add(int(p[3]))
    elif tag == "XTRA" and p[1] in ("JAC_L", "JAC_D", "JAC_U"):
        c = _latest(s.calls, int(p[2]), None)
        it, zone = int(p[3]), int(p[6])
        counts = c.jac_entries.setdefault(it, {}).setdefault(zone, [0, 0, 0])
        counts[("JAC_L", "JAC_D", "JAC_U").index(p[1])] += 1
    else:
        key = f"XTRA {p[1]}" if tag == "XTRA" and len(p) > 1 else tag
        s.skipped[key] = s.skipped.get(key, 0) + 1


def _record_model(p: list[str]) -> int | None:
    tag = p[0]
    if tag in ("CALL", *ZONE_TAGS, *SOLVER_TAGS):
        return int(p[2])
    if tag == "XTRA":
        return int(p[2])
    return None


def filter_dump(
    src: pathlib.Path,
    dst: pathlib.Path,
    keep_model: Callable[[int], bool] | None = None,
    max_jacobian_iteration: int = 0,
) -> tuple[int, int]:
    """Copies a dump keeping selected models and early Jacobian iterations.

    Header, ``RUN``, ``DONE``, ``RESTART``, ``NAMES`` and ``EQNAMES`` lines
    are always kept. A record of a model for which ``keep_model`` is false
    is dropped, and so is an ``XTRA`` record of an iteration above
    ``max_jacobian_iteration`` (when that is positive).

    Args:
        src: Dump written by the engine.
        dst: Filtered dump (overwritten).
        keep_model: Predicate on model numbers, or ``None`` to keep all.
        max_jacobian_iteration: Highest iteration whose ``XTRA`` records
            are kept, or 0 to keep all.

    Returns:
        ``(lines_kept, lines_dropped)``.
    """
    kept = dropped = 0
    with (
        src.open("r", encoding="ascii") as fin,
        dst.open("w", encoding="ascii") as fout,
    ):
        for raw in fin:
            p = raw.split()
            keep = True
            if p:
                model = _record_model(p)
                if model is not None and keep_model is not None:
                    keep = keep_model(model)
                if (
                    keep
                    and p[0] == "XTRA"
                    and max_jacobian_iteration > 0
                    and int(p[3]) > max_jacobian_iteration
                ):
                    keep = False
            if keep:
                fout.write(raw)
                kept += 1
            else:
                dropped += 1
    return kept, dropped
