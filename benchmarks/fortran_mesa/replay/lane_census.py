#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Census of MESA auto-diff lanes that SPYRES's ``StarAdOrder1`` lacks.

MESA's ``auto_diff_real_star_order1`` carries 33 derivative lanes
(``star_data_def.inc:255-288``); SPYRES keeps 24 (``star_ad.rs``
``MESA_LANE``) and has no slot for ``jrot`` (lanes 25-27) or ``xtra1``,
``xtra2`` (28-33). This tallies, from state captures made by
``state_patch.py``:

* per wrapped routine and case, the exit records whose auto-diff outputs
  (fields the routine may write) hold a nonzero value in a lane without a
  slot, and, as ``<field> (changed)``, those where that lane differs from
  the entry record's value of the field;
* per equation and case, the ``LANES`` records (one per residual that
  ``unpack_residual_partials`` turns into Jacobian rows): how many hold a
  nonzero lane without a slot, and how many of those reach the Jacobian.
  ``unpack_residual_partials`` copies the ``jrot`` lanes into the rows only
  when ``i_j_rot /= 0`` and never copies the ``xtra`` lanes
  (``star_utils.f90:1617-1670``).

Usage::

    python lane_census.py <capture.replay>...
"""

from __future__ import annotations

import argparse
import collections
import pathlib

NO_SLOT = range(25, 34)
JROT = range(25, 28)
EQNS = (
    "i_dlnd_dt",
    "i_dv_dt",
    "i_du_dt",
    "i_equL",
    "i_dlnE_dt",
    "i_dlnR_dt",
    "i_dalpha_RTI_dt",
    "i_detrb_dt",
    "i_equ_Hp",
    "i_equ_w_div_wc",
)


def lanes(token: str) -> dict[int, str]:
    """Nonzero derivative lanes of an ``fm_put_a`` token, by lane."""
    out = {}
    for part in token.split("/")[1:]:
        lane, _, bits = part.partition(":")
        out[int(lane)] = bits
    return out


def no_slot(token: str) -> dict[int, str]:
    """The nonzero lanes of ``token`` without a SPYRES slot (``-0.0`` is
    zero, as in the replay's ``ad_bits``)."""
    return {
        k: v
        for k, v in lanes(token).items()
        if k in NO_SLOT and int(v, 16) & ~(1 << 63)
    }


def census(
    path: pathlib.Path,
) -> tuple[collections.Counter[tuple[str, ...]], dict[str, list[int]]]:
    """``(routine writes, equation tallies)`` of one capture.

    Routine writes count ``(routine, field)`` exit values with a nonzero
    no-slot lane (``field (changed)`` when it differs from the entry),
    plus ``(routine, "*calls")``. Equation tallies map an
    equation name to ``[residuals, with a no-slot lane, reaching the
    Jacobian]``.
    """
    schemas: dict[str, list[tuple[str, str]]] = {}
    entries: dict[tuple[str, str], dict[str, str]] = {}
    writes: collections.Counter[tuple[str, ...]] = collections.Counter()
    eqns: dict[str, list[int]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            tok = line.rstrip("\n").split(" ")
            tag = tok[0]
            if tag == "SCHEMA":
                schemas[tok[1]] = [
                    (t.rpartition(":")[0], t.rpartition(":")[2])
                    for t in tok[2:]
                ]
                continue
            schema = schemas.get(tag)
            if schema is None:
                continue
            rec = {n: v for (n, _), v in zip(schema, tok[1:], strict=True)}
            types = dict(schema)
            if tag.startswith("SIN_"):
                entries[(tag[4:], rec["seq"])] = rec
            elif tag.startswith("SOUT_"):
                fam = tag[5:]
                sin = entries.pop((fam, rec["seq"]), {})
                writes[(fam, "*calls")] += 1
                for name, value in rec.items():
                    if types.get(name) != "a":
                        continue
                    lost = no_slot(value)
                    if lost:
                        writes[(fam, name)] += 1
                        if lost != no_slot(sin.get(name, "")):
                            writes[(fam, name + " (changed)")] += 1
            elif tag == "LANES":
                i_eqn = rec["i_eqn"]
                names = [e for e in EQNS if rec.get(e) == i_eqn]
                name = "/".join(names) or f"eqn {i_eqn}"
                if rec["k"] == "1":
                    name += " (k=1)"
                lost = no_slot(rec["residual"])
                used = int(rec["i_j_rot"]) != 0 and any(k in JROT for k in lost)
                t = eqns.setdefault(name, [0, 0, 0])
                t[0] += 1
                t[1] += bool(lost)
                t[2] += used
    return writes, eqns


def main(argv: list[str] | None = None) -> None:
    """Prints both tallies for every capture."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("captures", nargs="+", type=pathlib.Path)
    args = ap.parse_args(argv)
    print("case\troutine\tcalls\tfield\twritten_no_slot_lane")
    eq_rows = []
    for path in args.captures:
        case = path.stem
        writes, eqns = census(path)
        calls = {f: n for (f, x), n in writes.items() if x == "*calls"}
        for fam in sorted(calls):
            fields = sorted(
                (x, n)
                for (f, x), n in writes.items()
                if f == fam and x != "*calls"
            )
            for field, n in fields or [("-", 0)]:
                print(f"{case}\t{fam}\t{calls[fam]}\t{field}\t{n}")
        eq_rows += [(case, e, *t) for e, t in sorted(eqns.items())]
    print()
    print("case\tequation\tresiduals\twith_no_slot_lane\treaching_jacobian")
    for row in eq_rows:
        print("\t".join(str(x) for x in row))


if __name__ == "__main__":
    main()
