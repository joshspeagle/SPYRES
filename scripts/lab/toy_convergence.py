# SPDX-License-Identifier: GPL-3.0-or-later
"""Observed convergence orders of the toy-star baseline (I0.11, #2221).

Reads a resolution ladder written by ``spyres-lab toy converge`` (one run
directory ``c<coeff>`` per coefficient, each with ``LOGS/history.data`` and
``run.json``), extracts every observable of a toy note with the drift
scorer's extractor (``spyres.lab.drift``), and reports per observable:

* the value at every level;
* the error of every coarser level against the finest one (the
  self-converged reference) and the observed order between successive
  levels, ``p = ln(e_i / e_{i+1}) / ln(c_i / c_{i+1})``;
* the three-point Richardson order of the three finest levels,
  ``p_R = ln(|v_1 - v_2| / |v_2 - v_3|) / ln(r)`` for a constant ratio
  ``r = c_1 / c_2 = c_2 / c_3``, the Richardson extrapolate
  ``v_inf = v_3 + (v_3 - v_2) / (r^p_R - 1)`` and with it an estimate of
  the reference's own error ``|v_inf - v_3|``;
* the uncertainty of the order of the two coarsest levels against the
  reference: the range of ``p`` when the reference moves by its own
  estimated error in either direction.

Usage::

    python scripts/lab/toy_convergence.py --note NOTE.toml --ladder DIR \\
        [--json-out PATH] [--md-out PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

from spyres.lab.drift import extract, spec


def _levels(ladder: pathlib.Path) -> list[tuple[float, pathlib.Path]]:
    """Return ``(coefficient, run_dir)`` pairs, coarsest first."""
    out: list[tuple[float, pathlib.Path]] = []
    for d in ladder.iterdir():
        if d.is_dir() and d.name.startswith("c"):
            try:
                out.append((float(d.name[1:]), d))
            except ValueError:
                continue
    out.sort(key=lambda t: -t[0])
    return out


def _order(e_coarse: float, e_fine: float, ratio: float) -> float | None:
    """Observed order from two errors at coefficient ratio ``ratio``."""
    if e_coarse <= 0.0 or e_fine <= 0.0 or ratio <= 1.0:
        return None
    return math.log(e_coarse / e_fine) / math.log(ratio)


def analyse(note: spec.Note, ladder: pathlib.Path) -> dict[str, Any]:
    """Extract the ladder and compute the orders.

    Args:
        note: Toy note with one window.
        ladder: Directory holding ``c<coeff>`` run directories.

    Returns:
        JSON-ready record: levels (coefficient, cost) and, per observable,
        values, errors against the reference, orders and uncertainties.

    Raises:
        ValueError: If the ladder has fewer than three levels or an
            observable cannot be extracted at some level.
    """
    levels = _levels(ladder)
    if len(levels) < 3:
        raise ValueError(f"{ladder}: need at least three ladder levels")
    window = note.windows[0].id
    extractions = [extract.extract_window(note, window, d) for _, d in levels]
    coeffs = [c for c, _ in levels]
    level_rows = []
    for (c, d), ex in zip(levels, extractions, strict=True):
        meta = ex.run_meta
        level_rows.append(
            {
                "coeff": c,
                "run": d.name,
                "termination_code": ex.termination_code,
                "steps": meta.get("steps"),
                "final_zones": meta.get("final_zones"),
                "wall_s": meta.get("wall_s"),
                "zone_iterations": meta.get("zone_iterations"),
            }
        )
    observables: dict[str, Any] = {}
    for obs in note.observables_in(window):
        vals: list[float] = []
        for ex in extractions:
            got = ex.values[obs.name]
            if got.value is None:
                raise ValueError(f"{obs.name}: not extracted ({got.reason})")
            vals.append(got.value)
        ref = vals[-1]
        errs = [abs(v - ref) for v in vals[:-1]]
        orders = [
            _order(errs[i], errs[i + 1], coeffs[i] / coeffs[i + 1])
            for i in range(len(errs) - 1)
        ]
        v1, v2, v3 = vals[-3:]
        r12, r23 = coeffs[-3] / coeffs[-2], coeffs[-2] / coeffs[-1]
        p_rich = None
        v_inf = None
        ref_err = None
        if abs(r12 - r23) < 1e-12 * r23:
            p_rich = _order(abs(v1 - v2), abs(v2 - v3), r23)
            if p_rich is not None and p_rich > 0.0:
                v_inf = v3 + (v3 - v2) / (r23**p_rich - 1.0)
                ref_err = abs(v_inf - v3)
        p_range = None
        if ref_err is not None and len(vals) >= 3:
            ps = []
            for shift in (-ref_err, ref_err):
                e0 = abs(vals[0] - (ref + shift))
                e1 = abs(vals[1] - (ref + shift))
                p = _order(e0, e1, coeffs[0] / coeffs[1])
                if p is not None:
                    ps.append(p)
            if len(ps) == 2:
                p_range = [min(ps), max(ps)]
        observables[obs.name] = {
            "units": obs.units,
            "values": vals,
            "errors_vs_reference": errs,
            "orders_vs_reference": orders,
            "richardson_order": p_rich,
            "richardson_extrapolate": v_inf,
            "reference_error_estimate": ref_err,
            "order_range_coarsest_pair": p_range,
        }
    return {
        "schema": "spyres-toy-convergence/1",
        "note": note.canary,
        "levels": level_rows,
        "observables": observables,
    }


def _fmt(x: float | None, spec_: str = ".3g") -> str:
    return "n/a" if x is None else format(x, spec_)


def render_md(rec: dict[str, Any]) -> str:
    """Render the record as a Markdown section."""
    lines = [f"### {rec['note']}", ""]
    lines.append("| level | coeff | steps | zones at end | wall (s) |")
    lines.append("| :-- | --: | --: | --: | --: |")
    for lv in rec["levels"]:
        lines.append(
            f"| {lv['run']} | {lv['coeff']:g} | {lv['steps']} | "
            f"{lv['final_zones']} | {_fmt(lv['wall_s'], '.1f')} |"
        )
    lines.append("")
    lines.append(
        "| observable | reference | errors vs reference (coarse to fine) "
        "| orders vs reference | Richardson order | reference error "
        "| order range |"
    )
    lines.append("| :-- | --: | :-- | :-- | --: | --: | :-- |")
    for name, o in rec["observables"].items():
        errs = ", ".join(_fmt(e, ".2e") for e in o["errors_vs_reference"])
        ords = ", ".join(_fmt(p, ".2f") for p in o["orders_vs_reference"])
        rng = o["order_range_coarsest_pair"]
        rng_s = "n/a" if rng is None else f"{rng[0]:.2f} to {rng[1]:.2f}"
        lines.append(
            f"| {name} ({o['units']}) | {o['values'][-1]:.8g} | {errs} | "
            f"{ords} | {_fmt(o['richardson_order'], '.2f')} | "
            f"{_fmt(o['reference_error_estimate'], '.2e')} | {rng_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--note", required=True, type=pathlib.Path)
    ap.add_argument("--ladder", required=True, type=pathlib.Path)
    ap.add_argument("--json-out", type=pathlib.Path)
    ap.add_argument("--md-out", type=pathlib.Path)
    args = ap.parse_args(argv)
    note = spec.load_note(args.note)
    try:
        rec = analyse(note, args.ladder)
    except ValueError as exc:
        print(f"toy_convergence: {exc}", file=sys.stderr)
        return 1
    md = render_md(rec)
    if args.json_out:
        args.json_out.write_text(json.dumps(rec, indent=2) + "\n")
    if args.md_out:
        args.md_out.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
