#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the compact GYRE input models used by the R2 oracle driver (#1572).

Each primary fixture is a point subset of one MESA 26.4.1 ``pulse_tap``
capture (``runs/<suite>/<case>/pulse_tap/models/gyre_eval_*.gyre`` in the
``mesa_histories`` data bundle): the exact ``set_model`` input MESA passed
to GYRE in that test case. Every ``stride``-th point is kept, plus the
first and the last, and the decimal text of each kept line is copied
unchanged (``1PE26.16``, which a list-directed read turns back into the
same bits). Only the point index ``k`` is renumbered and the point count
in the header is replaced.

Derived fixtures exercise multi-segment matching (repeating one interior
point to split the model into two segments), schema versions 1, 19 and
120, and a WOLF-format ``deps_file``.

Usage::

    python3 make_fixtures.py --histories <mesa_histories bundle root>
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

# (fixture name, suite/case, capture file, target number of points)
FIXTURES: list[tuple[str, str, str, int]] = [
    ("bcep", "star/gyre_in_mesa_bcep", "gyre_eval_000001_step_0000002.gyre", 150),
    ("envelope", "star/gyre_in_mesa_envelope", "gyre_eval_000001_step_0000935.gyre", 144),
    ("ms", "star/gyre_in_mesa_ms", "gyre_eval_000001_step_0000002.gyre", 135),
    ("rsg", "star/gyre_in_mesa_rsg", "gyre_eval_000001_step_0000002.gyre", 152),
    ("spb", "star/gyre_in_mesa_spb", "gyre_eval_000001_step_0000002.gyre", 145),
    ("wd", "star/gyre_in_mesa_wd", "gyre_eval_000001_step_0001100.gyre", 154),
    ("rsp", "star/rsp_gyre", "gyre_eval_000001_step_0000001.gyre", 149),
    ("astero", "astero/astero_gyre", "gyre_eval_000001_step_0000050.gyre", 146),
    ("fff", "astero/fast_from_file", "gyre_eval_000001_step_0000216.gyre", 126),
]


def subset(lines: list[str], target: int) -> list[str]:
    """Return every stride-th data line plus the first and the last."""
    n = len(lines)
    stride = max(1, -(-n // target))
    keep = sorted(set(range(0, n, stride)) | {0, n - 1})
    return [lines[i] for i in keep]


def format_gyre(head_vals: list[str], version: str, data_rows: list[list[str]]) -> str:
    """Format a `.gyre` model table with renumbered 1-based point indices."""
    rows = [
        f"{k:6d} " + " ".join(f"{v:>26s}" for v in cols)
        for k, cols in enumerate(data_rows, start=1)
    ]
    header = f"{len(data_rows):6d} " + " ".join(f"{v:>26s}" for v in head_vals)
    header += f" {version:>6s}"
    return "\n".join([header, *rows]) + "\n"


def main() -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--histories", type=pathlib.Path, required=True)
    ns = ap.parse_args()
    out = HERE / "fixtures"
    out.mkdir(exist_ok=True)
    parsed: dict[str, tuple[list[str], str, list[list[str]]]] = {}
    for name, case, capture, target in FIXTURES:
        src = ns.histories / "runs" / case / "pulse_tap" / "models" / capture
        text = src.read_text().splitlines()
        head = text[0].split()
        n = int(head[0])
        kept = subset(text[1 : 1 + n], target)
        cols = [ln.split()[1:] for ln in kept]
        parsed[name] = (head[1:4], head[4], cols)
        (out / f"{name}.gyre").write_text(format_gyre(head[1:4], head[4], cols))
        print(f"{name}: {n} -> {len(kept)} points ({case}/{capture})")

    # Two-segment variants: duplicate an interior point at the same radius to
    # exercise *_match_m segment boundaries in rad, ad and nad.
    for base in ("ms", "spb"):
        hvals, ver, cols = parsed[base]
        mid = len(cols) // 2
        row_b = list(cols[mid])
        # Perturb density/Brunt jump slightly at the right side of the match
        # so match conditions see non-trivial discontinuous coefficients.
        row_b[5] = f"{float(row_b[5]) * 1.05:26.16E}".strip()
        row_b[7] = f"{float(row_b[7]) * 0.90:26.16E}".strip()
        seg_cols = cols[: mid + 1] + [row_b] + cols[mid + 1 :]
        (out / f"{base}_seg.gyre").write_text(format_gyre(hvals, ver, seg_cols))
        print(f"{base}_seg: 2 segments ({len(seg_cols)} points)")

    # Schema version 120 (19 columns: inserts eps_grav before Omega_rot)
    hvals, _ver, cols = parsed["ms"]
    v120_cols = [
        r[:17] + [f"{1.0e2 * ((k + 1) / len(cols)):26.16E}".strip(), f"{1.0e-6:26.16E}".strip()]
        for k, r in enumerate(cols)
    ]
    (out / "ms_v120.gyre").write_text(format_gyre(hvals, "120", v120_cols))

    # Schema versions 19 and 1 (18 columns, compact 16-point subsets)
    m_star = float(hvals[0])
    sub = cols[1::8][:15] + [cols[-2]]
    v019_cols = []
    v001_cols = []
    for r in sub:
        m_r = min(float(r[1]), 0.9999 * m_star)
        q_ratio = f"{m_r / (m_star - m_r):26.16E}".strip()
        v019_cols.append([r[0], q_ratio, *r[2:]])
        # v0.01: col 9 = cp, col 10 = chi_T, col 11 = chi_rho, col 12 = Gamma_1
        gam1 = float(r[8])
        ups_t = float(r[10])
        nab_ad = float(r[9])
        p_val = float(r[3])
        rho_val = float(r[5])
        t_val = float(r[4])
        chi_t = p_val * ups_t / (rho_val * t_val * nab_ad)
        cp = chi_t  # Gamma_1*chi_T/cp == Gamma_1
        chi_rho = ups_t * gam1
        v001_cols.append(
            [
                r[0],
                q_ratio,
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                r[7],
                f"{cp:26.16E}".strip(),
                f"{chi_t:26.16E}".strip(),
                f"{chi_rho:26.16E}".strip(),
                f"{gam1:26.16E}".strip(),
                *r[11:17],
            ]
        )
    (out / "ms_v019.gyre").write_text(format_gyre(hvals, "19", v019_cols))
    (out / "ms_v001.gyre").write_text(format_gyre(hvals, "1", v001_cols))

    # WOLF deps_file fixture (period[s], A_norm, B_norm, A_phase, B_phase)
    (out / "wolf_deps.dat").write_text(
        "period  A_norm  B_norm  A_phase  B_phase\n"
        "5.0E+01  1.10E+00  4.20E+00  1.50E-01  3.00E-01\n"
        "2.0E+02  1.25E+00  4.50E+00  2.20E-01  3.50E-01\n"
        "5.0E+02  1.40E+00  4.80E+00  3.10E-01  4.00E-01\n"
        "1.5E+03  1.55E+00  5.10E+00  4.00E-01  4.50E-01\n"
        "5.0E+03  1.70E+00  5.40E+00  5.00E-01  5.00E-01\n"
    )
    print("wrote ms_v120.gyre, ms_v019.gyre, ms_v001.gyre, wolf_deps.dat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
