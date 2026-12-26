# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic frozen-engine outputs for capture tests (``#2219``).

Writes a step dump in the frozen engine's record layout and a MESA-style
history file whose every value follows a closed formula of (model, zone,
slot), so tests can check exact values and ordering after the dump has
gone through the manifest and the Rust loader. The layout is that of a
model with hydrodynamics and composition in the Newton system: five
structure variables (``lnd lnT lnR L v``), two species, three zones.

``python synthetic.py <dir>`` regenerates the committed snapshot in
``tests/fixtures/lab_capture/synthetic/``.
"""

from __future__ import annotations

import pathlib
import struct
import sys

VARIABLES = ["lnd", "lnT", "lnR", "L", "v", "h1", "he4"]
EQUATIONS = [
    "dlnd_dt",
    "dlnE_dt",
    "dlnR_dt",
    "equL",
    "dv_dt",
    "equ_h1",
    "equ_he4",
]
NVAR_HYDRO = 5
SPECIES = 2
NZ = 3
NVAR = len(VARIABLES)


def hx(x: float) -> str:
    """Upper-case 16-digit hex of a binary64."""
    return f"{struct.unpack('<Q', struct.pack('<d', x))[0]:016X}"


def state_value(model: int, zone: int, col: int) -> float:
    """``STATE`` value of 1-based ``zone`` and 0-based column ``col``."""
    if col < NVAR_HYDRO:
        return 100.0 * col + zone + model / 1024.0
    return 0.5 + zone / 64.0 + (col - NVAR_HYDRO) / 128.0


def dm_value(zone: int) -> float:
    """Cell mass (g) of 1-based ``zone``."""
    return 2.0**100 * zone


def aux_value(zone: int, col: int) -> float:
    """``AUX`` column ``col`` of 1-based ``zone``."""
    return 1000.0 + 10.0 * zone + col


def equ_value(model: int, zone: int, i: int) -> float:
    """Residual of 0-based equation ``i`` in 1-based ``zone``."""
    return -(zone + i / 16.0) - model / 4096.0


def jac_value(block: int, it: int, zone: int, i: int, j: int) -> float:
    """Jacobian entry; ``block`` 1 = lower, 2 = diagonal, 3 = upper;
    ``i``, ``j`` 1-based equation and variable."""
    return block * 10000.0 + it * 1000.0 + zone * 100.0 + i * 10.0 + j


def dt_value(model: int, call: int) -> float:
    """Time step (s) of a call; a retry halves it."""
    return 1000.0 * model * 0.5 ** (call - 1)


def age_yr(model: int) -> float:
    """History ``star_age`` (yr) at the end of ``model``."""
    return 1000.5 * model


def _line(tag: str, model: int, ints: list[int], vals: list[float]) -> str:
    parts = [tag, "1", str(model), *map(str, ints), *map(hx, vals)]
    return " ".join(parts)


def dump_lines(
    models: list[int],
    *,
    retry_model: int | None = None,
    every_call: bool = False,
    jacobian: bool = True,
    iterations: int = 2,
) -> list[str]:
    """Records of a dump window over ``models``.

    Args:
        models: Model numbers, in order.
        retry_model: Model whose first call fails and is retried.
        every_call: Per-zone records at every call.
        jacobian: Write ``XTRA JAC_*`` records for all zones.
        iterations: Newton iterations per call.

    Returns:
        Lines without newlines.
    """
    out = [
        f"# first_model: {models[0]}",
        f"# steps_per_star: {len(models)}",
        "# expected_stars: 1",
        "# occurrence: 1",
        "# stage: 1",
        "# restarts: recorded",
        "RUN",
    ]
    named = False
    for m in models:
        calls = 2 if m == retry_model else 1
        for call in range(1, calls + 1):
            if not named:
                out.append(
                    f"NAMES 1 {NVAR} {NVAR_HYDRO} {SPECIES} {NZ} "
                    + " ".join(VARIABLES)
                )
                out.append(f"EQNAMES 1 {NVAR} " + " ".join(EQUATIONS))
                named = True
            out.append(
                _line("CALL", m, [], [dt_value(m, call), 0.5, 0.75]) + " 2 3"
            )
            if call == 1 or every_call:
                width = NVAR_HYDRO + SPECIES
                for z in range(1, NZ + 1):
                    out.append(
                        _line(
                            "STATE",
                            m,
                            [z],
                            [state_value(m, z, c) for c in range(width)],
                        )
                    )
                    out.append(_line("DM", m, [z], [dm_value(z)]))
                    out.append(
                        _line(
                            "AUX", m, [z], [aux_value(z, c) for c in range(10)]
                        )
                    )
                    out.append(
                        _line(
                            "EQU",
                            m,
                            [z],
                            [equ_value(m, z, i) for i in range(NVAR)],
                        )
                    )
            for it in range(1, iterations + 1):
                if jacobian:
                    out.append(
                        f"XTRA SCALAR_gradT_excess_alpha {m} {it} 0 0 "
                        f"{hx(0.0)} {0.0:.16E}"
                    )
                    for z in range(1, NZ + 1):
                        for j in range(1, NVAR + 1):
                            for i in range(1, NVAR + 1):
                                for b, tag in ((1, "L"), (2, "D"), (3, "U")):
                                    if (b == 1 and z == 1) or (
                                        b == 3 and z == NZ
                                    ):
                                        continue
                                    v = jac_value(b, it, z, i, j)
                                    out.append(
                                        f"XTRA JAC_{tag} {m} {it} {i} {j} "
                                        f"{z} {hx(v)} {v:.16E}"
                                    )
                        out.append(
                            f"XTRA MLT_gradT {m} {it} 0 {z} {hx(0.4)} "
                            f"{0.4:.16E}"
                        )
                out.append(_line("CORR", m, [it], [1e-3, -2e-3]) + " 1 2")
                out.append(_line("NEWTON", m, [it], [1.0, 1.0, -1.0]))
                out.append(_line("FOLD", m, [it], [0.25]))
                out.append(_line("TRY", m, [it, 1], [1.0, 1.0, 0.1, 0.2]))
                out.append(_line("RESID", m, [it], [1.0, 0.5, 0.75]) + " 2 3")
    out.append("DONE")
    return out


def history_text(last_model: int, *, surf_avg_omega: float = 0.0) -> str:
    """MESA-layout history with rows for models ``1..last_model``."""
    cols = ["model_number", "num_zones", "star_age", "surf_avg_omega"]
    w = 40

    def row(vals: list[str]) -> str:
        return "".join(v.rjust(w) for v in vals)

    lines = [
        row(["1", "2"]),
        row(["version_number", "compiler"]),
        row(['"r26.4.1"', '"synthetic"']),
        "",
        row([str(i + 1) for i in range(len(cols))]),
        row(cols),
    ]
    for m in range(1, last_model + 1):
        lines.append(
            row(
                [
                    str(m),
                    str(NZ),
                    f"{age_yr(m):.16E}",
                    f"{surf_avg_omega:.16E}",
                ]
            )
        )
    return "\n".join(lines) + "\n"


def write_fixture(snapshot: pathlib.Path) -> None:
    """Writes the committed synthetic snapshot into ``snapshot``.

    Uses the capture library's own assembly, so the committed manifest is
    exactly what ``python -m spyres.lab.capture`` writes for this dump.
    """
    from spyres.lab.capture.plan import STEPDUMP_RAW, TRACE_DIR
    from spyres.lab.capture.recipe import Target, Window
    from spyres.lab.capture.runner import assemble

    target = Target(
        name="synthetic",
        suite="star",
        case="synthetic_case",
        part=1,
        part_inlist="inlist_synthetic_header",
        nvar=NVAR,
        op_split_burn=False,
        rotation=False,
        consumers=("I0.9 tests",),
        windows=(),
    )
    window = Window(
        label="m7-8",
        models=(7, 8),
        jacobian_zones="1:100000",
        notes="synthetic",
    )
    snapshot.mkdir(parents=True, exist_ok=True)
    raw = snapshot / STEPDUMP_RAW
    raw.write_text(
        "\n".join(dump_lines([7, 8], retry_model=8)) + "\n", encoding="ascii"
    )
    logs = snapshot / TRACE_DIR / "LOGS"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "history.data").write_text(history_text(8), encoding="ascii")
    env = {
        "SPYRES_STEPDUMP": str(raw),
        "SPYRES_STEPDUMP_FIRST": "7",
        "SPYRES_STEPDUMP_STEPS": "2",
        "SPYRES_STEPDUMP_STAGE": "1",
        "SPYRES_STEPDUMP_OCCURRENCE": "1",
        "SPYRES_STEPDUMP_NSTARS": "1",
        "SPYRES_STEPDUMP_XTRA_JAC_ZONES": "1:100000",
    }
    engine = {
        "name": "mesa-26.4.1",
        "version": "0.2.0",
        "version_line": "0.2.0 (synthetic fixture)",
        "commit": "synthetic-fixture",
        "command": ["spyres"],
        "numerics_mode": "strict",
    }
    assemble(
        snapshot,
        target,
        window,
        engine=engine,
        env=env,
        created_at="2026-12-24T00:00:00.000000Z",
    )
    raw.unlink()


if __name__ == "__main__":
    write_fixture(pathlib.Path(sys.argv[1]))
