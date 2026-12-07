# SPDX-License-Identifier: GPL-3.0-or-later
"""SPYRES's per-stage run counters beside MESA's ``testhub.yml`` counters.

MESA's test suite writes one counter block per inlist to ``testhub.yml``
(``star/job/test_suite_extras.inc:16-57``): ``model_number``, ``star_age``,
``num_retries`` and ``log_rel_run_E_err`` from the star, then the per-part
counters ``steps``, ``retries``, ``redos``, ``solver_calls_made``,
``solver_calls_failed`` and ``solver_iterations``. #1279 commits
them, as ``benchmarks/history_harness/mesa_testhub_26_4_1.json``.

SPYRES reports, for each ``star`` stage it runs, the counters it keeps
with the same definition (:data:`SHARED_COUNTERS`). They are of two kinds
on both sides:

* Carried in the saved model (``test_suite_extras.inc:37-41``: "these
  quantities can be cumulative as they are stored in saved models"):

  * ``model_number``: the model number at the end of the stage
    (``s% model_number``). A stage that loads a ``.mod`` continues its
    model number (``star/private/read_model.f90:281-288``; SPYRES
    ``model_io.rs:348-353, 578``) unless ``set_initial_model_number``
    (default ``.false.``) resets it (``star/job/run_star_support.f90:
    2003-2007``; SPYRES ``star_job_init.rs:844``).
  * ``num_retries``: ``s% num_retries``. It is read from the ``.mod``
    (``read_model.f90:288``; SPYRES ``model_io.rs:425-430``) and then
    reset to ``initial_number_retries`` (``0``) by
    ``set_initial_number_retries``, which defaults to ``.true.``
    (``run_star_support.f90:2009-2012``; SPYRES ``model_io.rs:570-578``,
    ``star_job_init.rs:850``), so it counts the stage's own retries unless
    the stage sets it ``.false.`` and continues the loaded count. A relax
    saves and restores it (``star/private/relax.f90:4030, 4244``).

* Not in the saved model, so counted from zero for each stage: MESA runs
  each ``do_one`` in a new process (``alloc_star_data`` ->
  ``set_starting_star_data``, ``star/private/init.f90:407, 489-500``) and
  SPYRES builds each stage's model anew
  (``run_test_suite_case_with_extras``):

  * ``solver_iterations``: ``s% total_num_solver_iterations``, one per
    Newton iteration of the structure solve
    (``star/private/star_solver.f90:339``, added up in
    ``struct_burn_mix.f90:55-56, 175-176``), relax steps included; for
    ``RSP`` the iterations the ``RSP`` step reports. MESA does not count
    an iteration that leaves on a failed ``solver_test_partials``
    (``star_solver.f90:333-337``, before the increment at ``:339``);
    SPYRES has no such exit. ``solver_test_partials`` is a debugging
    aid that fails only with its own debug controls set, so the
    difference does not arise in a test-suite run.
  * ``solver_calls_made``: ``s% total_num_solver_calls_made``, one per
    call of ``do_struct_burn_mix`` that reaches the solver
    (``struct_burn_mix.f90:177``). SPYRES counts one per
    ``solve_henyey_step`` call, which ``do_struct_burn_mix`` makes once.
    One case differs: a call with ``dt <= 0`` is counted by MESA, whose
    ``do_solver_converge`` then returns without solving
    (``struct_burn_mix.f90:377-379``), and is not counted by SPYRES,
    whose ``solve_henyey_step`` returns before counting. Not reported for
    an ``RSP`` stage: MESA counts each ``RSP`` step as a solver call
    (``struct_burn_mix.f90:57``), SPYRES's ``RSP`` step does not.

The counters MESA writes that SPYRES does not report
(:data:`MESA_ONLY_COUNTERS`) are shown from MESA's side only:

* ``steps`` (``total_steps_finished``), ``retries`` (``total_step_retries``)
  and ``redos`` (``total_step_redos``) count the results of
  ``do_evolve_step_part1`` and ``do_evolve_step_part2``
  (``star/private/evolve.f90:71-82, 483-493``): ``steps`` counts relax
  steps and a step whose timestep pick then retries, and ``retries`` does
  not count a retry asked by the timestep pick. SPYRES's step does not
  follow MESA's two-part split, and it keeps no counter with these
  definitions; its stage step and retry totals count other things.
* ``solver_calls_failed`` needs a count of converged solver calls
  (``total_num_solver_calls_converged``), which SPYRES does not keep.
* ``runtime_minutes`` is a wall time (``case_timings.toml`` records wall
  times), ``star_age`` and ``log_rel_run_E_err`` are not in the committed
  table, and the ``extra_testhub`` values are written by each case's own
  ``run_star_extras.f90``, which SPYRES does not call.

Only ``star`` cases report counters. A SPYRES stage is paired with MESA's
first unused inlist line of the same inlist name; an inlist line with more
than one block (a multi-star run's copies) is not compared.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.testing.harness import case_manifest

__all__ = [
    "MESA_ONLY_COUNTERS",
    "SHARED_COUNTERS",
    "MesaTesthubTable",
    "StageCounterPair",
    "StageCounters",
    "counters_from_dicts",
    "counters_from_report",
    "counters_to_dicts",
    "counters_to_report",
    "load_mesa_testhub",
    "pair_stages",
]

#: Counters SPYRES reports with MESA's definition, in table order.
SHARED_COUNTERS: tuple[str, ...] = (
    "model_number",
    "num_retries",
    "solver_calls_made",
    "solver_iterations",
)
#: Per-part counters MESA writes that SPYRES does not report.
MESA_ONLY_COUNTERS: tuple[str, ...] = (
    "steps",
    "retries",
    "redos",
    "solver_calls_failed",
)

#: MESA's counter blocks of each case, grouped by inlist line.
MesaTesthubTable = dict[
    tuple[str, str], tuple[tuple[Mapping[str, Any], ...], ...]
]

_DATA = (
    pathlib.Path("benchmarks") / "history_harness" / "mesa_testhub_26_4_1.json"
)


@dataclasses.dataclass(frozen=True)
class StageCounters:
    """SPYRES's counters at the end of one stage.

    Attributes:
        inlist: Inlist file the stage ran (the ``do_one`` argument).
        model_number: Model number at the end of the stage.
        num_retries: ``num_retries`` at the end of the stage.
        solver_iterations: Newton iterations of the stage.
        solver_calls_made: Structure-solver calls of the stage, or ``None``
            for an ``RSP`` stage.
    """

    inlist: str
    model_number: int
    num_retries: int
    solver_iterations: int
    solver_calls_made: int | None

    def as_dict(self) -> dict[str, int | None]:
        """Return the counters keyed by their ``testhub.yml`` names."""
        return {name: getattr(self, name) for name in SHARED_COUNTERS}


@dataclasses.dataclass(frozen=True)
class StageCounterPair:
    """One SPYRES stage and the MESA ``testhub.yml`` block it pairs with.

    Attributes:
        run: SPYRES's counters.
        mesa: MESA's block (``mesa_testhub_26_4_1.json`` fields), or ``None``.
        note: Why no MESA block is paired, when ``mesa`` is ``None``.
    """

    run: StageCounters
    mesa: Mapping[str, Any] | None
    note: str = ""

    def differences(self) -> tuple[str, ...]:
        """Return the shared counters whose values differ from MESA's.

        A counter either side does not have is not compared.
        """
        if self.mesa is None:
            return ()
        out = []
        for name in SHARED_COUNTERS:
            ours, theirs = getattr(self.run, name), self.mesa.get(name)
            if ours is not None and theirs is not None and ours != theirs:
                out.append(name)
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form written to ``case_result`` rows."""
        out: dict[str, Any] = {
            "inlist": self.run.inlist,
            "spyres": self.run.as_dict(),
            "mesa": (
                None
                if self.mesa is None
                else {
                    name: self.mesa.get(name)
                    for name in SHARED_COUNTERS + MESA_ONLY_COUNTERS
                }
            ),
        }
        if self.mesa is not None:
            out["differs"] = list(self.differences())
        if self.note:
            out["note"] = self.note
        return out


def counters_from_report(rep: Mapping[str, Any]) -> tuple[StageCounters, ...]:
    """Read the per-stage counters of a ``star`` trace report.

    Args:
        rep: Report of ``trace_star_case`` (``stages[*]``).

    Returns:
        One entry per stage that ran its evolve loop (a stage stopped in
        its setup reports no counters and is skipped).
    """
    out = []
    for st in rep.get("stages", ()):
        if "num_retries" not in st or "model_number" not in st:
            continue
        calls = st.get("total_num_solver_calls")
        out.append(
            StageCounters(
                inlist=str(st.get("inlist_name", "")),
                model_number=int(st["model_number"]),
                num_retries=int(st["num_retries"]),
                solver_iterations=int(st["total_num_solver_iterations"]),
                solver_calls_made=None if calls is None else int(calls),
            )
        )
    return tuple(out)


def counters_to_report(
    counters: Sequence[StageCounters],
) -> list[dict[str, Any]]:
    """Return ``counters`` as the ``stages`` entries of a trace report.

    The trace worker writes them to its result file, which the harness
    reads back with ``counters_from_report({"stages": ...})``.
    """
    return [
        {
            "inlist_name": c.inlist,
            "model_number": c.model_number,
            "num_retries": c.num_retries,
            "total_num_solver_iterations": c.solver_iterations,
            "total_num_solver_calls": c.solver_calls_made,
        }
        for c in counters
    ]


def counters_to_dicts(
    counters: Sequence[StageCounters],
) -> list[dict[str, Any]]:
    """Return ``counters`` as JSON objects (see :func:`counters_from_dicts`)."""
    return [{"inlist": c.inlist, **c.as_dict()} for c in counters]


def counters_from_dicts(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[StageCounters, ...]:
    """Rebuild counters from :func:`counters_to_dicts` or stored row output.

    Args:
        rows: Objects with ``inlist`` and the shared counters, either flat
            or under a ``spyres`` key (``StageCounterPair.to_dict``).

    Returns:
        The counters, in order.
    """
    out = []
    for row in rows:
        vals = row.get("spyres", row.get("flexmesa", row))
        calls = vals.get("solver_calls_made")
        out.append(
            StageCounters(
                inlist=str(row["inlist"]),
                model_number=int(vals["model_number"]),
                num_retries=int(vals["num_retries"]),
                solver_iterations=int(vals["solver_iterations"]),
                solver_calls_made=None if calls is None else int(calls),
            )
        )
    return tuple(out)


def load_mesa_testhub(path: pathlib.Path | None = None) -> MesaTesthubTable:
    """Read MESA's counter blocks grouped by inlist line.

    Args:
        path: Optional path of ``mesa_testhub_26_4_1.json`` (default: the
            committed file).

    Returns:
        ``{(suite, case): inlist lines}``, each line the blocks MESA wrote
        under it (``block`` 1, 2, ...); empty when the file is absent.
    """
    src = path or case_manifest.repo_root() / _DATA
    if not src.is_file():
        return {}
    raw = json.loads(src.read_text(encoding="utf-8"))
    out: MesaTesthubTable = {}
    for label, row in raw["cases"].items():
        suite, _, case = label.partition("/")
        lines: list[list[Mapping[str, Any]]] = []
        for block in row.get("inlists", ()):
            if int(block.get("block", 1)) == 1 or not lines:
                lines.append([])
            lines[-1].append(block)
        out[(suite, case)] = tuple(tuple(line) for line in lines)
    return out


def pair_stages(
    counters: Sequence[StageCounters],
    mesa_lines: Sequence[Sequence[Mapping[str, Any]]],
) -> tuple[StageCounterPair, ...]:
    """Pair each SPYRES stage with MESA's block of the same inlist.

    Args:
        counters: SPYRES's stages, in run order.
        mesa_lines: MESA's inlist lines (:func:`load_mesa_testhub`).

    Returns:
        One pair per SPYRES stage. A stage is paired with the first MESA
        inlist line after the previous pairing whose inlist name is the
        same; a line with more than one block, or a block MESA did not
        finish writing, is not paired.
    """
    pairs = []
    pos = 0
    for run in counters:
        idx = next(
            (
                i
                for i in range(pos, len(mesa_lines))
                if mesa_lines[i]
                and mesa_lines[i][0].get("inlist") == run.inlist
            ),
            None,
        )
        if idx is None:
            pairs.append(
                StageCounterPair(run, None, "no MESA block for this inlist")
            )
            continue
        pos = idx + 1
        line = mesa_lines[idx]
        if len(line) > 1:
            pairs.append(
                StageCounterPair(
                    run, None, f"MESA wrote {len(line)} blocks for this inlist"
                )
            )
        elif not line[0].get("complete", True):
            pairs.append(
                StageCounterPair(
                    run, None, "MESA did not finish writing its block"
                )
            )
        else:
            pairs.append(StageCounterPair(run, line[0]))
    return tuple(pairs)
