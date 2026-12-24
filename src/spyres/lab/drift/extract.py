# SPDX-License-Identifier: GPL-3.0-or-later
"""Extract science-target observables from one run directory.

A run directory has the layout of a stored MESA ``26.4.1`` reference run
(``runs/<suite>/<case>/`` in ``mesa-histories-v4``) or of a harness run:
history files at the paths the note's window names (``LOGS/history.data``,
``binary_history.data``, ...), optionally ``stage_logs/part_NN_<inlist>/``
per-part histories, ``testhub.yml``, and one of ``run.json``,
``case_result.json`` or ``result.json`` carrying the termination code.

Clock location (``#2216``): a crossing clock is the first row ``i`` after
its start row with the clock quantity past the value (``<=`` for falling,
``>=`` for rising) while row ``i - 1`` is not. The crossing is placed at
the fraction ``t`` of the step from row ``i - 1`` to row ``i`` at which
the clock quantity, linearly interpolated in the clock's ``interp`` space
(``linear`` or ``log10``), equals the value; ``log10`` falls back to
``linear`` when either bracketing value or the target is not positive.
An ``event`` observable is then the quantity linearly interpolated in
``t`` between the two rows, so its location error is at most one step.
This first-crossing rule equals the crossing of the clock's running
extremum for every row search, so small excursions after the crossing do
not move it.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from spyres.lab.drift import expr
from spyres.lab.drift import spec as _spec

__all__ = [
    "ClockHit",
    "Extracted",
    "WindowExtraction",
    "extract_window",
    "read_history",
    "read_termination",
    "read_testhub_extras",
]

type _Cols = dict[str, npt.NDArray[np.float64]]

TERMINATION_FILES = ("run.json", "case_result.json", "result.json")
"""Files searched, in order, for a ``termination_code`` key."""


@dataclasses.dataclass(frozen=True)
class ClockHit:
    """Where a clock reads its value.

    Attributes:
        lo: Lower bracketing row (0-based).
        hi: Upper bracketing row; equals ``lo`` for ``start``/``end``.
        frac: Fraction of the step from ``lo`` to ``hi``, in ``[0, 1]``.
    """

    lo: int
    hi: int
    frac: float


@dataclasses.dataclass(frozen=True)
class Extracted:
    """One extracted observable.

    Attributes:
        name: Observable name.
        value: Value in the note's units, or ``None`` when unavailable.
        reason: Why the value is unavailable; empty when it exists.
        rows: Bracketing ``model_number`` values (event observables) or
            the searched range (extremum observables), for diagnostics.
    """

    name: str
    value: float | None
    reason: str = ""
    rows: tuple[float, ...] = ()


@dataclasses.dataclass(frozen=True)
class WindowExtraction:
    """All observables of one window extracted from one run directory.

    Attributes:
        window: Window identifier.
        run_label: Directory name of the run.
        termination_code: Termination code, or ``None`` if not recorded.
        termination_source: File the code was read from, or ``""``.
        run_meta: Contents of ``run.json`` when present.
        histories: History key to the path used, relative to the run
            directory, or ``""`` when missing.
        values: Observable name to :class:`Extracted`.
    """

    window: str
    run_label: str
    termination_code: str | None
    termination_source: str
    run_meta: dict[str, Any]
    histories: dict[str, str]
    values: dict[str, Extracted]

    def value_map(self) -> dict[str, float | None]:
        """Return observable name to value (``None`` when unavailable)."""
        return {k: v.value for k, v in self.values.items()}


def _parse_mesa_history(path: pathlib.Path) -> _Cols:
    """Parse a 6-line MESA history file without the Rust extension."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 6:
        raise ValueError(f"{path}: not a MESA history file")
    names = lines[5].split()
    rows = []
    for line in lines[6:]:
        toks = line.split()
        if not toks:
            continue
        if len(toks) != len(names):
            raise ValueError(f"{path}: column count mismatch")
        rows.append(
            [float(t.replace("D", "E").replace("d", "e")) for t in toks]
        )
    data = np.asarray(rows, dtype=np.float64).reshape(len(rows), len(names))
    out: _Cols = {}
    for idx, name in enumerate(names):
        out.setdefault(name, np.ascontiguousarray(data[:, idx]))
    return out


def read_history(path: pathlib.Path | str) -> _Cols:
    """Read a history file into named ``float64`` columns.

    Uses the full-history loader of
    :mod:`spyres.testing.compare.history.loader` (which parses synthetic
    ``#``-commented or tab-separated tables itself and standard MESA logs
    through the Rust extension) and falls back to a plain-Python parser of
    the 6-line MESA format when the extension is not built. A repeated
    column name keeps its first occurrence.

    Args:
        path: History file.

    Returns:
        Column name to an array of shape ``(n_rows,)`` in MESA output
        units.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is malformed.
    """
    from spyres.testing.compare.history import loader

    fpath = pathlib.Path(path)
    try:
        table = loader.load_full_history_file(fpath)
    except ImportError:
        return _parse_mesa_history(fpath)
    out: _Cols = {}
    for name, col in zip(table.column_names, table.column_values, strict=True):
        if "#" not in name:
            out[name] = np.asarray(col, dtype=np.float64)
    return out


def read_testhub_extras(
    path: pathlib.Path | str, stage_inlist: str
) -> dict[str, float]:
    """Read ``extra_testhub_names``/``extra_testhub_vals`` from testhub.yml.

    Args:
        path: ``testhub.yml`` file.
        stage_inlist: Inlist name of the block to read; the last block is
            used when no block has this name.

    Returns:
        Extra name to value; empty when the block has no extras.
    """
    blocks: list[dict[str, Any]] = []
    mode = ""
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("- inlist:"):
            blocks.append(
                {"inlist": s.split(":", 1)[1].strip(), "n": [], "v": []}
            )
            mode = ""
        elif s == "extra_testhub_names:":
            mode = "n"
        elif s == "extra_testhub_vals:":
            mode = "v"
        elif s.startswith("- ") and mode and blocks:
            blocks[-1][mode].append(s[2:].strip().strip("'\"").strip())
        elif ":" in s:
            mode = ""
    if not blocks:
        return {}
    chosen = [b for b in blocks if b["inlist"] == stage_inlist] or blocks
    blk = chosen[-1]
    out: dict[str, float] = {}
    for name, val in zip(blk["n"], blk["v"], strict=False):
        out[str(name)] = float(str(val).replace("D", "E").replace("d", "e"))
    return out


def read_termination(run_dir: pathlib.Path) -> tuple[str | None, str]:
    """Return the run's termination code and the file it came from.

    Args:
        run_dir: Run directory.

    Returns:
        ``(code, file_name)``; ``(None, "")`` when no file records it.
    """
    for name in TERMINATION_FILES:
        path = run_dir / name
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict) and "termination_code" in raw:
            return str(raw["termination_code"] or ""), name
    return None, ""


def _resolve_history(
    run_dir: pathlib.Path, rel: str, stage_inlist: str
) -> pathlib.Path | None:
    stage_root = run_dir / "stage_logs"
    if stage_root.is_dir():
        fname = pathlib.PurePosixPath(rel).name
        hits = [
            d / fname
            for d in sorted(stage_root.glob(f"part_*_{stage_inlist}"))
            if (d / fname).is_file()
        ]
        if len(hits) == 1:
            return hits[0]
    path = run_dir / rel
    return path if path.is_file() else None


def _interp_frac(c0: float, c1: float, value: float, interp: str) -> float:
    if interp == "log10" and c0 > 0.0 and c1 > 0.0 and value > 0.0:
        a, b, v = math.log10(c0), math.log10(c1), math.log10(value)
    else:
        a, b, v = c0, c1, value
    if b == a:
        return 1.0
    return min(1.0, max(0.0, (v - a) / (b - a)))


def _locate(
    clock: _spec.Clock,
    cols: _Cols,
    hits: Mapping[str, ClockHit | None],
    n_rows: int,
) -> tuple[ClockHit | None, str]:
    if n_rows == 0:
        return None, "history has no rows"
    if clock.at == "start":
        return ClockHit(0, 0, 0.0), ""
    if clock.at == "end":
        return ClockHit(n_rows - 1, n_rows - 1, 0.0), ""
    start = 0
    if clock.after:
        prev = hits.get(clock.after)
        if prev is None:
            return None, f"clock {clock.after!r} not reached"
        start = prev.hi
    try:
        series = np.asarray(
            expr.evaluate(clock.quantity, cols), dtype=np.float64
        )
    except KeyError as exc:
        return None, f"column {exc.args[0]!r} missing"
    if series.shape != (n_rows,):
        return None, "clock quantity is not a column expression"
    v = clock.value
    past = series <= v if clock.direction == "falling" else series >= v
    finite = np.isfinite(series)
    for i in range(start + 1, n_rows):
        if past[i] and not past[i - 1] and finite[i] and finite[i - 1]:
            frac = _interp_frac(
                float(series[i - 1]), float(series[i]), v, clock.interp
            )
            return ClockHit(i - 1, i, frac), ""
    return None, (
        f"{clock.quantity} does not cross {v:g} ({clock.direction}) "
        "in the window"
    )


def _model_numbers(cols: _Cols, rows: tuple[int, ...]) -> tuple[float, ...]:
    mcol = cols.get("model_number")
    if mcol is None:
        return ()
    return tuple(float(mcol[r]) for r in rows)


def _series(quantity: str, cols: _Cols, n_rows: int) -> npt.NDArray[np.float64]:
    out = np.asarray(expr.evaluate(quantity, cols), dtype=np.float64)
    if out.shape != (n_rows,):
        out = np.full(n_rows, float(out), dtype=np.float64)
    return out


def _segment_rows(a: ClockHit, b: ClockHit) -> tuple[int, int]:
    first = a.lo if a.frac == 0.0 else a.hi
    last = b.hi if b.frac == 1.0 else b.lo
    return first, last


def _extract_history_obs(
    obs: _spec.Observable,
    cols: _Cols,
    n_rows: int,
    hits: Mapping[str, ClockHit | None],
    reasons: Mapping[str, str],
) -> Extracted:
    try:
        q = _series(obs.quantity, cols, n_rows)
    except KeyError as exc:
        return Extracted(obs.name, None, f"column {exc.args[0]!r} missing")
    if obs.kind == "event":
        hit = hits.get(obs.clock)
        if hit is None:
            return Extracted(
                obs.name, None, reasons.get(obs.clock, "clock not reached")
            )
        q0, q1 = float(q[hit.lo]), float(q[hit.hi])
        val = q0 + hit.frac * (q1 - q0) if hit.frac > 0.0 else q0
        rows = _model_numbers(cols, (hit.lo, hit.hi))
        if not math.isfinite(val):
            return Extracted(obs.name, None, "non-finite value", rows)
        return Extracted(obs.name, val, "", rows)
    a, b = hits.get(obs.segment[0]), hits.get(obs.segment[1])
    if a is None or b is None:
        missing = obs.segment[0] if a is None else obs.segment[1]
        return Extracted(
            obs.name, None, reasons.get(missing, f"clock {missing!r} missing")
        )
    first, last = _segment_rows(a, b)
    if last < first:
        return Extracted(obs.name, None, "empty segment")
    seg = q[first : last + 1]
    seg = seg[np.isfinite(seg)]
    if seg.size == 0:
        return Extracted(obs.name, None, "no finite rows in segment")
    val = float(np.max(seg) if obs.op == "max" else np.min(seg))
    return Extracted(obs.name, val, "", _model_numbers(cols, (first, last)))


def extract_window(
    note: _spec.Note, window_id: str, run_dir: pathlib.Path | str
) -> WindowExtraction:
    """Extract every observable of one window from a run directory.

    Missing inputs never raise: each affected observable carries a
    ``None`` value and a reason, so the caller decides what is fatal.

    Args:
        note: Validated science-target note.
        window_id: Window to extract.
        run_dir: Run directory.

    Returns:
        The extraction.

    Raises:
        SpecError: If the window does not exist.
    """
    rdir = pathlib.Path(run_dir)
    win = note.window(window_id)
    tables: dict[str, _Cols | None] = {}
    used: dict[str, str] = {}
    errors: dict[str, str] = {}
    for key, rel in win.histories.items():
        path = _resolve_history(rdir, rel, win.stage_inlist)
        if path is None:
            tables[key] = None
            used[key] = ""
            errors[key] = f"history {rel!r} missing"
            continue
        try:
            tables[key] = read_history(path)
        except (OSError, ValueError) as exc:
            tables[key] = None
            errors[key] = f"history {rel!r} unreadable: {exc}"
        used[key] = path.relative_to(rdir).as_posix()

    def _nrows(cols: _Cols) -> int:
        return len(next(iter(cols.values()))) if cols else 0

    hits: dict[str, ClockHit | None] = {}
    reasons: dict[str, str] = {}
    ordered = [c for c in note.clocks.values() if c.window == window_id]
    pending = list(ordered)
    while pending:
        progressed = False
        for clk in list(pending):
            if clk.after and clk.after in [p.name for p in pending]:
                continue
            cols = tables[clk.history]
            if cols is None:
                hits[clk.name], reasons[clk.name] = None, errors[clk.history]
            else:
                hit, why = _locate(clk, cols, hits, _nrows(cols))
                hits[clk.name], reasons[clk.name] = hit, why
            pending.remove(clk)
            progressed = True
        if not progressed:  # pragma: no cover - validated acyclic
            raise _spec.SpecError("clock order is cyclic")

    values: dict[str, Extracted] = {}
    testhub_path = rdir / "testhub.yml"
    extras = (
        read_testhub_extras(testhub_path, win.stage_inlist)
        if testhub_path.is_file()
        else None
    )
    for obs in note.observables_in(window_id):
        if obs.kind in ("event", "extremum"):
            cols = tables[obs.history]
            if cols is None:
                values[obs.name] = Extracted(
                    obs.name, None, errors[obs.history]
                )
            else:
                values[obs.name] = _extract_history_obs(
                    obs, cols, _nrows(cols), hits, reasons
                )
        elif obs.kind == "testhub":
            if extras is None:
                values[obs.name] = Extracted(
                    obs.name, None, "testhub.yml missing"
                )
            elif obs.extra not in extras:
                values[obs.name] = Extracted(
                    obs.name, None, f"testhub extra {obs.extra!r} missing"
                )
            else:
                values[obs.name] = Extracted(obs.name, extras[obs.extra])

    derived = [o for o in note.observables_in(window_id) if o.kind == "derived"]
    while derived:
        for obs in list(derived):
            refs = expr.names_in(obs.expression)
            if any(r not in values for r in refs):
                continue
            missing = sorted(r for r in refs if values[r].value is None)
            if missing:
                values[obs.name] = Extracted(
                    obs.name, None, f"depends on missing {', '.join(missing)}"
                )
            else:
                env = {r: float(values[r].value or 0.0) for r in refs}
                val = float(expr.evaluate(obs.expression, env))
                values[obs.name] = (
                    Extracted(obs.name, val)
                    if math.isfinite(val)
                    else Extracted(obs.name, None, "non-finite value")
                )
            derived.remove(obs)

    meta: dict[str, Any] = {}
    run_json = rdir / "run.json"
    if run_json.is_file():
        try:
            loaded = json.loads(run_json.read_text(encoding="utf-8"))
            meta = loaded if isinstance(loaded, dict) else {}
        except json.JSONDecodeError:
            meta = {}
    code, source = read_termination(rdir)
    ordered_values = {
        o.name: values[o.name] for o in note.observables_in(window_id)
    }
    return WindowExtraction(
        window=window_id,
        run_label=rdir.name,
        termination_code=code,
        termination_source=source,
        run_meta=meta,
        histories=used,
        values=ordered_values,
    )
