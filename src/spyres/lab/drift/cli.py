# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line for the drift scorer: ``python -m spyres.lab.drift``.

Subcommands:

* ``score``: score one run of one window against a frozen ensemble and
  write ``<out>.json`` and ``<out>.md``.
* ``loo``: leave-one-out scoring of the ladder axis points.
* ``extract``: print (or write as JSON) the observables of one run.
* ``check-pins``: fail when a note changed after its pin.
* ``pin``: pin notes that have no pin yet.

Ensemble members are given as ``ROLE=DIR`` or as ``DIR`` with a
``run.json`` whose ``ladder_point`` (``base``, ``M-``, ``M+``, ``T-``,
``T+``, ``F``, ``C``, ...) or ``role`` (``chaos``) names the role; a
``run.json`` with a ``perturbation_seed`` and no ``ladder_point`` is a
``chaos`` member.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import re
import sys
from collections.abc import Sequence

from spyres.lab.drift import extract as _extract
from spyres.lab.drift import score as _score
from spyres.lab.drift import scorecard as _card
from spyres.lab.drift import spec as _spec

__all__ = ["main"]

_ROLE = re.compile(r"^[A-Za-z0-9+_-]+$")


def _role_of(arg: str) -> tuple[str, pathlib.Path]:
    if "=" in arg:
        role, _, rest = arg.partition("=")
        if _ROLE.match(role) and pathlib.Path(rest).is_dir():
            return role, pathlib.Path(rest)
    path = pathlib.Path(arg)
    meta_path = path / "run.json"
    if not meta_path.is_file():
        raise _spec.SpecError(
            f"{arg}: give ROLE=DIR or a directory with run.json"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("ladder_point"):
        return str(meta["ladder_point"]), path
    if meta.get("role"):
        return str(meta["role"]), path
    if "perturbation_seed" in meta:
        return _score.CHAOS_ROLE, path
    raise _spec.SpecError(f"{arg}: run.json names no ladder_point or role")


def _window_id(note: _spec.Note, requested: str | None) -> str:
    if requested:
        note.window(requested)
        return requested
    if len(note.windows) != 1:
        ids = ", ".join(w.id for w in note.windows)
        raise _spec.SpecError(f"{note.path.name}: choose --window ({ids})")
    return note.windows[0].id


def _calibration(
    arg: str | None, spec_path: pathlib.Path
) -> _score.Calibration:
    if arg:
        return _score.load_calibration(arg)
    sibling = spec_path.parent / "calibration.toml"
    if sibling.is_file():
        return _score.load_calibration(sibling)
    return _score.default_calibration()


def _ensemble(
    note: _spec.Note,
    window_id: str,
    args_ensemble: Sequence[str],
    reference: str | None,
) -> tuple[_extract.WindowExtraction, list[_score.Member]]:
    base: _extract.WindowExtraction | None = None
    members: list[_score.Member] = []
    labels: set[str] = set()
    for arg in args_ensemble:
        role, path = _role_of(arg)
        ext = _extract.extract_window(note, window_id, path)
        if role == _score.BASE_ROLE:
            if base is not None:
                raise _spec.SpecError("more than one base member")
            base = ext
            continue
        label = role if role not in labels else f"{role}:{path.name}"
        if role == _score.CHAOS_ROLE:
            label = f"chaos:{path.name}"
        labels.add(label)
        members.append(_score.Member(role, label, ext.value_map()))
    if base is None:
        if reference is None:
            raise _spec.SpecError("no base member and no --reference")
        base = _extract.extract_window(note, window_id, pathlib.Path(reference))
    return base, members


def _cmd_score(ns: argparse.Namespace) -> int:
    note = _spec.load_note(ns.spec)
    wid = _window_id(note, ns.window)
    cal = _calibration(ns.calibration, note.path)
    base, members = _ensemble(note, wid, ns.ensemble, ns.reference)
    run = _extract.extract_window(note, wid, pathlib.Path(ns.run))
    flags = run.run_meta.get("experiment_flags") or []
    experimental = bool(run.run_meta.get("experimental")) or bool(flags)
    result = _score.score_window(
        note,
        wid,
        run.value_map(),
        {k: v.reason for k, v in run.values.items()},
        run.termination_code,
        base.value_map(),
        members,
        cal,
        experimental=experimental,
    )
    card = _card.scorecard_dict(note, wid, result, run, base.run_label, members)
    for path in _card.write(card, ns.out):
        print(path)
    print(f"{note.canary}/{wid}: {result.verdict}")
    if ns.gate and result.verdict != "within band":
        return 1
    return 0


def _cmd_loo(ns: argparse.Namespace) -> int:
    note = _spec.load_note(ns.spec)
    wid = _window_id(note, ns.window)
    cal = _calibration(ns.calibration, note.path)
    base, members = _ensemble(note, wid, ns.ensemble, ns.reference)
    res = _score.leave_one_out(
        note, wid, base.value_map(), members, cal, base.termination_code
    )
    summary = {
        "canary": note.canary,
        "window": wid,
        "spec_sha256": note.computed_sha256,
        "calibration_status": cal.status,
        "band_k": cal.band_k,
        "ceiling_k": cal.ceiling_k,
        **res.summary(),
    }
    out = pathlib.Path(ns.out).with_suffix(".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(out)
    print(json.dumps(summary["verdicts"], indent=2))
    return 0


def _cmd_extract(ns: argparse.Namespace) -> int:
    note = _spec.load_note(ns.spec)
    windows = [ns.window] if ns.window else [w.id for w in note.windows]
    payload = {}
    for wid in windows:
        ext = _extract.extract_window(note, wid, pathlib.Path(ns.run))
        payload[wid] = {
            "termination_code": ext.termination_code,
            "histories": ext.histories,
            "values": {
                k: {"value": v.value, "reason": v.reason, "rows": list(v.rows)}
                for k, v in ext.values.items()
            },
        }
        for name, val in ext.values.items():
            shown = (
                f"{val.value:.10g}"
                if val.value is not None
                else (f"MISSING ({val.reason})")
            )
            print(f"{wid:>8s}  {name:<40s} {shown}")
    if ns.out:
        pathlib.Path(ns.out).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return 0


def _cmd_check_pins(ns: argparse.Namespace) -> int:
    problems = _spec.check_pins(ns.dir)
    for prob in problems:
        print(prob, file=sys.stderr)
    if problems:
        return 1
    print(f"all notes in {ns.dir} match their pins")
    return 0


def _cmd_pin(ns: argparse.Namespace) -> int:
    date = ns.date or datetime.date.today().isoformat()
    for canary in _spec.pin_notes(ns.dir, ns.files, date):
        print(f"pinned {canary}")
    return 0


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m spyres.lab.drift",
        description="Science-target notes and the drift scorer (#2216).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--spec", required=True, help="science-target note")
        p.add_argument("--window", help="window id (multi-window notes)")
        p.add_argument("--calibration", help="calibration TOML")
        p.add_argument(
            "--ensemble",
            nargs="+",
            default=[],
            metavar="[ROLE=]DIR",
            help="frozen-engine ensemble run directories",
        )
        p.add_argument(
            "--reference",
            help="base run directory when no ensemble member is the base",
        )

    p_score = sub.add_parser("score", help="score one run")
    _common(p_score)
    p_score.add_argument("--run", required=True, help="run directory")
    p_score.add_argument("--out", required=True, help="output prefix")
    p_score.add_argument(
        "--gate", action="store_true", help="exit 1 unless within band"
    )
    p_score.set_defaults(func=_cmd_score)

    p_loo = sub.add_parser("loo", help="leave-one-out over the ladder")
    _common(p_loo)
    p_loo.add_argument("--out", required=True, help="output prefix")
    p_loo.set_defaults(func=_cmd_loo)

    p_ext = sub.add_parser("extract", help="extract observables of a run")
    p_ext.add_argument("--spec", required=True)
    p_ext.add_argument("--window")
    p_ext.add_argument("--run", required=True)
    p_ext.add_argument("--out", help="write JSON here")
    p_ext.set_defaults(func=_cmd_extract)

    p_chk = sub.add_parser("check-pins", help="check notes against pins")
    p_chk.add_argument("--dir", default="benchmarks/v030/drift")
    p_chk.set_defaults(func=_cmd_check_pins)

    p_pin = sub.add_parser("pin", help="pin notes that have no pin")
    p_pin.add_argument("--dir", default="benchmarks/v030/drift")
    p_pin.add_argument("--date", help="ISO date (default today)")
    p_pin.add_argument("files", nargs="+", help="note file names")
    p_pin.set_defaults(func=_cmd_pin)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """Run the drift command line.

    Args:
        argv: Arguments without the program name (default ``sys.argv``).

    Returns:
        Process exit code: 0 on success, 1 for a failed gate or pin check,
        2 for invalid input.
    """
    ns = _parser().parse_args(argv)
    try:
        return int(ns.func(ns))
    except (_spec.SpecError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
