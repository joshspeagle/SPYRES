# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI entry point for ``spyres diff restart``."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence
from typing import Any, NoReturn

from spyres.testing.harness import photo_restart


class _RestartArgParser(argparse.ArgumentParser):
    """ArgumentParser mapping CLI usage errors to exit code ``1``."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def build_parser(
    prog: str = "spyres diff restart",
) -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``spyres diff restart``."""
    parser = _RestartArgParser(
        prog=prog,
        description=(
            "Compare a photo-restarted final .mod and post-photo history rows "
            "against an uninterrupted reference run."
        ),
        epilog=(
            "Exit codes: 0 = final model and post-photo history match byte "
            "for byte, 2 = mismatch, 1 = error (usage or missing reference)."
        ),
    )
    parser.add_argument(
        "--ref-model",
        required=True,
        metavar="MOD",
        help="Final .mod file of the uninterrupted run.",
    )
    parser.add_argument(
        "--run-model",
        required=True,
        metavar="MOD",
        help="Final .mod file written by the restarted run.",
    )
    parser.add_argument(
        "--ref-history",
        required=True,
        metavar="PATH",
        help="history.data or binary_history.data of the uninterrupted run.",
    )
    parser.add_argument(
        "--run-history",
        required=True,
        metavar="PATH",
        help="history.data or binary_history.data of the restarted run.",
    )
    parser.add_argument(
        "--photo",
        required=True,
        metavar="PATH_OR_MODEL",
        help=(
            "Restart photo file (reads photo model_number from Fortran header) "
            "or integer model_number directly."
        ),
    )
    parser.add_argument(
        "--binary",
        action="store_true",
        help="Parse --photo as a binary b_<name> photo.",
    )
    parser.add_argument(
        "--star1-ref-history",
        default=None,
        metavar="PATH",
        help="Optional star 1 LOGS1/history.data of the uninterrupted run.",
    )
    parser.add_argument(
        "--star1-run-history",
        default=None,
        metavar="PATH",
        help="Optional star 1 LOGS1/history.data of the restarted run.",
    )
    parser.add_argument(
        "--star1-photo-model-number",
        type=int,
        default=None,
        metavar="N",
        help="Optional star 1 photo model_number override.",
    )
    parser.add_argument(
        "--star2-ref-history",
        default=None,
        metavar="PATH",
        help="Optional star 2 LOGS2/history.data of the uninterrupted run.",
    )
    parser.add_argument(
        "--star2-run-history",
        default=None,
        metavar="PATH",
        help="Optional star 2 LOGS2/history.data of the restarted run.",
    )
    parser.add_argument(
        "--star2-photo-model-number",
        type=int,
        default=None,
        metavar="N",
        help="Optional star 2 photo model_number override.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON comparison result to stdout.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        metavar="PATH",
        help="Optional file path to write JSON comparison result.",
    )
    return parser


def _resolve_photo_model_number(
    raw_photo: str, *, binary: bool
) -> tuple[int, pathlib.Path | None]:
    if raw_photo.isdigit():
        return int(raw_photo), None
    photo_path = pathlib.Path(raw_photo)
    if not photo_path.is_file():
        raise FileNotFoundError(f"missing restart photo: {photo_path}")
    hdr = photo_restart._read_photo_model_and_time(photo_path, binary=binary)
    if hdr is None:
        raise ValueError(
            f"unable to read model_number from photo header: {photo_path}"
        )
    return hdr[0], photo_path


def _component_photo_model(
    photo_path: pathlib.Path | None,
    prefix: str,
    explicit: int | None,
    fallback: int,
) -> int:
    if explicit is not None:
        return explicit
    if photo_path is not None and photo_path.name.startswith("b_"):
        comp_path = photo_path.with_name(
            f"{prefix}_{photo_path.name.removeprefix('b_')}"
        )
        if comp_path.is_file():
            hdr = photo_restart._read_photo_model_and_time(
                comp_path, binary=False
            )
            if hdr is not None:
                return hdr[0]
    return fallback


def _to_json_dict(chk: photo_restart.RestartCheck) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": chk.status,
        "photo_model_number": chk.photo_model_number,
        "remaining_rows": chk.remaining_rows,
        "reason": chk.reason,
    }
    if chk.component_rows is not None:
        out["component_rows"] = dict(chk.component_rows)
    return out


def main(
    argv: Sequence[str] | None = None,
    *,
    prog: str = "spyres diff restart",
) -> int:
    """Execute ``spyres diff restart`` and return exit code ``0/2/1``."""
    ns = build_parser(prog=prog).parse_args(
        list(argv) if argv is not None else None
    )
    ref_model = pathlib.Path(ns.ref_model)
    run_model = pathlib.Path(ns.run_model)
    ref_hist = pathlib.Path(ns.ref_history)
    run_hist = pathlib.Path(ns.run_history)

    for label, p in (
        ("--ref-model", ref_model),
        ("--ref-history", ref_hist),
        ("--run-history", run_hist),
    ):
        if not p.is_file():
            print(
                f"{prog}: error: missing {label} file: {p}",
                file=sys.stderr,
            )
            return 1

    photo_candidate = pathlib.Path(ns.photo)
    is_binary = bool(
        ns.binary
        or photo_candidate.name.startswith("b_")
        or ns.star1_ref_history is not None
        or ns.star2_ref_history is not None
    )
    try:
        photo_mnum, photo_path = _resolve_photo_model_number(
            ns.photo, binary=is_binary
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"{prog}: error: {exc}", file=sys.stderr)
        return 1

    component_histories: list[
        tuple[str, pathlib.Path, pathlib.Path | None, int | None]
    ] = []
    for comp_name, prefix, ref_arg, run_arg, exp_m in (
        (
            "LOGS1",
            "1",
            ns.star1_ref_history,
            ns.star1_run_history,
            ns.star1_photo_model_number,
        ),
        (
            "LOGS2",
            "2",
            ns.star2_ref_history,
            ns.star2_run_history,
            ns.star2_photo_model_number,
        ),
    ):
        if ref_arg is None and run_arg is None:
            continue
        if ref_arg is None:
            print(
                f"{prog}: error: {comp_name} restart history requires "
                f"--star{prefix}-ref-history",
                file=sys.stderr,
            )
            return 1
        ref_cp = pathlib.Path(ref_arg)
        if not ref_cp.is_file():
            print(
                f"{prog}: error: missing {comp_name} ref history: {ref_cp}",
                file=sys.stderr,
            )
            return 1
        run_cp = pathlib.Path(run_arg) if run_arg is not None else None
        comp_m = _component_photo_model(photo_path, prefix, exp_m, photo_mnum)
        component_histories.append((comp_name, ref_cp, run_cp, comp_m))

    chk = photo_restart.compare_restart(
        ref_model,
        run_model,
        ref_hist,
        run_hist,
        photo_mnum,
        component_histories=component_histories,
    )
    chk = photo_restart.RestartCheck(
        status=chk.status,
        photo=(photo_path.name if photo_path is not None else str(photo_mnum)),
        reason=chk.reason,
        photo_model_number=photo_mnum,
        remaining_rows=chk.remaining_rows,
        component_rows=chk.component_rows,
    )
    payload_text = (
        json.dumps(_to_json_dict(chk), indent=2, allow_nan=False) + "\n"
    )
    if ns.json_out is not None:
        try:
            out_p = pathlib.Path(ns.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(payload_text, encoding="utf-8")
        except OSError as exc:
            print(f"{prog}: error: {exc}", file=sys.stderr)
            return 1

    if ns.json:
        sys.stdout.write(payload_text)
    elif chk.status == "pass":
        print(
            f"restart: pass photo_model={photo_mnum} "
            f"remaining_rows={chk.remaining_rows}"
        )
    else:
        print(f"restart: {chk.status} ({chk.reason})")

    return 0 if chk.status == "pass" else 2
