# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI entry point for ``spyres diff artifacts``."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tomllib
from collections.abc import Sequence
from typing import NoReturn

from spyres.testing.compare import artifact_masks, declared_artifacts
from spyres.testing.compare.history.types import DEFAULT_IGNORED_HEADER_KEYS


class _ArtifactsArgParser(argparse.ArgumentParser):
    """ArgumentParser mapping CLI usage errors to exit code ``1``."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def build_parser(
    prog: str = "spyres diff artifacts",
) -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``spyres diff artifacts``."""
    parser = _ArtifactsArgParser(
        prog=prog,
        description=(
            "Compare non-history MESA/SPYRES outputs (.mod, profiles, photos) "
            "between two run directories byte-for-bit."
        ),
        epilog=(
            "Exit codes: 0 = identical, 2 = differs (content, missing, or "
            "extra files), 1 = error (usage, missing directory, or bad masks)."
        ),
    )
    parser.add_argument(
        "--ref",
        required=True,
        metavar="DIR",
        help="Reference run output directory.",
    )
    parser.add_argument(
        "--run",
        required=True,
        metavar="DIR",
        help="Candidate run output directory.",
    )
    parser.add_argument(
        "--masks",
        default=None,
        metavar="TOML",
        help="Optional artifact_masks.toml file; defaults to no masks.",
    )
    parser.add_argument(
        "--strict-headers",
        action="store_true",
        help=(
            "Compare provenance header fields (date, compiler, build) "
            "literally."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON comparison payload to stdout.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        metavar="PATH",
        help="Optional file path to write JSON comparison payload.",
    )
    return parser


def _format_report(comp: declared_artifacts.CaseArtifactsComparison) -> str:
    lines = [
        f"artifacts: status={comp.status} ref={comp.total_ref_files} "
        f"run={comp.total_run_files} identical={comp.identical_files} "
        f"differs={comp.differing_files} missing={comp.missing_run_files} "
        f"extra={comp.extra_run_files}"
    ]
    for fcomp in comp.files:
        if fcomp.status == "identical":
            continue
        loc = (
            f" @ byte {fcomp.first_diff_byte}"
            if fcomp.first_diff_byte is not None
            else ""
        )
        detail = f" ({fcomp.detail})" if fcomp.detail else ""
        lines.append(
            f"  {fcomp.relpath} [{fcomp.kind}]: "
            f"{fcomp.diff_category}{loc}{detail}"
        )
    return "\n".join(lines) + "\n"


def main(
    argv: Sequence[str] | None = None,
    *,
    prog: str = "spyres diff artifacts",
) -> int:
    """Execute ``spyres diff artifacts`` and return exit code ``0/2/1``."""
    ns = build_parser(prog=prog).parse_args(
        list(argv) if argv is not None else None
    )
    ref_dir = pathlib.Path(ns.ref)
    run_dir = pathlib.Path(ns.run)
    masks: tuple[artifact_masks.ArtifactMask, ...] = ()
    if ns.masks is not None:
        masks_path = pathlib.Path(ns.masks)
        try:
            masks = artifact_masks.load_artifact_masks(masks_path)
        except (OSError, tomllib.TOMLDecodeError, ValueError) as exc:
            print(
                f"{prog}: error: failed to load masks {masks_path}: {exc}",
                file=sys.stderr,
            )
            return 1

    ignored = () if ns.strict_headers else DEFAULT_IGNORED_HEADER_KEYS
    try:
        comp = declared_artifacts.compare_run_artifacts(
            ref_dir,
            run_dir,
            ignored_header_keys=ignored,
            masks=masks,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"{prog}: error: {exc}", file=sys.stderr)
        return 1

    payload_text = json.dumps(comp.to_dict(), indent=2, allow_nan=False) + "\n"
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
    else:
        sys.stdout.write(_format_report(comp))

    return 0 if comp.ok else 2
