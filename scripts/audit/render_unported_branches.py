#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Render or verify the P6 (#1736) unported-branch ledger and CI gate."""

from __future__ import annotations

import argparse
import pathlib
import sys

from spyres.testing.inventory import _toml_fragments, unported_branches

_DEFAULT_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render or check benchmarks/dashboard/unported_branches.toml "
            "and notes/audit/unported_branches.md."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=_DEFAULT_REPO_ROOT,
        help="Repository root containing crates/ and benchmarks/.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write",
        action="store_true",
        help="Write rendered TOML and Markdown artifacts cleanly.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify committed artifacts match generated output and pass gate.",
    )
    parser.add_argument(
        "--fail-on-full-mismatch",
        action="store_true",
        help="Fail when any matched branch contradicts a full manifest.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for rendering or verifying the unported-branch gate."""
    args = _build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    check_mode = not args.write

    report = unported_branches.analyze_repo(repo_root)
    toml_text = unported_branches.render_toml(report)
    md_text = unported_branches.render_markdown(report)
    outputs = {
        repo_root / unported_branches.LEDGER_TOML_RELPATH: toml_text,
        repo_root / unported_branches.AUDIT_MD_RELPATH: md_text,
    }

    errors = unported_branches.gate_errors(
        report,
        fail_on_full_mismatch=args.fail_on_full_mismatch,
    )
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)

    rc_io = _toml_fragments.check_generated_outputs(
        outputs,
        repo_root=repo_root,
        check=check_mode,
        quiet=False,
    )
    if rc_io != 0 or errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
