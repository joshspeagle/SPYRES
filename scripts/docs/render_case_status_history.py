# SPDX-License-Identifier: GPL-3.0-or-later
"""Render or verify the per-case status history page.

Builds `docs/benchmarks/case-status-history.md` from the git history of
`benchmarks/history_harness/baseline_run_26_4_1.json` (each case's verdict
at each rebaseline) and the runtime tracker
`benchmarks/history_harness/case_timings.toml`.

Usage:
    python scripts/docs/render_case_status_history.py
    python scripts/docs/render_case_status_history.py --check

The history is read from git, so the clone must have full history; a
shallow clone stops with an error. The page is not committed: the MkDocs
hook (`scripts/docs/mkdocs_hooks.py`) renders it during every site build
(`#1179`), and this script writes a local preview copy. The generator's
tests build a small repository of their own.
"""

from __future__ import annotations

import pathlib
import sys

from spyres.testing.harness import case_status_history as csh

try:
    import _common
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import _common

GENERATED_COMMENT = _common.generated_comment(
    "scripts/docs/render_case_status_history.py", "#143"
)
DEFAULT_OUTPUT = pathlib.Path("docs") / "benchmarks" / "case-status-history.md"
REGEN_CMD = "python scripts/docs/render_case_status_history.py"


def render_page(repo_root: pathlib.Path) -> str:
    """Return the page for `repo_root`'s baseline history."""
    return csh.render_markdown(
        csh.build_history(repo_root),
        repo_root / csh.TIMINGS_REL,
        banner=GENERATED_COMMENT,
        blob_url=_common.GH_BLOB,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `docs/benchmarks/case-status-history.md`.

    Args:
        argv: Optional argument list overriding `sys.argv[1:]`.

    Returns:
        Exit status code (`0` when rendered or matching under `--check`,
        `1` on drift, `2` on a shallow clone).
    """
    try:
        return _common.run_render_cli(
            argv=argv,
            description=(
                "Render or check docs/benchmarks/case-status-history.md."
            ),
            default_rel_output=DEFAULT_OUTPUT,
            render_fn=render_page,
            regen_cmd=REGEN_CMD,
            check_ok_msg=(
                "OK: {out_path} matches the baseline's git history and "
                "case_timings.toml."
            ),
        )
    except csh.ShallowCloneError as err:
        sys.stderr.write(f"error: {err}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
