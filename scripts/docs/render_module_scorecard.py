# SPDX-License-Identifier: GPL-3.0-or-later
"""Render or check the Phase B per-module scorecard (`#1104`).

Builds ``docs/benchmarks/module-scorecard.md`` deterministically from
``benchmarks/dashboard/{port_manifest,test_taxonomy,port_status_na}/``,
``benchmarks/dashboard/routine_inventory.json``,
``benchmarks/history_harness/known_gaps.toml``,
``benchmarks/history_harness/baseline_run_26_4_1.json``,
``benchmarks/dashboard/coverage_summary.json``, and
``benchmarks/dashboard/github_snapshot.json``. The page is not committed: the
MkDocs hook (``scripts/docs/mkdocs_hooks.py``) renders it during every site
build (``#1179``, ``#1279``), and this script writes a local preview copy.
"""

from __future__ import annotations

import pathlib
import sys

from spyres.testing.dashboard import _scorecard

try:
    import _common
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import _common


def render_module_scorecard_markdown(repo_root: pathlib.Path) -> str:
    """Render deterministic Markdown for `docs/benchmarks/module-scorecard.md`.

    Args:
        repo_root: Root directory of the `SPYRES` repository checkout.

    Returns:
        Deterministic UTF-8 Markdown document ending with a newline.
    """
    return _scorecard.render_module_scorecard_markdown(repo_root)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `docs/benchmarks/module-scorecard.md`.

    Args:
        argv: Optional argument list overriding `sys.argv[1:]`.

    Returns:
        Exit status code (`0` when rendered or matching under `--check`).
    """
    return _common.run_render_cli(
        argv=argv,
        description="Render or check docs/benchmarks/module-scorecard.md.",
        default_rel_output=_scorecard.SCORECARD_DOC_REL,
        render_fn=render_module_scorecard_markdown,
        regen_cmd=f"python {_scorecard.RENDER_SCRIPT_REL}",
        check_ok_msg=(
            "OK: {out_path} matches in-memory routine table, "
            "oracle provenance, known_gaps.toml, "
            "baseline_run_26_4_1.json, coverage_summary.json, and "
            "github_snapshot.json."
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
