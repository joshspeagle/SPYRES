# SPDX-License-Identifier: GPL-3.0-or-later
"""MkDocs hooks that generate the status pages when the site is built.

The progress dashboard, module scorecard, port coverage map, per-case status
history, routine-level port table, oracle provenance report, Python & JAX
inventory, ``dashboard.json``, the shields.io badge endpoints, and the status
summary on the home page are rendered from the repository at build time and are
never committed (``#1179``, ``#1279``). Pull requests therefore do not carry
them, and no bot commit to ``main`` keeps the published site current.

The build needs the MESA ``26.4.1`` test inputs (``spyres data fetch
--include-test-inputs``), full git history (for the per-case status history)
and the ``dashboard-data`` branch (for the headline history); a missing input
stops the build with an error rather than publishing a partial page.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

from mkdocs.config.defaults import MkDocsConfig
from mkdocs.structure.files import File, Files
from mkdocs.structure.pages import Page

from spyres.data import fetch
from spyres.testing.dashboard import _scorecard, dashboard
from spyres.testing.inventory import _oracle_provenance, routine_table

try:
    import render_case_status_history
    import render_coverage_map_page
    import render_migration_map_pages
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import render_case_status_history
    import render_coverage_map_page
    import render_migration_map_pages

try:
    import build_python_inventory
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(
        0, str(pathlib.Path(__file__).resolve().parents[1] / "dashboard")
    )
    import build_python_inventory

INDEX_URI = "index.md"
COVERAGE_MAP_URI = render_coverage_map_page.DEFAULT_OUTPUT.relative_to(
    "docs"
).as_posix()
SCORECARD_URI = _scorecard.SCORECARD_DOC_REL.relative_to("docs").as_posix()
CASE_HISTORY_URI = render_case_status_history.DEFAULT_OUTPUT.relative_to(
    "docs"
).as_posix()
ROUTINE_TABLE_URI = "benchmarks/routine-table.md"
ROUTINE_TABLE_JSON_URI = "benchmarks/routine-table.json"
ORACLE_PROVENANCE_URI = "benchmarks/oracle-provenance.md"
ORACLE_PROVENANCE_JSON_URI = "benchmarks/oracle-provenance.json"
PYTHON_INVENTORY_URI = "benchmarks/python-inventory.md"
PYTHON_INVENTORY_JSON_URI = "benchmarks/python-inventory.json"

_STATE: dict[str, Any] = {}


def render_generated_docs(
    repo_root: pathlib.Path,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Render every generated site file for a checkout.

    Args:
        repo_root: Repository checkout root directory.

    Returns:
        Mapping from site source path (relative to ``docs/``) to contents,
        and the dashboard data used for the home-page summary.

    Raises:
        FileNotFoundError: If the MESA test inputs or the headline history
            are unavailable.
    """
    data = dashboard.build_dashboard_data(
        repo_root,
        fetch.resolve_mesa_test_inputs_dir(),
        history=dashboard.load_published_history(repo_root),
    )
    files = dashboard.render_site_files(data)
    files[COVERAGE_MAP_URI] = (
        render_coverage_map_page.render_coverage_map_markdown(repo_root)
    )
    files[SCORECARD_URI] = _scorecard.render_module_scorecard_markdown(
        repo_root
    )
    files[CASE_HISTORY_URI] = render_case_status_history.render_page(repo_root)
    rt_outputs = routine_table.render_outputs(repo_root)
    files[ROUTINE_TABLE_URI] = rt_outputs[repo_root / routine_table.MD_RELPATH]
    files[ROUTINE_TABLE_JSON_URI] = rt_outputs[
        repo_root / routine_table.JSON_RELPATH
    ]
    files[ORACLE_PROVENANCE_URI] = rt_outputs[
        repo_root / _oracle_provenance.REPORT_MD_RELPATH
    ]
    files[ORACLE_PROVENANCE_JSON_URI] = rt_outputs[
        repo_root / _oracle_provenance.REPORT_JSON_RELPATH
    ]
    py_outputs = build_python_inventory.render_outputs(repo_root)
    files[PYTHON_INVENTORY_URI] = py_outputs[
        repo_root / build_python_inventory.MD_RELPATH
    ]
    files[PYTHON_INVENTORY_JSON_URI] = py_outputs[
        repo_root / build_python_inventory.JSON_RELPATH
    ]
    files.update(
        render_migration_map_pages.render_migration_map_site_files(repo_root)
    )
    return files, data


def on_files(files: Files, config: MkDocsConfig) -> Files:
    """Add the generated pages, replacing any local preview copies."""
    repo_root = pathlib.Path(str(config.config_file_path)).resolve().parent
    generated, data = render_generated_docs(repo_root)
    _STATE["data"] = data
    for uri, content in generated.items():
        stale = files.get_file_from_path(uri)
        if stale is not None:
            files.remove(stale)
        files.append(File.generated(config, uri, content=content))
    return files


def on_page_markdown(
    markdown: str, page: Page, config: MkDocsConfig, files: Files
) -> str:
    """Fill the live status summary on the home page."""
    del config, files
    if page.file.src_uri != INDEX_URI:
        return markdown
    return dashboard.render_index_summary(markdown, _STATE["data"])
