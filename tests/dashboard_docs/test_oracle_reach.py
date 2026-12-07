# SPDX-License-Identifier: GPL-3.0-or-later
"""Reach gate for exact-oracle credit (`#1520`)."""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any

from spyres.testing.inventory import _oracle_reach, port_manifest, routine_table

from .test_routine_evidence import _mini, _row

S = port_manifest.PortStatus
REF = "benchmarks/fortran_mesa/x_oracles/x.tsv"
ID1 = "star/private/x.f90::One"
ID2 = "star/private/x.f90::Two"


def _write_reach(
    root: pathlib.Path,
    routines: list[dict[str, Any]],
    *,
    sha: str | None = None,
) -> None:
    ref = root / REF
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text("row\n", encoding="utf-8")
    digest = sha or hashlib.sha256(ref.read_bytes()).hexdigest()
    lines = [
        "schema_version = 1",
        "[census]",
        "cases = 7",
        'case_set_sha256 = "ab"',
        "[[source]]",
        f'reference = "{REF}"',
        f'reference_sha256 = "{digest}"',
    ]
    for r in routines:
        lines += [
            "[[routine]]",
            f'id = "{r["id"]}"',
            f"case_taken_count = {r.get('taken', 3)}",
            f"unreached_count = {len(r.get('unreached', []))}",
            f"unreached = {list(r.get('unreached', []))}",
            f'sources = ["{REF}"]',
            "unmeasured_sources = []",
        ]
    d = root / _oracle_reach.REACH_RELDIR
    d.mkdir(parents=True, exist_ok=True)
    (d / "x.toml").write_text("\n".join(lines), encoding="utf-8")


def _demote(root: pathlib.Path) -> dict[str, str]:
    refs = {ID1: {REF}, ID2: {REF}}
    return _oracle_reach.demotions(root, {ID1, ID2}, lambda: refs)


def test_exact_credit_without_a_reach_report_is_demoted(
    tmp_path: pathlib.Path,
) -> None:
    """No report anywhere: every exact id is reported as missing."""
    assert _demote(tmp_path) == {ID1: "missing", ID2: "missing"}


def test_reached_routine_keeps_credit_and_unreached_lines_demote(
    tmp_path: pathlib.Path,
) -> None:
    """An entry with no unreached lines passes; one with lines is demoted."""
    _write_reach(tmp_path, [{"id": ID1}, {"id": ID2, "unreached": [10, 11]}])
    assert _demote(tmp_path) == {ID2: "unreached"}


def test_changed_reference_or_new_credit_makes_the_entry_stale(
    tmp_path: pathlib.Path,
) -> None:
    """A reference whose bytes changed, or an added source, is stale."""
    _write_reach(tmp_path, [{"id": ID1}, {"id": ID2}], sha="0" * 64)
    assert _demote(tmp_path) == {ID1: "stale", ID2: "stale"}
    _write_reach(tmp_path, [{"id": ID1}, {"id": ID2}])
    refs = {ID1: {REF, "other.tsv"}, ID2: {REF}}
    got = _oracle_reach.demotions(tmp_path, {ID1, ID2}, lambda: refs)
    assert got == {ID1: "stale"}


def test_table_counts_demoted_routines_as_exact_unreached(
    tmp_path: pathlib.Path,
) -> None:
    """The routine table moves demoted ids to the new level and lines."""
    manifest, inv = _mini(tmp_path, S.PARTIAL, ("One", "Two"))
    ids = {ID1, ID2}
    t = routine_table.build_table(
        manifest,
        inv,
        tmp_path,
        oracle_ids=(ids, set()),
        gaps=[],
        reach_demoted={ID2: "unreached"},
    )
    row = _row(t)
    assert row["routines_oracle_exact"] == 1
    assert row["routines_oracle_exact_unreached"] == 1
    assert row["ceiling"] == "ported_unchecked"
    assert t["engine"]["routines_oracle_exact_unreached"] == 1


def test_markdown_states_which_modules_have_a_reach_report(
    tmp_path: pathlib.Path,
) -> None:
    """The generated page lists each credited module and its report state."""
    manifest, inv = _mini(tmp_path, S.PARTIAL, ("One", "Two"))
    t = routine_table.build_table(
        manifest,
        inv,
        tmp_path,
        oracle_ids=({ID1, ID2}, set()),
        gaps=[],
        reach_demoted={ID2: "unreached"},
    )
    md = routine_table.render_markdown(t)
    assert "## Oracle reach gate (#1520)" in md
    assert "| star | no | - | 1 | 1 |" in md
    assert "reach is unmeasured" in md
