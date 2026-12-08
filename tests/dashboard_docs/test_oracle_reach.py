# SPDX-License-Identifier: GPL-3.0-or-later
"""Reach gate for exact-oracle credit (`#1520`)."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import pathlib
import sys
import tomllib
import types
from typing import Any

import pytest

from spyres.testing.inventory import _oracle_reach, port_manifest, routine_table

from .test_routine_evidence import _mini, _row

sys.path.insert(
    0,
    str(
        pathlib.Path(__file__).resolve().parents[2]
        / "benchmarks/fortran_mesa/coverage"
    ),
)
import aggregate_gcov

S = port_manifest.PortStatus
REF = "benchmarks/fortran_mesa/x_oracles/x.tsv"
ID1 = "star/private/x.f90::One"
ID2 = "star/private/x.f90::Two"


CENSUS_SHA = "ab"


def _write_census(
    root: pathlib.Path,
    *,
    target: tuple[str, ...] = ("a/x", "a/y"),
    measured: tuple[str, ...] = ("a/x", "a/y"),
    sha: str = CENSUS_SHA,
) -> None:
    d = root / _oracle_reach.REACH_RELDIR
    d.mkdir(parents=True, exist_ok=True)
    (d / "census.toml").write_text(
        "[census]\n"
        f"target = {list(target)}\nmeasured = {list(measured)}\n"
        f'measured_sha256 = "{sha}"\n',
        encoding="utf-8",
    )


def _write_reach(
    root: pathlib.Path,
    routines: list[dict[str, Any]],
    *,
    sha: str | None = None,
    census_sha: str = CENSUS_SHA,
    complete: bool = True,
) -> None:
    _write_census(
        root, measured=("a/x", "a/y") if complete else ("a/x",), sha=census_sha
    )
    ref = root / REF
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text("row\n", encoding="utf-8")
    digest = sha or hashlib.sha256(ref.read_bytes()).hexdigest()
    lines = [
        "schema_version = 1",
        "[census]",
        "cases = 2",
        f'case_set_sha256 = "{census_sha}"',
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
            f"sources = {json.dumps([] if r.get('unmeasured') else [REF])}",
            "unmeasured_sources = "
            f"{json.dumps([REF] if r.get('unmeasured') else [])}",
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


def test_incomplete_census_makes_clean_entries_provisional(
    tmp_path: pathlib.Path,
) -> None:
    """Entries judged against fewer cases than the target stay provisional."""
    _write_reach(tmp_path, [{"id": ID1}, {"id": ID2}], complete=False)
    assert _demote(tmp_path) == {
        ID1: "census_incomplete",
        ID2: "census_incomplete",
    }


def test_report_from_another_census_is_stale(tmp_path: pathlib.Path) -> None:
    """A report whose census hash differs from census.toml is stale."""
    _write_reach(tmp_path, [{"id": ID1}, {"id": ID2}], census_sha="zz")
    _write_census(tmp_path)
    assert _demote(tmp_path) == {ID1: "stale", ID2: "stale"}


def test_routine_with_no_measured_source_is_demoted(
    tmp_path: pathlib.Path,
) -> None:
    """No measured source means no row is shown to reach it, even with no
    case-taken lines."""
    _write_reach(
        tmp_path,
        [{"id": ID1, "taken": 0, "unmeasured": True}, {"id": ID2}],
    )
    assert _demote(tmp_path) == {ID1: "unmeasured"}


def test_demoted_partial_routine_is_not_counted_unreached(
    tmp_path: pathlib.Path,
) -> None:
    """Only routines mapped in full reach the unreached level."""
    manifest, inv = _mini(tmp_path, S.PARTIAL, ("One", "Two"))
    entry = dataclasses.replace(
        manifest.entries[0], routine_map_partial=("Two",)
    )
    manifest = dataclasses.replace(manifest, entries=(entry,))
    t = routine_table.build_table(
        manifest,
        inv,
        tmp_path,
        oracle_ids=({ID1, ID2}, set()),
        gaps=[],
        reach_demoted={ID1: "unreached", ID2: "unreached"},
    )
    row = _row(t)
    assert row["routines_oracle_exact_unreached"] == 1
    assert row["routines_oracle_exact"] == 0


# --- the generator (benchmarks/fortran_mesa/coverage/oracle_reach.py) ---

_TOOL = pathlib.Path(__file__).resolve().parents[2] / (
    "benchmarks/fortran_mesa/coverage"
)


def _tool() -> Any:
    if str(_TOOL) not in sys.path:
        sys.path.insert(0, str(_TOOL))
    return importlib.import_module("oracle_reach")


def _case(path: pathlib.Path, cid: str, status: str, **routines: Any) -> None:
    body = {
        "case_id": cid,
        "status": status,
        "routines": {k: {"hit_lines": v} for k, v in routines.items()},
    }
    path.write_text(json.dumps(body), encoding="utf-8")


def test_key_replaces_only_the_first_separator() -> None:
    """A parent::name id keeps its inner separator in the census key."""
    assert _tool()._key("a/b.f90::p::c") == "a/b.f90:p::c"


def test_census_counts_only_ok_cases_and_unions_lines(
    tmp_path: pathlib.Path,
) -> None:
    """Failed cases and underscore files do not enter the census."""
    _case(tmp_path / "a.json", "s/a", "ok", **{"f.f90:r": [1, 2]})
    _case(tmp_path / "b.json", "s/b", "ok", **{"f.f90:r": [2, 3]})
    _case(tmp_path / "c.json", "s/c", "ref_mismatch", **{"f.f90:r": [9]})
    _case(tmp_path / "_cat.json", "s/d", "ok", **{"f.f90:r": [8]})
    cen = _tool().load_census(tmp_path)
    assert cen["ids"] == ["s/a", "s/b"]
    assert cen["cases"] == 2
    assert cen["taken"]["f.f90:r"] == {"1", "2", "3"}
    assert cen["sha"] == _tool().case_set_sha256(["s/b", "s/a"])


def _fake_mapper() -> Any:
    rows = [
        ["Outer", "function", "", 1, 30],
        ["read_dbl", "function", "Outer", 5, 9],
    ]
    keys = {
        f"f.f90:{aggregate_gcov.canonical_routine_id(r, rows)}": object()
        for r in rows
    }
    return types.SimpleNamespace(
        files={"f.f90": {"routines": rows}}, routines_by_key=keys
    )


def test_bare_name_of_a_contained_routine_resolves_to_its_census_key() -> None:
    """The taxonomy may name a contained procedure without its parent."""
    tool = _tool()
    key = tool.resolve_key("f.f90::read_dbl", _fake_mapper())
    assert key == "f.f90:Outer::read_dbl"


def test_unknown_routine_id_is_refused_not_treated_as_unreached() -> None:
    """An id that names no routine must stop the report."""
    with pytest.raises(SystemExit):
        _tool().resolve_key("f.f90::nope", _fake_mapper())


def test_report_refuses_an_empty_census(tmp_path: pathlib.Path) -> None:
    """A census with no finished case would mark every routine reached."""
    tool = _tool()
    with pytest.raises(SystemExit):
        tool.build_report(
            "eos", tool.load_census(tmp_path), tmp_path, _fake_mapper()
        )


def test_source_with_rows_differing_under_coverage_reaches_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows that changed under coverage void that source's reach."""
    tool = _tool()
    monkeypatch.setattr(
        tool,
        "exact_entries",
        lambda _m: [{"reference": REF, "routines": ["f.f90::Outer"]}],
    )
    hits = tmp_path / "hits"
    hits.mkdir()
    (hits / "x.json").write_text(
        json.dumps(
            {
                "reference": REF,
                "reference_sha256": "0",
                "rows": 3,
                "rows_differing_under_coverage": [2],
                "routines": {"f.f90:Outer": ["1", "2"]},
            }
        )
    )
    _case(tmp_path / "a.json", "s/a", "ok", **{"f.f90:Outer": [1, 2]})
    text = tool.build_report(
        "eos", tool.load_census(tmp_path), hits, _fake_mapper()
    )
    rep = tomllib.loads(text)
    ent = rep["routine"][0]
    assert ent["sources"] == []
    assert ent["unmeasured_sources"] == [REF]
    assert ent["unreached_count"] == 2


def test_link_into_an_overlay_cache_is_refused(tmp_path: pathlib.Path) -> None:
    """A dangling cache link that resolves into the overlay is a leak."""
    tool = _tool()
    overlay = tmp_path / "overlay"
    (overlay / "data" / "eosPC_support_data" / "cache").mkdir(parents=True)
    run = tmp_path / "run"
    run.mkdir()
    (run / "EXCOR7.bin").symlink_to(
        overlay / "data" / "eosPC_support_data" / "cache" / "EXCOR7.bin"
    )
    with pytest.raises(SystemExit):
        tool.check_links(run, overlay)
    (run / "EXCOR7.bin").unlink()
    (run / "EXCOR7.bin").symlink_to(tmp_path / "private.bin")
    tool.check_links(run, overlay)
