# SPDX-License-Identifier: GPL-3.0-or-later
"""Case-reached routine level from the MESA census (`#174`, `#1666`)."""

from __future__ import annotations

import pathlib
import tomllib

import pytest

from spyres.testing.inventory import (
    _case_reached,
    _oracle_reach,
    port_manifest,
    routine_inventory,
    routine_table,
)

from .test_oracle_reach import _case, _tool, _write_census
from .test_routine_evidence import _mini, _row

PATH = "star/private/x.f90"


def _sha(ids: list[str]) -> str:
    return _case_reached._case_set_sha256(ids)


def _write_map(
    root: pathlib.Path,
    masks: dict[str, str],
    *,
    cases: tuple[str, ...] = ("a/x", "a/y"),
    complete: bool = True,
    census_sha: str | None = None,
    unit: str = _oracle_reach.TAKEN_UNIT,
) -> None:
    measured = cases if complete else cases[:1]
    sha = census_sha or _sha(list(cases))
    _write_census(root, target=cases, measured=measured, sha=sha)
    lines = [
        "schema_version = 1",
        "[census]",
        f'case_set_sha256 = "{_sha(list(cases))}"',
        f'taken_unit = "{unit}"',
        f"cases = {list(cases)}",
        "[routines]",
        *(f'"{k}" = "{v}"' for k, v in masks.items()),
    ]
    path = root / _case_reached.CASE_REACHED_RELPATH
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_map_bits_count_only_strict_pass_cases(tmp_path: pathlib.Path) -> None:
    """Bit i is cases[i]; a routine only non-pass cases ran is left out."""
    _write_map(tmp_path, {f"{PATH}:One": "3", f"{PATH}:Two": "2"})
    state, keys, n = _case_reached.reached_keys(tmp_path, {"a/x"})
    assert (state, keys, n) == ("current", {f"{PATH}:One": 1}, 1)
    state, keys, n = _case_reached.reached_keys(tmp_path, {"a/x", "a/y"})
    assert keys == {f"{PATH}:One": 2, f"{PATH}:Two": 1}
    assert n == 2


@pytest.mark.parametrize(
    ("kind", "state"),
    [
        ("absent", "missing"),
        ("other_census", "stale"),
        ("incomplete", "census_incomplete"),
        ("raw_lines", "stale"),
    ],
)
def test_map_fails_closed_unless_current(
    tmp_path: pathlib.Path, kind: str, state: str
) -> None:
    """A missing, stale, raw-line or provisional map credits no routine."""
    if kind == "other_census":
        _write_map(tmp_path, {f"{PATH}:One": "3"}, census_sha="ab")
    elif kind == "incomplete":
        _write_map(tmp_path, {f"{PATH}:One": "3"}, complete=False)
    elif kind == "raw_lines":
        _write_map(tmp_path, {f"{PATH}:One": "3"}, unit="lines")
    got = _case_reached.reached_keys(tmp_path, {"a/x", "a/y"})
    assert got == (state, {}, 0)


def test_table_splits_reached_routines_by_mapping_level(
    tmp_path: pathlib.Path,
) -> None:
    """Full routines are case-reached; the others are counted apart."""
    manifest, inv = _mini(tmp_path, ("One",))
    inv["files"][PATH]["routines"].append(["Three", "subroutine", "", 21, 25])
    keys = {f"{PATH}:One": 2, f"{PATH}:Two": 1}
    t = routine_table.build_table(
        manifest,
        inv,
        tmp_path,
        oracle_ids=(set(), set()),
        gaps=[],
        case_reached=("current", keys, 2),
    )
    row = _row(t)
    assert row["routines_case_reached"] == 1
    assert row["lines_case_reached"] == 10
    assert row["routines_case_reached_not_full"] == 1
    assert row["routines_case_reached_na"] == 0
    assert t["header"]["case_reached_state"] == "current"
    assert t["header"]["case_reached_pass_cases"] == 2


def test_table_without_a_map_counts_nothing_reached(
    tmp_path: pathlib.Path,
) -> None:
    """With no committed map the level is empty and the state says why."""
    manifest, inv = _mini(tmp_path, ("One", "Two"))
    t = routine_table.build_table(
        manifest, inv, tmp_path, oracle_ids=(set(), set()), gaps=[]
    )
    assert _row(t)["routines_case_reached"] == 0
    assert t["header"]["case_reached_state"] == "missing"
    assert "state `missing`" in routine_table.render_markdown(t)


def test_tool_writes_case_masks_and_refuses_another_census(
    tmp_path: pathlib.Path,
) -> None:
    """The generator writes one mask per routine any case executed."""
    tool = _tool()
    _case(tmp_path / "a.json", "s/a", "ok", **{"f.f90:r": [1], "f.f90:q": []})
    _case(tmp_path / "b.json", "s/b", "ok", **{"f.f90:r": [2]})
    _case(tmp_path / "c.json", "s/c", "ok", **{"f.f90:p": [5]})
    cen = tool.load_census(tmp_path)
    raw = tomllib.loads(tool.case_reached_toml(cen, cen["sha"]))
    assert raw["census"]["cases"] == ["s/a", "s/b", "s/c"]
    assert raw["census"]["case_set_sha256"] == _sha(["s/a", "s/b", "s/c"])
    assert raw["routines"] == {"f.f90:p": "4", "f.f90:r": "3"}
    with pytest.raises(SystemExit, match="census"):
        tool.case_reached_toml(cen, "0" * 64)


def test_map_is_not_read_as_a_module_reach_report(
    tmp_path: pathlib.Path,
) -> None:
    """The reach gate skips the census and the case-reached map."""
    _write_map(tmp_path, {f"{PATH}:One": "3"})
    assert _oracle_reach.load_reports(tmp_path) == []


def test_committed_map_is_current_and_every_key_names_a_routine() -> None:
    """The committed map matches the census and joins to the inventory."""
    repo = pathlib.Path(__file__).resolve().parents[2]
    data = _case_reached.load(repo)
    assert data["state"] == "current"
    table = routine_table.build_table(
        port_manifest.load_port_manifest_from_repo(repo),
        routine_inventory.load_inventory(
            repo / routine_inventory.INVENTORY_RELPATH
        ),
        repo,
        oracle_ids=(set(), set()),
        gaps=[],
        reach_demoted={},
    )
    total = sum(
        table["engine"][f"routines_{lv}"]
        for lv in ("case_reached", "case_reached_not_full", "case_reached_na")
    )
    assert total > 0
    every = sum(
        f[f"routines_{lv}"]
        for f in table["files"]
        for lv in ("case_reached", "case_reached_not_full", "case_reached_na")
    )
    pass_cases = _case_reached.strict_pass_cases(repo)
    pass_mask = sum(
        1 << i for i, c in enumerate(data["cases"]) if c in pass_cases
    )
    assert every == sum(1 for m in data["masks"].values() if m & pass_mask)
