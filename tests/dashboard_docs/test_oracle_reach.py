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

from spyres.testing.inventory import _oracle_reach, routine_table

from .test_routine_evidence import _mini, _row

sys.path.insert(
    0,
    str(
        pathlib.Path(__file__).resolve().parents[2]
        / "benchmarks/fortran_mesa/coverage"
    ),
)
import aggregate_gcov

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
    unit: str = _oracle_reach.TAKEN_UNIT,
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
        f'taken_unit = "{unit}"',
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
    manifest, inv = _mini(tmp_path, ("One", "Two"))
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
    assert row["status"] == "full"
    assert t["engine"]["routines_oracle_exact_unreached"] == 1


def test_markdown_states_which_modules_have_a_reach_report(
    tmp_path: pathlib.Path,
) -> None:
    """The generated page lists each credited module and its report state."""
    manifest, inv = _mini(tmp_path, ("One", "Two"))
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


def test_report_in_raw_line_units_is_stale(tmp_path: pathlib.Path) -> None:
    """A report whose case-taken sets were not body-filtered is stale."""
    _write_reach(tmp_path, [{"id": ID1}, {"id": ID2}], unit="lines")
    assert _demote(tmp_path) == {ID1: "stale", ID2: "stale"}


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
    manifest, inv = _mini(tmp_path, ("One", "Two"))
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


_FREE_SRC = """module m
  use foo
  implicit none
  integer :: n = 3
  type :: t
     real(dp) :: a
  end type t
  interface
     subroutine cb(x)
       real :: x
     end subroutine cb
  end interface
contains
  logical function ok(s)
     type (star_info), pointer :: s
     ok = (s% a == 0d0) &
        .and. .true.
  end function ok
  subroutine sub(a, &
                 b)
     use bar, only: baz
     integer, intent(in) :: a
     value = 3
     data(1) = 2
     if (a > 0) then
        call foo(a)
     end if
     !$omp parallel do
     @:ASSERT(a > 0)
  end subroutine sub
end module m
"""


def _body_lines() -> Any:
    _tool()
    return importlib.import_module("body_lines")


def test_body_lines_drop_headers_ends_uses_and_declarations() -> None:
    """Only executable statements (with their continuations) are kept."""
    got = _body_lines().body_statement_lines(_FREE_SRC, "m/private/m.f90")
    # 16-17 assignment and continuation, 23-24 keyword-named variables,
    # 25-27 block statements, 29 fypp macro; not 19-20 (header and its
    # continuation), 21 (use), 22 (declaration), 30 (end subroutine).
    assert sorted(got) == [16, 17, 23, 24, 25, 26, 27, 29]


def test_body_lines_read_fixed_form_continuations_and_comments() -> None:
    """Fixed-form sources continue in column 6 and comment in column 1."""
    src = (
        "      subroutine srdist(a,\n"
        "     *   b)\n"
        "      implicit double precision (a-h,o-z)\n"
        "      dimension a(10)\n"
        "      real*8 x, y(3)\n"
        "      common /blk/ q\n"
        "c     comment\n"
        "      x = 1\n"
        "      call g(a,\n"
        "     *  b)\n"
        "   10 continue\n"
        "      end\n"
    )
    got = _body_lines().body_statement_lines(src, "adipls/srdist.d.f")
    assert sorted(got) == [8, 9, 10, 11]


def _mesa_tree(root: pathlib.Path) -> pathlib.Path:
    src = root / "mesa" / "m/private/m.f90"
    src.parent.mkdir(parents=True)
    src.write_text(_FREE_SRC, encoding="utf-8")
    return root / "mesa"


def test_census_with_body_filter_drops_header_and_end_hits(
    tmp_path: pathlib.Path,
) -> None:
    """A case that hit only a header or end line has not taken the routine."""
    tool = _tool()
    body = tool.BodyFilter(_mesa_tree(tmp_path))
    hits = tmp_path / "hits"
    hits.mkdir()
    key = "m/private/m.f90:sub"
    _case(hits / "a.json", "s/a", "ok", **{key: [19, 21, 30]})
    _case(hits / "b.json", "s/b", "ok", **{key: [19, 23, 30]})
    cen = tool.load_census(hits, body)
    assert cen["taken"][key] == {"23"}
    assert cen["cases_by_key"][key] == {"s/b"}
    assert cen["taken_unit"] == "body_statements"
    assert tool.load_census(hits)["cases_by_key"][key] == {"s/a", "s/b"}


def test_body_filter_refuses_a_file_missing_from_the_source_tree(
    tmp_path: pathlib.Path,
) -> None:
    """A hit that cannot be classified fails closed, never kept by default."""
    tool = _tool()
    body = tool.BodyFilter(_mesa_tree(tmp_path))
    with pytest.raises(SystemExit, match="not in the MESA source tree"):
        body.keep("m/private/absent.f90:sub", "3")
    # The census line is built so the upstream-citation scan, which reads
    # `<file>.f90:<line>` literals, does not take this synthetic tree's
    # path for a MESA 26.4.1 citation.
    census_line = ":".join(("m/private/m.f90", "23"))
    assert body.keep("m/private/x.f90:init", census_line)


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


def _prov_case(
    path: pathlib.Path,
    cid: str,
    *,
    overlay_dir: str,
    cold: bool,
    build_sha: str,
    lines: list[int],
) -> None:
    body = {
        "case_id": cid,
        "status": "ok",
        "caches_dir_started_empty": cold,
        "provenance": {
            "overlay_dir": overlay_dir,
            "build_summary_sha256": build_sha,
        },
        "routines": {"f.f90:r": {"hit_lines": lines}},
    }
    path.write_text(json.dumps(body), encoding="utf-8")


def test_load_census_merges_mixed_provenance_and_prefers_cold(
    tmp_path: pathlib.Path,
) -> None:
    """Mixed local/hosted dirs merge, prefer cold on overlap, no paths leak."""
    tool = _tool()
    hosted = tmp_path / "hosted"
    local = tmp_path / "local"
    hosted.mkdir()
    local.mkdir()
    _prov_case(
        hosted / "a.json",
        "s/a",
        overlay_dir="/mnt/mesa-ci/gcov-overlay",
        cold=True,
        build_sha="hostedsha1234",
        lines=[1, 2],
    )
    _prov_case(
        local / "a.json",
        "s/a",
        overlay_dir="/tmp/mesa-gcov-overlay",
        cold=False,
        build_sha="localsha5678",
        lines=[9],
    )
    _prov_case(
        local / "b.json",
        "s/b",
        overlay_dir="/tmp/mesa-gcov-overlay",
        cold=False,
        build_sha="localsha5678",
        lines=[3],
    )
    cen = tool.load_census([local, hosted])
    assert cen["ids"] == ["s/a", "s/b"]
    assert cen["taken"]["f.f90:r"] == {"1", "2", "3"}
    assert cen["provenance_counts"] == [
        {
            "environment": "hosted",
            "cache": "cold",
            "build_summary_sha256": "hostedsha1234",
            "cases": 1,
        },
        {
            "environment": "local",
            "cache": "warm",
            "build_summary_sha256": "localsha5678",
            "cases": 1,
        },
    ]
    summary = tool.format_provenance_summary(cen)
    assert "1 hosted/cold(hostedsha123)" in summary
    assert "1 local/warm(localsha5678)" in summary

    toml_text = tool.census_toml(cen, ["s/a", "s/b", "s/c"])
    assert "/mnt/" not in toml_text and "/tmp/" not in toml_text
    parsed = tomllib.loads(toml_text)
    assert parsed["provenance"] == cen["provenance_counts"]
    assert parsed["case"] == [
        {
            "id": "s/a",
            "environment": "hosted",
            "cache": "cold",
            "build_summary_sha256": "hostedsha1234",
        },
        {
            "id": "s/b",
            "environment": "local",
            "cache": "warm",
            "build_summary_sha256": "localsha5678",
        },
    ]

    repo = tmp_path / "repo"
    (repo / _oracle_reach.REACH_RELDIR).mkdir(parents=True)
    (repo / _oracle_reach.CENSUS_RELPATH).write_text(
        toml_text, encoding="utf-8"
    )
    loaded = _oracle_reach.load_census(repo)
    assert loaded["missing"] == ["s/c"]
    assert loaded["provenance"] == cen["provenance_counts"]


def test_generate_lines_preserves_mkdir_setup_and_strips_make_banner(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_generate_lines keeps mkdir setup steps while dropping make banners."""
    tool = _tool()
    sample = "\n".join(
        [
            "make[1]: Entering directory '/tmp/src'",
            "mkdir -p build/scratch_mesa/chem_data",
            "build/gen_chem_oracles mesa_26_4_1_chem_oracles.tsv build/scratch",
            "make: Leaving directory '/tmp/src'",
        ]
    )
    monkeypatch.setattr(
        tool.subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(stdout=sample),
    )
    lines = tool._generate_lines(tmp_path, ["MESA_DIR=/x"])
    assert lines == [
        "mkdir -p build/scratch_mesa/chem_data",
        "build/gen_chem_oracles mesa_26_4_1_chem_oracles.tsv build/scratch",
    ]


def test_shared_routine_across_two_module_reports_merges_reach(
    tmp_path: pathlib.Path,
) -> None:
    """Two reach reports for one id merge sources and intersect unreached."""
    _write_census(tmp_path)
    ref1 = tmp_path / REF
    ref2 = tmp_path / "benchmarks/fortran_mesa/eos/ref2.tsv"
    ref1.parent.mkdir(parents=True, exist_ok=True)
    ref2.parent.mkdir(parents=True, exist_ok=True)
    ref1.write_text("r1\n", encoding="utf-8")
    ref2.write_text("r2\n", encoding="utf-8")
    d1 = hashlib.sha256(ref1.read_bytes()).hexdigest()
    d2 = hashlib.sha256(ref2.read_bytes()).hexdigest()
    rdir = tmp_path / _oracle_reach.REACH_RELDIR
    (rdir / "m1.toml").write_text(
        "\n".join(
            [
                "schema_version = 1",
                "[census]",
                "cases = 2",
                f'case_set_sha256 = "{CENSUS_SHA}"',
                'taken_unit = "body_statements"',
                "[[source]]",
                f'reference = "{REF}"',
                f'reference_sha256 = "{d1}"',
                "[[routine]]",
                f'id = "{ID1}"',
                "case_taken_count = 3",
                "unreached_count = 1",
                "unreached = [10]",
                f'sources = ["{REF}"]',
                "unmeasured_sources = []",
                "[[routine]]",
                f'id = "{ID2}"',
                "case_taken_count = 2",
                "unreached_count = 1",
                "unreached = [20]",
                f'sources = ["{REF}"]',
                "unmeasured_sources = []",
            ]
        ),
        encoding="utf-8",
    )
    (rdir / "m2.toml").write_text(
        "\n".join(
            [
                "schema_version = 1",
                "[census]",
                "cases = 2",
                f'case_set_sha256 = "{CENSUS_SHA}"',
                'taken_unit = "body_statements"',
                "[[source]]",
                'reference = "benchmarks/fortran_mesa/eos/ref2.tsv"',
                f'reference_sha256 = "{d2}"',
                "[[routine]]",
                f'id = "{ID1}"',
                "case_taken_count = 3",
                "unreached_count = 1",
                "unreached = [11]",
                'sources = ["benchmarks/fortran_mesa/eos/ref2.tsv"]',
                "unmeasured_sources = []",
                "[[routine]]",
                f'id = "{ID2}"',
                "case_taken_count = 2",
                "unreached_count = 1",
                "unreached = [20]",
                'sources = ["benchmarks/fortran_mesa/eos/ref2.tsv"]',
                "unmeasured_sources = []",
            ]
        ),
        encoding="utf-8",
    )
    refs_map = {
        ID1: {REF, "benchmarks/fortran_mesa/eos/ref2.tsv"},
        ID2: {REF, "benchmarks/fortran_mesa/eos/ref2.tsv"},
    }
    dem = _oracle_reach.demotions(tmp_path, {ID1, ID2}, lambda: refs_map)
    assert dem == {ID2: "unreached"}
