# SPDX-License-Identifier: GPL-3.0-or-later
"""Oracle evidence, status ceiling, and backlog attribution (`#611`)."""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from spyres.testing.inventory import (
    port_manifest,
    routine_backlog,
    routine_gate,
    routine_inventory,
    routine_na,
    routine_table,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
S = port_manifest.PortStatus


@pytest.mark.parametrize(
    ("routines", "mapped", "oracle", "expected"),
    [
        (0, 0, 0, None),
        (4, 0, 0, None),
        (4, 1, 1, S.PARTIAL),
        (4, 3, 3, S.PARTIAL),
        (4, 4, 0, S.PORTED_UNCHECKED),
        (4, 4, 3, S.PORTED_UNCHECKED),
        (4, 4, 4, S.KERNEL_REFERENCE_VECTORS),
    ],
)
def test_status_ceiling_follows_the_documented_rule(
    routines: int, mapped: int, oracle: int, expected: S | None
) -> None:
    """None mapped gives no claim; all mapped and all oracle gives vectors."""
    assert routine_table.status_ceiling(routines, mapped, oracle) == expected


def _mini(
    tmp_path: pathlib.Path, status: S, keys: tuple[str, ...]
) -> tuple[port_manifest.PortManifest, dict[str, Any]]:
    (tmp_path / "crates").mkdir(exist_ok=True)
    (tmp_path / "crates" / "a.rs").write_text(
        "pub fn f_one() {}\npub fn f_two() {}\n", encoding="utf-8"
    )
    entry = port_manifest.PortManifestEntry(
        upstream_path="star/private/x.f90",
        module="star",
        upstream_lines=30,
        upstream_sha256="0" * 64,
        status=status,
        spyres_files=("crates/a.rs",),
        routine_map=tuple(
            (k, f"crates/a.rs::f_{n}")
            for k, n in zip(keys, ("one", "two"), strict=False)
        ),
    )
    manifest = port_manifest.PortManifest(
        schema_version=1,
        upstream_version="r26.4.1",
        upstream_commit="c",
        archive_md5="m",
        entries=(entry,),
    )
    inv = {
        "files": {
            "star/private/x.f90": {
                "lines": 30,
                "outside": 10,
                "routines": [
                    ["One", "subroutine", "", 1, 10],
                    ["Two", "subroutine", "", 11, 20],
                ],
            }
        }
    }
    return manifest, inv


def _row(table: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = table["files"][0]
    return row


def test_oracle_level_needs_a_listed_routine_id_and_a_mapped_target(
    tmp_path: pathlib.Path,
) -> None:
    """Only listed ids of mapped routines count; lines use the span."""
    manifest, inv = _mini(tmp_path, S.PARTIAL, ("One", "Two"))
    ids = {"star/private/x.f90::One", "star/private/x.f90::Unmapped"}
    t = routine_table.build_table(
        manifest,
        inv,
        tmp_path,
        oracle_ids=(ids, set()),
        gaps=[],
        reach_demoted={},
    )
    row = _row(t)
    assert (row["routines_full"], row["routines_oracle_exact"]) == (2, 1)
    assert row["lines_oracle_exact"] == 10
    assert row["ceiling"] == "ported_unchecked"
    assert t["engine"]["routines_oracle_exact"] == 1


def test_print_precision_evidence_does_not_raise_the_ceiling(
    tmp_path: pathlib.Path,
) -> None:
    """Print-only oracle ids are counted apart and never reach vectors."""
    manifest, inv = _mini(tmp_path, S.PARTIAL, ("One", "Two"))
    both = {"star/private/x.f90::One", "star/private/x.f90::Two"}
    t = routine_table.build_table(
        manifest, inv, tmp_path, oracle_ids=(set(), both), gaps=[]
    )
    row = _row(t)
    assert (row["routines_oracle_exact"], row["routines_oracle_print"]) == (
        0,
        2,
    )
    assert row["ceiling"] == "ported_unchecked"
    t = routine_table.build_table(
        manifest,
        inv,
        tmp_path,
        oracle_ids=(both, both),
        gaps=[],
        reach_demoted={},
    )
    row = _row(t)
    assert (row["routines_oracle_exact"], row["routines_oracle_print"]) == (
        2,
        0,
    )
    assert row["ceiling"] == "kernel_reference_vectors"


def test_oracle_level_ignores_unmapped_routines(
    tmp_path: pathlib.Path,
) -> None:
    """A listed id without a map entry gives no oracle evidence."""
    manifest, inv = _mini(tmp_path, S.PARTIAL, ("One",))
    ids = {"star/private/x.f90::Two"}
    t = routine_table.build_table(
        manifest,
        inv,
        tmp_path,
        oracle_ids=(ids, set()),
        gaps=[],
        reach_demoted={},
    )
    assert _row(t)["routines_oracle_exact"] == 0
    assert _row(t)["ceiling"] == "partial"


def test_ceiling_report_lists_exceeding_and_raise_candidate_files(
    tmp_path: pathlib.Path,
) -> None:
    """Status above the ceiling and fully mapped partial files are listed."""
    manifest, inv = _mini(tmp_path, S.KERNEL_REFERENCE_VECTORS, ("One", "Two"))
    t = routine_table.build_table(
        manifest, inv, tmp_path, oracle_ids=(set(), set()), gaps=[]
    )
    rep = t["ceiling"]
    assert [f["ceiling"] for f in rep["files_exceeding_ceiling"]] == [
        "ported_unchecked"
    ]
    assert rep["raise_candidates"] == []
    manifest, inv = _mini(tmp_path, S.PARTIAL, ("One", "Two"))
    t = routine_table.build_table(
        manifest, inv, tmp_path, oracle_ids=(set(), set()), gaps=[]
    )
    assert t["ceiling"]["files_exceeding_ceiling"] == []
    assert len(t["ceiling"]["raise_candidates"]) == 1


def test_ceiling_report_makes_no_claim_for_files_without_mapped_routines(
    tmp_path: pathlib.Path,
) -> None:
    """A ported file with no mapped routine is counted, not flagged."""
    manifest, inv = _mini(tmp_path, S.PORTED_UNCHECKED, ())
    t = routine_table.build_table(
        manifest, inv, tmp_path, oracle_ids=(set(), set()), gaps=[]
    )
    rep = t["ceiling"]
    assert rep["files_exceeding_ceiling"] == []
    assert rep["ported_files_without_ceiling_claim"] == 1


def _backlog() -> list[dict[str, Any]]:
    def row(path: str, name: str) -> dict[str, Any]:
        return {"upstream_path": path, "routine": name}

    return [
        row("star/private/a.f90", "build_thing_model"),
        row("star/private/a.f90", "get"),
        row("star/private/b.f90", "shared_routine"),
        row("star/private/c.f90", "shared_routine"),
        row("star/private/d_module.f90", "other_routine"),
        row("star/private/d_module.f90", "second_routine"),
    ]


def test_attribution_by_routine_file_and_ambiguity() -> None:
    """Routine names match alone; shared names need a file; short never."""
    rows = _backlog()
    gaps = [
        ("star/c1", "Diagnostic run lacks build_thing_model (#1)."),
        ("star/c2", "Uses get and shared_routine without a file."),
        ("star/c3", "shared_routine in star/private/c.f90 differs."),
        ("star/c4", "Needs d_module.f90 to be ported."),
    ]
    routine_backlog.attribute(rows, gaps)
    got = {(r["upstream_path"], r["routine"]): r for r in rows}
    assert got["star/private/a.f90", "build_thing_model"]["cases"] == [
        "star/c1"
    ]
    assert got["star/private/a.f90", "get"]["cases"] == []
    assert got["star/private/b.f90", "shared_routine"]["cases"] == []
    shared_c = got["star/private/c.f90", "shared_routine"]
    assert (shared_c["cases"], shared_c["basis"]) == (["star/c3"], "routine")
    for name in ("other_routine", "second_routine"):
        r = got["star/private/d_module.f90", name]
        assert (r["cases"], r["basis"]) == (["star/c4"], "file")


def test_committed_table_oracle_counts_do_not_exceed_mapped_counts() -> None:
    """Oracle evidence is a subset of mapped evidence everywhere."""
    manifest = port_manifest.load_port_manifest_from_repo(REPO_ROOT)
    inv = routine_inventory.load_inventory(
        REPO_ROOT / routine_inventory.INVENTORY_RELPATH
    )
    t = routine_table.build_table(manifest, inv, REPO_ROOT)
    for f in t["files"]:
        assert f["routines_oracle_exact"] <= f["routines_full"], f
        assert f["lines_oracle_exact"] <= f["lines_full"]
    for mod, m in t["modules"].items():
        assert m["routines_oracle_exact"] <= m["routines_full"], mod
    exact, printed = routine_table.oracle_routine_ids(REPO_ROOT, manifest)
    assert not exact & printed
    for f in t["files"]:
        assert (
            f["routines_oracle_exact"] + f["routines_oracle_print"]
            <= f["routines_full"]
        ), f
    listed = {i for i in exact if i.split("::")[0] in inv["files"]}
    assert t["engine"]["routines_oracle_exact"] <= len(listed)
    core = port_manifest.CORE_ENGINE_MODULES
    for b in t["backlog"]:
        entry = next(
            e for e in manifest.entries if e.upstream_path == b["upstream_path"]
        )
        assert entry.module in core
        assert entry.status.value in routine_backlog.BACKLOG_STATUSES


def _dup_inventory() -> dict[str, Any]:
    return {
        "files": {
            "star/private/x.f90": {
                "lines": 60,
                "outside": 0,
                "routines": [
                    ["outer_a", "subroutine", "", 1, 20],
                    ["check", "subroutine", "outer_a", 5, 8],
                    ["outer_b", "subroutine", "", 21, 40],
                    ["check", "subroutine", "outer_b", 25, 30],
                    ["check", "function", "outer_b", 31, 36],
                    ["solo", "subroutine", "", 41, 60],
                ],
            }
        }
    }


def _dup_manifest(
    tmp_path: pathlib.Path, keys: tuple[str, ...]
) -> port_manifest.PortManifest:
    (tmp_path / "crates").mkdir(exist_ok=True)
    (tmp_path / "crates" / "a.rs").write_text(
        "pub fn f_one() {}\n", encoding="utf-8"
    )
    entry = port_manifest.PortManifestEntry(
        upstream_path="star/private/x.f90",
        module="star",
        upstream_lines=60,
        upstream_sha256="0" * 64,
        status=S.PARTIAL,
        spyres_files=("crates/a.rs",),
        routine_map=tuple((k, "crates/a.rs::f_one") for k in keys),
    )
    return port_manifest.PortManifest(
        schema_version=1,
        upstream_version="r26.4.1",
        upstream_commit="c",
        archive_md5="m",
        entries=(entry,),
    )


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("outer_a::check", []),
        ("OUTER_A::Check", []),
        ("solo", []),
        ("check", ["ambiguous"]),
        ("outer_b::check", ["ambiguous"]),
        ("outer_a::nope", ["outer_a::nope"]),
        ("outer_b::solo", ["outer_b::solo"]),
    ],
)
def test_gate_accepts_parent_qualified_keys_and_rejects_ambiguous_bare_keys(
    tmp_path: pathlib.Path, key: str, expected: list[str]
) -> None:
    """Qualified keys name one contained procedure; bare duplicates fail."""
    manifest = _dup_manifest(tmp_path, (key,))
    got = routine_gate.collect_violations(manifest, _dup_inventory(), tmp_path)
    assert len(got) == len(expected)
    for v, want in zip(got, expected, strict=True):
        assert v.check == "routine_key"
        assert want in v.detail


def test_table_credits_only_the_qualified_contained_procedure(
    tmp_path: pathlib.Path,
) -> None:
    """``outer_a::check`` credits 4 lines, not the other two checks."""
    manifest = _dup_manifest(tmp_path, ("outer_a::check", "solo"))
    ids = {"star/private/x.f90::outer_a::check"}
    t = routine_table.build_table(
        manifest,
        _dup_inventory(),
        tmp_path,
        oracle_ids=(ids, set()),
        gaps=[],
        reach_demoted={},
    )
    row = _row(t)
    assert (row["routines_full"], row["routines_oracle_exact"]) == (2, 1)
    assert row["lines_full"] == 4 + 20
    assert row["lines_oracle_exact"] == 4


def test_table_credits_nothing_for_an_ambiguous_bare_key(
    tmp_path: pathlib.Path,
) -> None:
    """The gate flags a bare duplicate, so the table gives it no credit."""
    manifest = _dup_manifest(tmp_path, ("check",))
    t = routine_table.build_table(
        manifest, _dup_inventory(), tmp_path, oracle_ids=(set(), set()), gaps=[]
    )
    assert _row(t)["routines_full"] == 0


def _nest_inventory() -> dict[str, Any]:
    """A parent with a mapped and an unmapped child, plus outside lines."""
    return {
        "files": {
            "star/private/x.f90": {
                "lines": 60,
                "outside": 10,
                "routines": [
                    ["parent", "subroutine", "", 11, 50],
                    ["kid_a", "subroutine", "parent", 15, 24],
                    ["kid_b", "subroutine", "parent", 30, 34],
                    ["tail", "subroutine", "", 51, 60],
                ],
            }
        }
    }


def _nest_manifest(
    tmp_path: pathlib.Path,
    keys: tuple[str, ...],
    partial: tuple[str, ...] = (),
) -> port_manifest.PortManifest:
    (tmp_path / "crates").mkdir(exist_ok=True)
    (tmp_path / "crates" / "a.rs").write_text(
        "pub fn f_one() {}\n", encoding="utf-8"
    )
    entry = port_manifest.PortManifestEntry(
        upstream_path="star/private/x.f90",
        module="star",
        upstream_lines=60,
        upstream_sha256="0" * 64,
        status=S.PARTIAL,
        spyres_files=("crates/a.rs",),
        routine_map=tuple((k, "crates/a.rs::f_one") for k in keys),
        routine_map_partial=partial,
    )
    return port_manifest.PortManifest(
        schema_version=1,
        upstream_version="r26.4.1",
        upstream_commit="c",
        archive_md5="m",
        entries=(entry,),
    )


def test_own_lines_exclude_contained_procedures() -> None:
    """A parent's own lines are its span minus its children's spans."""
    rows = _nest_inventory()["files"]["star/private/x.f90"]["routines"]
    assert routine_table.own_lines(rows) == [40 - 15, 10, 5, 10]
    assert sum(routine_table.own_lines(rows)) + 10 == 60


def test_mapped_parent_does_not_credit_unmapped_children(
    tmp_path: pathlib.Path,
) -> None:
    """Mapping ``parent`` credits 25 lines; a child adds only its own."""
    manifest = _nest_manifest(tmp_path, ("parent",))
    t = routine_table.build_table(
        manifest,
        _nest_inventory(),
        tmp_path,
        oracle_ids=(set(), set()),
        gaps=[],
    )
    row = _row(t)
    assert (row["routines_full"], row["lines_full"]) == (1, 25)
    assert row["lines_unmapped"] == 10 + 5 + 10
    assert row["lines_in_routines"] == 50
    manifest = _nest_manifest(tmp_path, ("parent", "parent::kid_a"))
    t = routine_table.build_table(
        manifest,
        _nest_inventory(),
        tmp_path,
        oracle_ids=(set(), set()),
        gaps=[],
    )
    assert _row(t)["lines_full"] == 35


def test_partial_marker_moves_a_mapped_routine_to_its_own_level(
    tmp_path: pathlib.Path,
) -> None:
    """Partial routines are neither full nor unmapped, and cap the ceiling."""
    manifest = _nest_manifest(tmp_path, ("tail", "solo_x"), ("tail",))
    t = routine_table.build_table(
        manifest,
        _nest_inventory(),
        tmp_path,
        oracle_ids=(set(), set()),
        gaps=[],
    )
    row = _row(t)
    assert (row["routines_full"], row["routines_partial"]) == (0, 1)
    assert (row["lines_partial"], row["lines_unmapped"]) == (10, 40)
    assert row["ceiling"] == "partial"
    assert t["engine"]["pct_lines_partial"] == _pct(10, 60)
    assert t["engine"]["pct_lines_full"] == 0.0


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1)


def test_partial_routine_blocks_the_raise_and_gets_no_oracle_credit(
    tmp_path: pathlib.Path,
) -> None:
    """A file with one partial routine is not a raise candidate."""
    keys = ("parent", "parent::kid_a", "parent::kid_b", "tail")
    manifest = _nest_manifest(tmp_path, keys, ("tail",))
    ids = {"star/private/x.f90::tail"}
    t = routine_table.build_table(
        manifest,
        _nest_inventory(),
        tmp_path,
        oracle_ids=(ids, set()),
        gaps=[],
        reach_demoted={},
    )
    assert _row(t)["routines_oracle_exact"] == 0
    assert t["ceiling"]["raise_candidates"] == []
    manifest = _nest_manifest(tmp_path, keys)
    t = routine_table.build_table(
        manifest,
        _nest_inventory(),
        tmp_path,
        oracle_ids=(set(), set()),
        gaps=[],
    )
    assert _row(t)["ceiling"] == "ported_unchecked"
    assert len(t["ceiling"]["raise_candidates"]) == 1


def _na(routine: str, parent: str = "") -> routine_na.NotApplicable:
    return routine_na.NotApplicable(
        "star/private/x.f90", routine, "stub", "empty", parent=parent
    )


def test_na_routines_stay_in_the_denominator_and_do_not_block_the_ceiling(
    tmp_path: pathlib.Path,
) -> None:
    """N/A is its own level; both fractions are reported; ceiling ignores it."""
    manifest = _nest_manifest(tmp_path, ("parent", "parent::kid_a", "tail"))
    na = [_na("kid_b", "parent")]
    t = routine_table.build_table(
        manifest,
        _nest_inventory(),
        tmp_path,
        oracle_ids=(set(), set()),
        gaps=[],
        na_entries=na,
    )
    row = _row(t)
    assert (row["routines_na"], row["lines_na"]) == (1, 5)
    assert (row["routines_full"], row["lines_full"]) == (3, 45)
    assert row["ceiling"] == "ported_unchecked"
    eng = t["engine"]
    assert eng["pct_lines_na"] == _pct(5, 60)
    assert eng["pct_lines_full"] == _pct(45, 60)
    assert eng["pct_lines_full_excl_na"] == _pct(45, 55)


def test_na_routine_is_never_counted_as_mapped(tmp_path: pathlib.Path) -> None:
    """A routine both mapped and declared N/A is reported as N/A only."""
    manifest = _nest_manifest(tmp_path, ("tail",))
    t = routine_table.build_table(
        manifest,
        _nest_inventory(),
        tmp_path,
        oracle_ids=(set(), set()),
        gaps=[],
        na_entries=[_na("tail")],
    )
    assert (_row(t)["routines_full"], _row(t)["routines_na"]) == (0, 1)


def test_gate_rejects_bad_partial_names_and_na_declarations(
    tmp_path: pathlib.Path,
) -> None:
    """Partial names must be map keys; N/A must exist and not be mapped."""
    inv = _nest_inventory()
    manifest = _nest_manifest(tmp_path, ("tail",), ("tail", "other"))
    errs = routine_gate.structural_errors(manifest, inv, [])
    assert len(errs) == 1 and "'other'" in errs[0]
    errs = routine_gate.structural_errors(
        manifest, inv, [_na("tail"), _na("ghost"), _na("kid_a", "parent")]
    )
    assert any("also in routine_map" in e for e in errs)
    assert any("'ghost' matches 0" in e for e in errs)
    assert len(errs) == 3
    manifest = _nest_manifest(tmp_path, ("tail",))
    assert routine_gate.structural_errors(manifest, inv, []) == []


def test_na_file_is_read_with_its_schema(tmp_path: pathlib.Path) -> None:
    """Entries carry path, routine, category, reason, and optional span."""
    path = tmp_path / "na.toml"
    assert routine_na.load_na(path) == []
    path.write_text(
        '[[na]]\nupstream_path = "a.f90"\nroutine = "r"\nparent = "p"\n'
        'first = 3\nlast = 9\ncategory = "stub"\nreason = "empty"\n',
        encoding="utf-8",
    )
    (got,) = routine_na.load_na(path)
    assert (got.key(), got.first, got.last) == ("p::r", 3, 9)

    path.write_text(
        '[[na]]\nupstream_path = "b.f"\nroutine = ""\nparent = ""\n'
        'first = 10\nlast = 20\ncategory = "offline_builder"\n'
        'reason = "unnamed blockdata"\n',
        encoding="utf-8",
    )
    (unnamed,) = routine_na.load_na(path)
    assert (unnamed.routine, unnamed.key(), unnamed.first, unnamed.last) == (
        "",
        "",
        10,
        20,
    )
    routines = [["r1", "subroutine", "", 1, 9], ["", "blockdata", "", 10, 20]]
    assert routine_na.na_row_ids([unnamed], "b.f", routines) == {
        id(routines[1])
    }

    path.write_text(
        '[[na]]\nupstream_path = "b.f"\nroutine = ""\n'
        'category = "offline_builder"\nreason = "missing span"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"first.*last"):
        routine_na.load_na(path)

    path.write_text(
        '[[na]]\nupstream_path = "a.f90"\ncategory = "stub"\n'
        'reason = "missing routine"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="routine"):
        routine_na.load_na(path)

    path.write_text('[[na]]\nroutine = "r"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="upstream_path"):
        routine_na.load_na(path)


def test_manifest_round_trips_and_verifies_routine_map_partial(
    tmp_path: pathlib.Path,
) -> None:
    """The key is rendered, reloaded, and checked like ``routine_map``."""
    manifest = _nest_manifest(tmp_path, ("tail",), ("tail",))
    path = tmp_path / "m.toml"
    path.write_text(port_manifest.dump_port_manifest(manifest))
    back = port_manifest.load_port_manifest(path)
    assert back.entries[0].routine_map_partial == ("tail",)
    bad = _nest_manifest(tmp_path, ("tail",), ("nope",))
    errs = port_manifest.verify_port_manifest(bad, repo_root=tmp_path)
    assert any("routine_map_partial['nope']" in e for e in errs)
