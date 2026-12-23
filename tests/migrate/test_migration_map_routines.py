# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for wiring ``routine_table`` rows and deferred issues (#1822)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import urllib.request
from typing import Any

import pytest

from spyres import cli
from spyres.migrate import check, routines, schema, store
from spyres.testing.inventory import routine_inventory, routine_table

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
REAL_MAP_DIR: pathlib.Path = REPO_ROOT / "benchmarks" / "migration_map"
_SYNTH_SRC: str = "star/private/mod_a.f90"


def _write(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _seed_synthetic_repo(root: pathlib.Path) -> pathlib.Path:
    """Create a minimal synthetic repository with all routine levels."""
    rs_dir = root / "crates" / "spyres-star" / "src"
    _write(
        rs_dir / "evolve.rs",
        "pub fn sym_one() {}\npub fn sym_two() {}\npub fn sym_part() {}\n",
    )
    map_dir = root / "benchmarks" / "migration_map"
    _write(
        map_dir / "routines.toml",
        "schema_version = 1\n\n"
        "[[rows]]\n"
        'kind = "routine"\n'
        'mesa_name = "star/private/mod_a.f90::overridden_fn"\n'
        f'mesa_source = "{_SYNTH_SRC}:5-15"\n'
        'rust_target = "crates/spyres-star/src/evolve.rs::sym_one"\n'
        'python_name = ""\n'
        'status = "ported"\n'
        'transform = "rename:sym_one"\n'
        'evidence = "case:star/demo"\n'
        "issues = []\n"
        'notes = "Explicit override."\n',
    )
    _write(
        root / "benchmarks" / "history_harness" / "case_manifest.toml",
        '[[cases]]\nsuite = "star"\ncase = "demo"\n',
    )
    _write(
        root / "tests" / "migrate" / "test_migration_map_nonruntime.py",
        "def test_not_applicable_rows_accepted_with_no_runtime_effect():\n"
        "    pass\n",
    )
    _write(
        root / "benchmarks" / "migration_map_unevidenced_ratchet.toml",
        "schema_version = 1\n"
        'tracking_issue = "#2058"\n\n'
        "[max_unevidenced]\n"
        '"routine:partial" = 1\n'
        '"routine:ported" = 1\n',
    )

    dash_dir = root / "benchmarks" / "dashboard"
    _write(
        dash_dir / "port_manifest.toml",
        "[metadata]\n"
        "schema_version = 1\n"
        'upstream_version = "r26.4.1"\n'
        'upstream_commit = "c8c202662922a22b3efefa824473ad615c623afd"\n'
        f'archive_md5 = "{"0" * 32}"\n\n'
        "[[files]]\n"
        'upstream_path = "star/private/mod_a.f90"\n'
        'module = "star"\n'
        "upstream_lines = 80\n"
        f'upstream_sha256 = "{"a" * 64}"\n'
        'spyres_files = ["crates/spyres-star/src/evolve.rs"]\n'
        "[files.routine_map]\n"
        'overridden_fn = "crates/spyres-star/src/evolve.rs::'
        'sym_one + sym_two"\n'
        'full_fn = "crates/spyres-star/src/evolve.rs::sym_one+sym_two"\n'
        'part_fn = "crates/spyres-star/src/evolve.rs::sym_part"\n\n'
        "[[files]]\n"
        'upstream_path = "stella/src/def_mod.f90"\n'
        'module = "stella"\n'
        "upstream_lines = 20\n"
        f'upstream_sha256 = "{"b" * 64}"\n',
    )
    inv_payload = {
        "header": {
            "generator": "scripts/dashboard/build_routine_inventory.py",
            "schema_version": 1,
            "mesa_version": "r26.4.1",
            "upstream_commit": "c8c202662922a22b3efefa824473ad615c623afd",
            "covered_suffixes": [".f90"],
            "skipped_files_by_suffix": {},
            "files": 2,
            "routines": 6,
        },
        "files": {
            "star/private/mod_a.f90": {
                "sha256": "a" * 64,
                "lines": 80,
                "outside": 10,
                "routines": [
                    ["overridden_fn", "subroutine", "", 5, 15],
                    ["full_fn", "subroutine", "", 17, 30],
                    ["part_fn", "subroutine", "", 32, 45],
                    ["na_fn", "subroutine", "", 47, 55],
                    ["unmapped_fn", "subroutine", "", 57, 70],
                ],
            },
            "stella/src/def_mod.f90": {
                "sha256": "b" * 64,
                "lines": 20,
                "outside": 2,
                "routines": [
                    ["stella_fn", "subroutine", "", 3, 18],
                ],
            },
        },
    }
    _write(dash_dir / "routine_inventory.json", json.dumps(inv_payload))
    _write(
        dash_dir / "port_status_na.toml",
        "[[na]]\n"
        'upstream_path = "star/private/mod_a.f90"\n'
        'routine = "na_fn"\n'
        'parent = ""\n'
        "first = 47\n"
        "last = 55\n"
        'category = "debug"\n'
        'reason = "Diagnostic Fortran printer."\n',
    )
    _write(
        dash_dir / "unported_branches.toml",
        "[[branches]]\n"
        'id = "star::part_fn"\n'
        'classification = "unported_branch"\n'
        'issue = "#286"\n'
        'manifest_routines = ["star/private/mod_a.f90::part_fn"]\n',
    )
    snap_payload = {
        "repo": "joshspeagle/SPYRES",
        "deferred_169": [
            {
                "number": 901,
                "title": (
                    f"[Deferred bug] {_SYNTH_SRC}:20-25 off-by-one in full_fn"
                ),
                "state": "open",
                "kind": "upstream-bug",
                "parity_pending": False,
                "needs_confirmation": False,
            },
            {
                "number": 902,
                "title": (
                    f"[Deferred bug] {_SYNTH_SRC}:35 part_fn also needs #286"
                ),
                "state": "open",
                "kind": "upstream-bug",
                "parity_pending": False,
                "needs_confirmation": False,
            },
            {
                "number": 286,
                "title": (
                    f"[Deferred bug] {_SYNTH_SRC}:36 duplicate issue tag check"
                ),
                "state": "open",
                "kind": "upstream-bug",
                "parity_pending": False,
                "needs_confirmation": False,
            },
            {
                "number": 903,
                "title": (
                    f"[Deferred bug] {_SYNTH_SRC}:10 "
                    "overridden_fn should keep explicit override"
                ),
                "state": "open",
                "kind": "upstream-bug",
                "parity_pending": False,
                "needs_confirmation": False,
            },
            {
                "number": 904,
                "title": (
                    f"[Deferred bug] {_SYNTH_SRC}:22 "
                    "closed issue must not attach"
                ),
                "state": "closed",
                "kind": "upstream-bug",
                "parity_pending": False,
                "needs_confirmation": False,
            },
            {
                "number": 905,
                "title": (
                    "[Deferred enhancement] Higher-order full_fn integrator "
                    "without file citation"
                ),
                "state": "open",
                "kind": "enhancement",
                "parity_pending": False,
                "needs_confirmation": False,
            },
        ],
    }
    _write(dash_dir / "github_snapshot.json", json.dumps(snap_payload))
    return map_dir


def test_real_repo_routines_and_deferred_issues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real repo loads all routine_table rows and deferred issues offline."""

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Live GitHub/network access is forbidden")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)
    monkeypatch.setattr(subprocess, "run", _forbid_network)

    loaded = store.load_migration_map(REAL_MAP_DIR)
    inv = routine_inventory.load_inventory(
        REPO_ROOT / routine_inventory.INVENTORY_RELPATH
    )
    records = routine_table.collect_routine_records(REPO_ROOT, inventory=inv)

    expected_routines = int(inv["header"]["routines"])
    routine_rows = loaded.by_kind(schema.EntryKind.ROUTINE)
    seed_rows = [
        r for r in routine_rows if r.identity_key in check.M0_SEED_IDENTITY_KEYS
    ]
    assert not seed_rows
    scoped_rows = routine_rows
    assert len(records) == expected_routines
    assert len(scoped_rows) == expected_routines
    assert loaded.routine_table_count == expected_routines
    assert loaded.routine_override_count == 695
    assert loaded.deferred_issue_count >= 21

    # Explicit override in routines.toml is preserved over port_manifest.
    overridden = loaded.get_routine(
        "star/private/evolve.f90", "do_evolve_step_part1"
    )
    assert overridden is not None
    assert (
        overridden.rust_target
        == "crates/spyres-star/src/evolve/evolve.rs::star_evolve_step_part1"
    )
    assert loaded.entry_origins[overridden.identity_key].startswith(
        "routines.toml#rows["
    )

    # Identical bare names in different files stay distinct and addressable.
    a1 = loaded.get_routine(
        "auto_diff/private/auto_diff_real_1var_order1_module.f90", "abs_self"
    )
    a2 = loaded.get_routine(
        "auto_diff/private/auto_diff_real_2var_order1_module.f90", "abs_self"
    )
    assert a1 is not None and a2 is not None
    assert a1.identity_key != a2.identity_key

    # Unnamed blockdata/program routines use canonical @<line> ids.
    unnamed = loaded.get_routine("eos/eosDT_builder/src/xtrin.f", "@4")
    assert unnamed is not None
    assert unnamed.status == schema.MigrationStatus.NOT_APPLICABLE

    # Unported branch partial demotions carry issue tags and real notes.
    kap_get = loaded.get_routine("star/private/kap_support.f90", "get_kap")
    assert kap_get is not None
    assert kap_get.status == schema.MigrationStatus.PARTIAL
    assert "#2000" in kap_get.issues
    assert "#1858" in kap_get.issues
    assert "Demoted to partial" not in kap_get.notes
    assert "A01:" in kap_get.notes

    unported_partials = [
        r
        for r in scoped_rows
        if r.status == schema.MigrationStatus.PARTIAL
        and not r.notes.startswith("Unwired in SPYRES")
    ]
    assert len(unported_partials) == 18
    for row in unported_partials:
        assert row.status == schema.MigrationStatus.PARTIAL
        assert row.notes
        assert "Demoted to partial" not in row.notes
        assert "#174" not in row.issues

    # Unwired audit classifies 47 rows: 11 engine_called -> partial,
    # 36 library_only -> ported.
    unwired_rows = [
        r
        for r in scoped_rows
        if "unwired" in r.rust_target.lower()
        and (
            r.notes.startswith("Unwired in SPYRES")
            or r.notes.startswith("Library entry point")
        )
    ]
    assert len(unwired_rows) == 47
    unwired_partial = [
        r for r in unwired_rows if r.status == schema.MigrationStatus.PARTIAL
    ]
    unwired_ported = [
        r for r in unwired_rows if r.status == schema.MigrationStatus.PORTED
    ]
    assert len(unwired_partial) == 11
    assert len(unwired_ported) == 36
    for row in unwired_partial:
        assert "Unwired in SPYRES; MESA 26.4.1 engine calls via " in row.notes
        assert row.issues
        assert "#174" not in row.issues
    for row in unwired_ported:
        assert "Library entry point" in row.notes
        assert "#174" not in row.issues

    # No synthesized routine row carries closed #174 fallback.
    assert not any("#174" in r.issues for r in scoped_rows)

    # Active linked Stella routines carry #172 as deferred_scope; unlinked
    # routines, uncalled linked routines (dead_code), and unexpanded
    # hapsepWithComp.trf::Happa are marked not_applicable.
    expected_stella = sum(
        1 for rec in records if rec.upstream_path.startswith("stella/")
    )
    stella_rows = [r for r in scoped_rows if r.mesa_name.startswith("stella/")]
    assert len(stella_rows) == expected_stella
    stella_deferred = [
        r for r in stella_rows if r.status == schema.MigrationStatus.DEFERRED
    ]
    stella_ported = [
        r for r in stella_rows if r.status == schema.MigrationStatus.PORTED
    ]
    stella_partial = [
        r for r in stella_rows if r.status == schema.MigrationStatus.PARTIAL
    ]
    stella_na = [
        r
        for r in stella_rows
        if r.status == schema.MigrationStatus.NOT_APPLICABLE
    ]
    assert len(stella_deferred) == 0
    assert len(stella_ported) == 103
    assert len(stella_partial) == 6
    assert len(stella_na) == 130
    assert (
        len(stella_deferred)
        + len(stella_ported)
        + len(stella_partial)
        + len(stella_na)
        == expected_stella
    )
    assert all("#172" in r.issues for r in stella_deferred)

    # Expected deferred_169 file:line matches across real snapshot issues.
    remesh = loaded.get_routine("star/private/adjust_mesh.f90", "remesh")
    assert remesh is not None and "#250" in remesh.issues
    getf2 = loaded.get_routine("mtx/public/mtx_solve_routines.inc", "my_getf2")
    assert getf2 is not None and "#1227" in getf2.issues
    triple = loaded.get_routine(
        "net/private/net_screen.f90", "screen_net::eval_screen_triple"
    )
    assert triple is not None and "#1228" in triple.issues
    do_in_out = loaded.get_routine(
        "net/private/net_derivs_support.f90", "do_in_out_neu"
    )
    assert do_in_out is not None and "#1239" in do_in_out.issues
    jina = loaded.get_routine(
        "rates/private/raw_rates.f90",
        "get_reaclib_rate_and_dlnT::do_jina_reaclib",
    )
    assert jina is not None and "#1300" in jina.issues
    astero_rcz = loaded.get_routine(
        "astero/work/src/run_star_extras.f90", "set_constraint_value"
    )
    astero_ctrls = loaded.get_routine(
        "astero/work/src/run_star_extras.f90", "extras_controls"
    )
    kap_pre = loaded.get_routine(
        "kap/preprocessor/src/kap_support.f90", "Get_Results"
    )
    assert astero_rcz is not None and "#438" in astero_rcz.issues
    assert astero_ctrls is not None and "#438" not in astero_ctrls.issues
    assert kap_pre is not None and "#1858" not in kap_pre.issues

    # Prose-only issues without file:line do not false-positive match.
    integrator = loaded.get_routine(
        "num/private/mod_integrate.f90", "integrator"
    )
    assert integrator is not None and "#175" not in integrator.issues


def test_real_repo_all_full_path_deferred_citations_attached() -> None:
    """Every open <subdir>/...:<line> snapshot issue hitting inventory maps."""
    loaded = store.load_migration_map(REAL_MAP_DIR)
    inv = routine_inventory.load_inventory(
        REPO_ROOT / routine_inventory.INVENTORY_RELPATH
    )
    open_issues = routines.load_open_deferred_issues(
        routines.default_github_snapshot(REPO_ROOT)
    )
    matched = routines.match_deferred_issues_to_routines(
        open_issues, inv["files"]
    )
    attached_everywhere = {
        tag
        for entry in loaded.by_kind(schema.EntryKind.ROUTINE)
        for tag in entry.issues
    }
    expected_from_snapshot = {tag for tags in matched.values() for tag in tags}
    assert expected_from_snapshot <= attached_everywhere


def test_synthetic_routine_levels_overrides_and_snapshots(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """All 5 levels, + targets, overrides, custom snapshots, and roundtrip."""
    map_dir = _seed_synthetic_repo(tmp_path)
    report = check.check_migration_map(map_dir, tmp_path)
    assert report.ok, report.errors
    assert report.routine_table_count == 6
    assert report.routine_override_count == 1
    assert report.deferred_issue_count == 3
    assert report.counts_by_kind["routine"] == 6
    assert report.counts_by_status == {
        "ported": 2,
        "partial": 1,
        "headless_plotting": 0,
        "unused": 0,
        "inert_unless_enabled": 0,
        "unimplemented": 1,
        "deferred": 1,
        "not_applicable": 1,
    }

    loaded = store.load_migration_map(map_dir, repo_root=tmp_path)
    ov = loaded.get_routine("star/private/mod_a.f90", "overridden_fn")
    assert ov is not None
    assert ov.rust_target == "crates/spyres-star/src/evolve.rs::sym_one"
    assert ov.issues == ()

    full = loaded.get_routine("star/private/mod_a.f90", "full_fn")
    assert full is not None
    assert full.issues == ("#2058", "#901")
    assert full.transform == "split:sym_one+sym_two"

    part = loaded.get_routine("star/private/mod_a.f90", "part_fn")
    assert part is not None
    assert part.status == schema.MigrationStatus.PARTIAL
    assert part.issues == ("#286", "#2058", "#902")

    unmapped = loaded.get_routine("star/private/mod_a.f90", "unmapped_fn")
    assert unmapped is not None
    assert unmapped.status == schema.MigrationStatus.UNIMPLEMENTED
    assert unmapped.issues == ("#140",)

    # Explicit snapshot override replaces default snapshot.
    alt_snap = tmp_path / "alt_snapshot.json"
    alt_snap.write_text(
        json.dumps(
            {
                "deferred_169": [
                    {
                        "number": 777,
                        "title": f"{_SYNTH_SRC}:58 unmapped_fn bug",
                        "state": "open",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rc = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--github-snapshot",
            str(alt_snap),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["deferred_issue_count"] == 1
    assert payload["github_snapshot"] == str(alt_snap)
    alt_loaded = store.load_migration_map(
        map_dir, repo_root=tmp_path, github_snapshot=alt_snap
    )
    alt_unmapped = alt_loaded.get_routine(
        "star/private/mod_a.f90", "unmapped_fn"
    )
    assert alt_unmapped is not None and alt_unmapped.issues == ("#777",)

    # --no-routines validates fragment rows only.
    no_routines_ratchet = tmp_path / "no_routines_ratchet.toml"
    _write(
        no_routines_ratchet,
        'schema_version = 1\ntracking_issue = "#2058"\n\n[max_unevidenced]\n',
    )
    rc_no = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--unevidenced-ratchet",
            str(no_routines_ratchet),
            "--no-routines",
            "--json",
        ]
    )
    assert rc_no == 0
    no_payload = json.loads(capsys.readouterr().out)
    assert no_payload["routine_table_count"] == 0
    assert no_payload["entry_count"] == 1

    # Roundtrip synthesized rows through dump_fragment_toml.
    rt_dir = tmp_path / "rt" / "migration_map"
    _write(
        rt_dir / "routines.toml",
        store.dump_fragment_toml(loaded.by_kind(schema.EntryKind.ROUTINE)),
    )
    _write(
        rt_dir.parent / "migration_map_unevidenced_ratchet.toml",
        "schema_version = 1\n"
        'tracking_issue = "#2058"\n\n'
        "[max_unevidenced]\n"
        '"routine:partial" = 1\n'
        '"routine:ported" = 1\n',
    )
    rt_report = check.check_migration_map(
        rt_dir, tmp_path, include_routines=False
    )
    assert rt_report.ok, rt_report.errors
    assert rt_report.entry_count == 6


def test_error_handling_for_snapshots_targets_and_partial_sources(
    tmp_path: pathlib.Path,
) -> None:
    """Missing snapshot, bad + target, and partial dashboard sources fail."""
    map_dir = _seed_synthetic_repo(tmp_path)

    missing_snap = tmp_path / "does_not_exist.json"
    rep_missing = check.check_migration_map(
        map_dir, tmp_path, github_snapshot=missing_snap
    )
    assert not rep_missing.ok
    assert any("does not exist" in err for err in rep_missing.errors)

    # Trailing '+' or missing '+' symbol fails parse_rust_target and check.
    with pytest.raises(ValueError, match="invalid Rust symbol suffix"):
        schema.parse_rust_target("crates/spyres-star/src/evolve.rs::sym_one+")

    # Missing Rust symbol on a '+'-joined target in a TOML fragment fails,
    # while routine_table demotes a broken routine_map target to unimplemented.
    _write(
        map_dir / "routines.toml",
        "schema_version = 1\n\n"
        "[[rows]]\n"
        'kind = "routine"\n'
        'mesa_name = "star/private/mod_a.f90::overridden_fn"\n'
        f'mesa_source = "{_SYNTH_SRC}:5-15"\n'
        'rust_target = "crates/spyres-star/src/evolve.rs::sym_one+sym_two"\n'
        'python_name = ""\n'
        'status = "ported"\n'
        'transform = "split:sym_one+sym_two"\n'
        'evidence = "case:star/demo"\n'
        "issues = []\n",
    )
    _write(
        tmp_path / "crates" / "spyres-star" / "src" / "evolve.rs",
        "pub fn sym_one() {}\npub fn sym_part() {}\n",
    )
    rep_sym = check.check_migration_map(map_dir, tmp_path)
    assert not rep_sym.ok
    assert any("unresolved Rust symbol 'sym_two'" in e for e in rep_sym.errors)
    assert rep_sym.counts_by_status["unimplemented"] == 2

    # Missing routine_inventory.json when port_manifest exists fails loudly.
    (tmp_path / "benchmarks" / "dashboard" / "routine_inventory.json").unlink()
    rep_inv = check.check_migration_map(map_dir, tmp_path)
    assert not rep_inv.ok
    assert any("missing routine inventory" in e for e in rep_inv.errors)


def test_duplicate_fragment_override_and_malformed_snapshot_fail(
    tmp_path: pathlib.Path,
) -> None:
    """Duplicate fragment overrides and corrupt snapshots are rejected."""
    map_dir = _seed_synthetic_repo(tmp_path)
    _write(
        map_dir / "routines_extra.toml",
        "schema_version = 1\n\n"
        "[[rows]]\n"
        'kind = "routine"\n'
        'mesa_name = "star/private/mod_a.f90::overridden_fn"\n'
        f'mesa_source = "{_SYNTH_SRC}:5-15"\n'
        'rust_target = "crates/spyres-star/src/evolve.rs::sym_one"\n'
        'python_name = ""\n'
        'status = "ported"\n'
        'transform = "rename:sym_one"\n'
        'evidence = "case:star/demo"\n'
        "issues = []\n",
    )
    rep_dup = check.check_migration_map(map_dir, tmp_path)
    assert not rep_dup.ok
    assert any("duplicate identity key" in err for err in rep_dup.errors)

    (map_dir / "routines_extra.toml").unlink()
    bad_snap = tmp_path / "bad_snapshot.json"
    bad_snap.write_text("{not json", encoding="utf-8")
    rep_bad_snap = check.check_migration_map(
        map_dir, tmp_path, github_snapshot=bad_snap
    )
    assert not rep_bad_snap.ok
    assert any(
        "failed to read offline GitHub snapshot" in e
        for e in rep_bad_snap.errors
    )


def test_migrate_import_decoupled_from_dev_inventory_and_rust(
    tmp_path: pathlib.Path,
) -> None:
    """``spyres.migrate`` imports cleanly without inventory or ``_rust``."""
    frag_dir = tmp_path / "map"
    _write(
        frag_dir / "routines.toml",
        "schema_version = 1\n\n"
        "[[rows]]\n"
        'kind = "routine"\n'
        'mesa_name = "star/private/mod_a.f90::demo"\n'
        f'mesa_source = "{_SYNTH_SRC}:10"\n'
        'rust_target = ""\n'
        'python_name = ""\n'
        'status = "unimplemented"\n'
        'transform = ""\n'
        'evidence = ""\n'
        'issues = ["#1822"]\n',
    )
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    env.setdefault("JAX_PLATFORMS", "cpu")
    script = (
        "import sys\n"
        "sys.modules['spyres._rust'] = None\n"
        "sys.modules['spyres.testing.inventory'] = None\n"
        "import pathlib\n"
        "from spyres import migrate\n"
        f"p = pathlib.Path({frag_dir.as_posix()!r})\n"
        "m = migrate.load_migration_map(p, include_routines=False)\n"
        "assert len(m.entries) == 1\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stderr}\n{proc.stdout}"


def test_mesa_test_inputs_manifest_fallback_is_fail_closed(
    tmp_path: pathlib.Path,
) -> None:
    """Manifest fallback applies only to CI bundle-omitted source paths."""
    repo = tmp_path / "repo"
    mesa_dir = tmp_path / "mesa_bundle"
    mesa_dir.mkdir(parents=True)
    gyre_rel = "gyre/gyre/src/ad/ad_demo.fypp"
    gyre_unlisted = "gyre/gyre/src/ad/nope.fypp"
    stella_rel = "stella/src/cp2k/kinds.F90"
    missing_f90 = "star/private/missing_demo.f90"

    _write(
        repo / "crates/spyres-star/src/evolve.rs",
        "pub fn demo_fn() {}\n",
    )
    _write(
        repo / "benchmarks/history_harness/case_manifest.toml",
        '[[cases]]\nsuite = "star"\ncase = "demo"\n',
    )
    _write(
        repo / "crates/spyres-gyre/tests/data/gyre_8_1/SOURCES.tsv",
        f"src/ad/ad_demo.fypp\t50\t{'0' * 64}\n",
    )
    _write(
        repo / "benchmarks/dashboard/port_manifest/stella.toml",
        "[[files]]\n"
        f'upstream_path = "{stella_rel}"\n'
        "upstream_lines = 96\n"
        "[[files]]\n"
        f'upstream_path = "{missing_f90}"\n'
        "upstream_lines = 25\n",
    )

    def _row(mesa_name: str, src: str, span: str) -> str:
        return (
            "[[rows]]\n"
            'kind = "routine"\n'
            f'mesa_name = "{mesa_name}"\n'
            f'mesa_source = "{src}:{span}"\n'
            'rust_target = "crates/spyres-star/src/evolve.rs::demo_fn"\n'
            'python_name = ""\n'
            'status = "ported"\n'
            'transform = "rename:demo_fn"\n'
            'evidence = "case:star/demo"\n'
            "issues = []\n"
        )

    map_dir = repo / "benchmarks" / "migration_map"
    base_toml = (
        "schema_version = 1\n\n"
        + _row(f"{gyre_rel}::demo_a", gyre_rel, "10-40")
        + "\n"
        + _row(f"{stella_rel}::demo_b", stella_rel, "1-94")
    )
    _write(map_dir / "routines.toml", base_toml)

    # Without SHA256SUMS.tsv, fallback is disabled and both fail closed.
    rep_no_marker = check.check_migration_map(
        map_dir, repo, mesa_dir=mesa_dir, include_routines=False
    )
    assert not rep_no_marker.ok
    assert any(
        f"unresolved mesa_source file {gyre_rel!r}" in err
        for err in rep_no_marker.errors
    )
    assert any(
        f"unresolved mesa_source file {stella_rel!r}" in err
        for err in rep_no_marker.errors
    )

    # With SHA256SUMS.tsv, committed manifest line counts satisfy both rows.
    _write(mesa_dir / "SHA256SUMS.tsv", "# bundle marker\n")
    rep_ok = check.check_migration_map(
        map_dir, repo, mesa_dir=mesa_dir, include_routines=False
    )
    assert rep_ok.ok, rep_ok.errors

    # Out-of-range line number against the manifest fails closed.
    _write(
        map_dir / "routines.toml",
        "schema_version = 1\n\n"
        + _row(f"{stella_rel}::demo_b", stella_rel, "1-97"),
    )
    rep_oob = check.check_migration_map(
        map_dir, repo, mesa_dir=mesa_dir, include_routines=False
    )
    assert not rep_oob.ok
    assert any(
        f"exceeds {stella_rel} length (96)" in err for err in rep_oob.errors
    )

    # Unlisted GYRE .fypp path fails closed.
    _write(
        map_dir / "routines.toml",
        "schema_version = 1\n\n"
        + _row(f"{gyre_unlisted}::demo_c", gyre_unlisted, "1"),
    )
    rep_unlisted = check.check_migration_map(
        map_dir, repo, mesa_dir=mesa_dir, include_routines=False
    )
    assert not rep_unlisted.ok
    assert any(
        f"unresolved mesa_source file {gyre_unlisted!r}" in err
        for err in rep_unlisted.errors
    )

    # Lowercase .f90 outside gyre/gyre/ never uses manifest fallback.
    _write(
        map_dir / "routines.toml",
        "schema_version = 1\n\n"
        + _row(f"{missing_f90}::demo_d", missing_f90, "1"),
    )
    rep_f90 = check.check_migration_map(
        map_dir, repo, mesa_dir=mesa_dir, include_routines=False
    )
    assert not rep_f90.ok
    assert any(
        f"unresolved mesa_source file {missing_f90!r}" in err
        for err in rep_f90.errors
    )


def test_include_routines_fails_closed_when_sources_missing(
    tmp_path: pathlib.Path,
) -> None:
    """Missing snapshot, dashboard sources, or repo root fail closed."""
    frag_dir = tmp_path / "standalone_map"
    _write(
        frag_dir / "routines.toml",
        "schema_version = 1\n\n"
        "[[rows]]\n"
        'kind = "routine"\n'
        'mesa_name = "star/private/mod_a.f90::demo"\n'
        f'mesa_source = "{_SYNTH_SRC}:10"\n'
        'rust_target = ""\n'
        'python_name = ""\n'
        'status = "unimplemented"\n'
        'transform = ""\n'
        'evidence = ""\n'
        'issues = ["#1822"]\n',
    )

    # (a) Cannot infer repository root from frag_dir.
    with pytest.raises(store.MigrationLoadError, match="cannot infer"):
        store.load_migration_map(frag_dir, include_routines=True)
    rep_root = check.check_migration_map(
        frag_dir, tmp_path, include_routines=True
    )
    assert not rep_root.ok
    assert any("github_snapshot.json" in err for err in rep_root.errors)

    # (b) Missing default github_snapshot.json fails closed even when
    # routine_inventory.json and port_manifest exist.
    repo = tmp_path / "repo"
    map_dir = _seed_synthetic_repo(repo)
    (repo / "benchmarks" / "dashboard" / "github_snapshot.json").unlink()
    with pytest.raises(store.MigrationLoadError, match="github_snapshot"):
        store.load_migration_map(map_dir, repo_root=repo, include_routines=True)
    rep_snap = check.check_migration_map(map_dir, repo, include_routines=True)
    assert not rep_snap.ok
    assert any("github_snapshot" in err for err in rep_snap.errors)

    # (c) Missing both routine_inventory.json and port_manifest fails closed.
    bare = tmp_path / "bare"
    bare_map = bare / "benchmarks" / "migration_map"
    _write(
        bare_map / "routines.toml",
        (frag_dir / "routines.toml").read_text(encoding="utf-8"),
    )
    _write(
        bare / "benchmarks" / "dashboard" / "github_snapshot.json",
        json.dumps({"deferred_169": []}),
    )
    with pytest.raises(store.MigrationLoadError, match="routine_table sources"):
        store.load_migration_map(
            bare_map, repo_root=bare, include_routines=True
        )
    rep_dash = check.check_migration_map(bare_map, bare, include_routines=True)
    assert not rep_dash.ok
    assert any("routine_table sources" in err for err in rep_dash.errors)


def test_unwired_audit_missing_entry_and_no_174_fallback(
    tmp_path: pathlib.Path,
) -> None:
    """Unwired rows require audit entries; partial rows never emit #174."""
    repo = tmp_path / "repo"
    map_dir = _seed_synthetic_repo(repo)
    _write(
        repo / "crates" / "spyres-star" / "src" / "demo_unwired.rs",
        "pub fn unwired_fn() {}\n",
    )
    _write(
        repo / "benchmarks" / "dashboard" / "port_manifest.toml",
        "schema_version = 1\n"
        'upstream_version = "r26.4.1"\n'
        'upstream_commit = "c8c202662922a22b3efefa824473ad615c623afd"\n'
        'archive_md5 = "994fd28f38da92efc80e38ca11d8317b"\n\n'
        "[[files]]\n"
        'upstream_path = "star/private/mod_a.f90"\n'
        'module = "star"\n'
        "upstream_lines = 80\n"
        f'upstream_sha256 = "{"a" * 64}"\n'
        'routine_map_partial = ["part_fn"]\n\n'
        "[files.routine_map]\n"
        'overridden_fn = "crates/spyres-star/src/evolve.rs::sym_one"\n'
        'full_fn = "crates/spyres-star/src/demo_unwired.rs::unwired_fn"\n'
        'part_fn = "crates/spyres-star/src/evolve.rs::sym_part"\n',
    )
    # Remove unported_branches.toml so part_fn has no unported issue.
    (repo / "benchmarks" / "dashboard" / "unported_branches.toml").unlink()
    # Replace snapshot so part_fn has no deferred issue either.
    _write(
        repo / "benchmarks" / "dashboard" / "github_snapshot.json",
        json.dumps({"deferred_169": []}),
    )

    rep = check.check_migration_map(map_dir, repo, include_routines=True)
    assert not rep.ok
    assert any("missing unwired routine audit file" in e for e in rep.errors)
    assert any("missing classification" in e for e in rep.errors)
    assert not any("#174" in e for e in rep.errors)
    assert any("requires at least one issue" in e for e in rep.errors)


def test_classify_unwired_routines_script_synthetic(
    tmp_path: pathlib.Path,
) -> None:
    """Committed classifier distinguishes engine callers from library rows."""
    repo = tmp_path / "repo"
    mesa = tmp_path / "mesa"
    _write(
        repo / "crates" / "spyres-star" / "src" / "demo_unwired.rs",
        "pub fn fn_called() {}\npub fn fn_lib() {}\n",
    )
    _write(
        repo / "benchmarks" / "dashboard" / "port_manifest.toml",
        "schema_version = 1\n"
        'upstream_version = "r26.4.1"\n'
        'upstream_commit = "c8c202662922a22b3efefa824473ad615c623afd"\n'
        'archive_md5 = "994fd28f38da92efc80e38ca11d8317b"\n\n'
        "[[files]]\n"
        'upstream_path = "star/private/mod_a.f90"\n'
        'module = "star"\n'
        "upstream_lines = 40\n"
        f'upstream_sha256 = "{"a" * 64}"\n\n'
        "[files.routine_map]\n"
        'fn_called = "crates/spyres-star/src/demo_unwired.rs::fn_called"\n'
        'fn_lib = "crates/spyres-star/src/demo_unwired.rs::fn_lib"\n',
    )
    inv_payload = {
        "header": {
            "generator": "scripts/dashboard/build_routine_inventory.py",
            "schema_version": 1,
            "mesa_version": "r26.4.1",
            "upstream_commit": "c8c202662922a22b3efefa824473ad615c623afd",
            "covered_suffixes": [".f90"],
            "skipped_files_by_suffix": {},
            "files": 1,
            "routines": 2,
        },
        "files": {
            "star/private/mod_a.f90": {
                "sha256": "a" * 64,
                "lines": 40,
                "outside": 0,
                "routines": [
                    ["fn_called", "subroutine", "", 1, 10],
                    ["fn_lib", "subroutine", "", 11, 20],
                ],
            }
        },
    }
    _write(
        repo / "benchmarks" / "dashboard" / "routine_inventory.json",
        json.dumps(inv_payload),
    )
    _write(
        mesa / "star" / "private" / "caller.f90",
        "subroutine caller()\n  call fn_called()\nend subroutine caller\n",
    )
    script = REPO_ROOT / "scripts" / "audit" / "classify_unwired_routines.py"
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    write_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--repo-root",
            str(repo),
            "--mesa-dir",
            str(mesa),
            "--write",
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert write_proc.returncode == 0, write_proc.stderr
    summary = json.loads(write_proc.stdout)
    assert summary["unwired_total"] == 2
    assert summary["engine_called_partial"] == 1
    assert summary["library_only_ported"] == 1
    assert summary["drift"] is False

    check_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--repo-root",
            str(repo),
            "--mesa-dir",
            str(mesa),
            "--check",
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_proc.returncode == 0, check_proc.stderr
    assert json.loads(check_proc.stdout)["drift"] is False

    audit_path = repo / "benchmarks" / "migration_map_unwired_audit.toml"
    audit_path.write_text(
        audit_path.read_text(encoding="utf-8").replace(
            'classification = "library_only"',
            'classification = "engine_called"',
        ),
        encoding="utf-8",
    )
    drift_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--repo-root",
            str(repo),
            "--mesa-dir",
            str(mesa),
            "--check",
            "--json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert drift_proc.returncode == 1
    assert json.loads(drift_proc.stdout)["drift"] is True
