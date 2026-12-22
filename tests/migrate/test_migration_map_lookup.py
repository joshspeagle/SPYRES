# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for migration map lookup, CLI, and MkDocs page generation (#1823)."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import types
import urllib.request
from collections.abc import Iterator
from typing import Any

import pytest
import yaml

from spyres import cli
from spyres.migrate import lookup, schema, store

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
REAL_MAP_DIR: pathlib.Path = REPO_ROOT / "benchmarks" / "migration_map"
HOOKS_PATH: pathlib.Path = REPO_ROOT / "scripts" / "docs" / "mkdocs_hooks.py"
RENDERER_PATH: pathlib.Path = (
    REPO_ROOT / "scripts" / "docs" / "render_migration_map_pages.py"
)
_DEMO_EXTRAS_SRC = "demo_pkg/demo_extras.f90"
_DEMO_EVOLVE_SRC = "demo_pkg/demo_evolve.f90"


def _load_script_module(name: str, path: pathlib.Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _entry(
    *,
    kind: schema.EntryKind = schema.EntryKind.CONTROL,
    namelist: str = "",
    mesa_name: str = "initial_mass",
    mesa_source: str = "star/defaults/controls.defaults:36",
    rust_target: str = (
        "crates/spyres-star/src/controls/mod.rs::StarControls::initial_mass"
    ),
    python_name: str = "",
    status: schema.MigrationStatus = schema.MigrationStatus.PORTED,
    transform: str = "identity",
    evidence: str = "crates/spyres-star/src/controls/mod.rs",
    issues: tuple[str, ...] = (),
    read_when: str = "",
    notes: str = "",
) -> schema.MigrationEntry:
    return schema.MigrationEntry(
        kind=kind,
        namelist=namelist,
        mesa_name=mesa_name,
        mesa_source=mesa_source,
        rust_target=rust_target,
        python_name=python_name,
        status=status,
        transform=transform,
        evidence=evidence,
        issues=issues,
        read_when=read_when,
        notes=notes,
    )


def _build_synthetic_map(
    extra_routines: int = 0,
) -> store.MigrationMap:
    base_entries: list[schema.MigrationEntry] = [
        _entry(
            kind=schema.EntryKind.CONTROL,
            namelist="controls",
            mesa_name="initial_mass",
            mesa_source="star/defaults/controls.defaults:36",
            rust_target=(
                "crates/spyres-star/src/controls/mod.rs::"
                "StarControls::initial_mass"
            ),
            python_name="spyres.star.StarModel.initial_mass",
            status=schema.MigrationStatus.PORTED,
            evidence="case:star/1.3M_ms_high_Z",
        ),
        _entry(
            kind=schema.EntryKind.CONTROL,
            namelist="kap",
            mesa_name="Zbase",
            mesa_source="kap/defaults/kap.defaults:41",
            rust_target="crates/spyres-kap/src/types.rs::KapConfig::zbase",
            status=schema.MigrationStatus.INERT_UNLESS_ENABLED,
            transform="rename:zbase",
            read_when="use_Type2_opacities",
            evidence="crates/spyres-kap/src/types.rs",
        ),
        _entry(
            kind=schema.EntryKind.CONTROL,
            namelist="pgstar",
            mesa_name="Grid1_win_flag",
            mesa_source="star/defaults/pgstar.defaults:10",
            rust_target="",
            status=schema.MigrationStatus.HEADLESS_PLOTTING,
            transform="none",
            evidence="star/defaults/pgstar.defaults:10",
        ),
        _entry(
            kind=schema.EntryKind.COLUMN,
            mesa_name="model_number",
            mesa_source="star/defaults/history_columns.list:41",
            rust_target=(
                "crates/spyres-star/src/io/history/eval.rs::eval_scalar_column"
            ),
            status=schema.MigrationStatus.PARTIAL,
            issues=("#1817",),
        ),
        _entry(
            kind=schema.EntryKind.COLUMN,
            mesa_name="history:log_L",
            mesa_source="star/defaults/history_columns.list:45",
            rust_target=(
                "crates/spyres-star/src/io/history/eval.rs::eval_scalar_column"
            ),
            status=schema.MigrationStatus.PORTED,
            evidence="oracle:demo_history_oracle",
        ),
        _entry(
            kind=schema.EntryKind.COLUMN,
            mesa_name="history:star_mass",
            mesa_source="star/defaults/history_columns.list:46",
            rust_target=(
                "crates/spyres-star/src/io/history/eval.rs::eval_scalar_column"
            ),
            status=schema.MigrationStatus.PORTED,
        ),
        _entry(
            kind=schema.EntryKind.COLUMN,
            mesa_name="profile:star_mass",
            mesa_source="star/defaults/profile_columns.list:12",
            rust_target=(
                "crates/spyres-star/src/io/history/eval.rs::eval_scalar_column"
            ),
            status=schema.MigrationStatus.PORTED,
        ),
        _entry(
            kind=schema.EntryKind.HOOK,
            mesa_name="extras_startup",
            mesa_source=f"{_DEMO_EXTRAS_SRC}:10-20",
            rust_target=(
                "crates/spyres-star/src/inlist/runner/extras_traits.rs::"
                "StarExtras::extras_startup"
            ),
            python_name="spyres.star.StarExtras",
            status=schema.MigrationStatus.PORTED,
            transform="trait_method:StarExtras::extras_startup",
        ),
        _entry(
            kind=schema.EntryKind.FIELD,
            mesa_name="star_age",
            mesa_source="star_data/public/star_data_step_work.inc:795",
            rust_target="crates/spyres-star/src/state/model.rs::StarModel::star_age",
            python_name="spyres.star.HistoryRow.star_age",
            status=schema.MigrationStatus.PORTED,
        ),
        _entry(
            kind=schema.EntryKind.FIELD,
            mesa_name="star:star_mass",
            mesa_source="star_data/public/star_data_step_work.inc:796",
            rust_target="crates/spyres-star/src/state/model.rs::StarModel::star_mass",
            python_name="star_mass",
            status=schema.MigrationStatus.PORTED,
        ),
        _entry(
            kind=schema.EntryKind.ROUTINE,
            mesa_name="star/private/evolve.f90::do_evolve_step_part1",
            mesa_source=f"{_DEMO_EVOLVE_SRC}:41-279",
            rust_target=(
                "crates/spyres-star/src/evolve/evolve.rs::"
                "star_evolve_step_part1+helper_step"
            ),
            status=schema.MigrationStatus.PORTED,
            transform="split:star_evolve_step_part1+helper_step",
            notes="Primary step driver.",
        ),
        _entry(
            kind=schema.EntryKind.ROUTINE,
            mesa_name="net/private/net_screen.f90::screen_net::eval_screen_triple",
            mesa_source=f"{_DEMO_EVOLVE_SRC}:100",
            rust_target="",
            status=schema.MigrationStatus.UNIMPLEMENTED,
            transform="",
            evidence="benchmarks/dashboard/routine_inventory.json",
            issues=("#1228",),
        ),
        _entry(
            kind=schema.EntryKind.ROUTINE,
            mesa_name="stella/src/def_mod.f90::stella_step",
            mesa_source=f"{_DEMO_EVOLVE_SRC}:120",
            rust_target="",
            status=schema.MigrationStatus.DEFERRED,
            transform="",
            evidence="benchmarks/dashboard/port_manifest/",
            issues=("#172",),
        ),
        _entry(
            kind=schema.EntryKind.ROUTINE,
            mesa_name="eos/eosDT_builder/src/xtrin.f::@4",
            mesa_source=f"{_DEMO_EVOLVE_SRC}:140",
            rust_target="",
            status=schema.MigrationStatus.NOT_APPLICABLE,
            transform="",
            evidence="benchmarks/dashboard/port_status_na/",
        ),
        _entry(
            kind=schema.EntryKind.CONTROL,
            namelist="star_job",
            mesa_name="unused_flag",
            mesa_source="star/defaults/star_job.defaults:12",
            rust_target="",
            status=schema.MigrationStatus.UNUSED,
            transform="",
            evidence="star/defaults/star_job.defaults:12",
        ),
    ]

    for idx in range(extra_routines):
        line_no = (idx % 200) + 1
        base_entries.append(
            _entry(
                kind=schema.EntryKind.ROUTINE,
                mesa_name=f"star/private/mod_{idx % 12}.f90::synth_fn_{idx}",
                mesa_source=f"{_DEMO_EVOLVE_SRC}:{line_no}",
                rust_target=(
                    f"crates/spyres-star/src/evolve/evolve.rs::synth_rust_{idx}"
                    if idx % 3 == 0
                    else ""
                ),
                status=(
                    schema.MigrationStatus.PORTED
                    if idx % 3 == 0
                    else schema.MigrationStatus.UNIMPLEMENTED
                ),
                transform=(f"rename:synth_rust_{idx}" if idx % 3 == 0 else ""),
                evidence="crates/spyres-star/src/evolve/evolve.rs",
                issues=("#140",) if idx % 3 != 0 else (),
            )
        )

    origins = {e.identity_key: "synthetic.toml" for e in base_entries}
    return store.MigrationMap(
        schema_version=1,
        entries=tuple(base_entries),
        internal_writes=(),
        files=("controls.toml", "routines.toml"),
        entry_origins=origins,
        internal_write_origins={},
        routine_table_count=4 + extra_routines,
        routine_override_count=1,
        deferred_issue_count=1,
    )


def _seed_fragment_repo(root: pathlib.Path) -> pathlib.Path:
    rs_file = root / "crates" / "spyres-star" / "src" / "controls.rs"
    rs_file.parent.mkdir(parents=True, exist_ok=True)
    rs_file.write_text(
        "pub struct StarControls { pub initial_mass: f64 }\n"
        "pub struct KapConfig { pub zbase: f64 }\n"
        "pub fn star_evolve_step_part1() {}\n",
        encoding="utf-8",
    )
    map_dir = root / "benchmarks" / "migration_map"
    map_dir.mkdir(parents=True, exist_ok=True)
    (map_dir / "controls.toml").write_text(
        "schema_version = 1\n\n"
        "[[rows]]\n"
        'kind = "control"\n'
        'namelist = "controls"\n'
        'mesa_name = "initial_mass"\n'
        'mesa_source = "star/defaults/controls.defaults:36"\n'
        'rust_target = "crates/spyres-star/src/controls.rs::'
        'StarControls::initial_mass"\n'
        'python_name = "spyres.star.StarModel"\n'
        'status = "ported"\n'
        'transform = "identity"\n'
        'evidence = "crates/spyres-star/src/controls.rs"\n'
        "issues = []\n\n"
        "[[rows]]\n"
        'kind = "control"\n'
        'namelist = "kap"\n'
        'mesa_name = "Zbase"\n'
        'mesa_source = "kap/defaults/kap.defaults:41"\n'
        'rust_target = "crates/spyres-star/src/controls.rs::'
        'KapConfig::zbase"\n'
        'python_name = ""\n'
        'status = "inert_unless_enabled"\n'
        'transform = "rename:zbase"\n'
        'read_when = "use_Type2_opacities"\n'
        'evidence = "crates/spyres-star/src/controls.rs"\n'
        "issues = []\n",
        encoding="utf-8",
    )
    (map_dir / "routines.toml").write_text(
        "schema_version = 1\n\n"
        "[[rows]]\n"
        'kind = "routine"\n'
        'mesa_name = "star/private/evolve.f90::do_evolve_step_part1"\n'
        f'mesa_source = "{_DEMO_EVOLVE_SRC}:41-279"\n'
        'rust_target = "crates/spyres-star/src/controls.rs::'
        'star_evolve_step_part1"\n'
        'python_name = ""\n'
        'status = "partial"\n'
        'transform = "rename:star_evolve_step_part1"\n'
        'evidence = "crates/spyres-star/src/controls.rs"\n'
        'issues = ["#1823"]\n',
        encoding="utf-8",
    )
    return map_dir


def test_lookup_matches_mesa_python_rust_and_bare_suffix_keys() -> None:
    """``MigrationMap.lookup`` searches qualified and bare suffix keys."""
    mmap = _build_synthetic_map()

    # Exact MESA name and namelist-qualified keys.
    assert [e.mesa_name for e in mmap.lookup("Zbase", exact=True)] == ["Zbase"]
    assert [e.mesa_name for e in mmap.lookup("kap::zbase", exact=True)] == [
        "Zbase"
    ]
    assert [e.mesa_name for e in mmap.lookup("kap.zbase", exact=True)] == [
        "Zbase"
    ]

    # Exact routine canonical ID, leaf name, and '+'-split Rust symbol.
    hits_routine = mmap.lookup("do_evolve_step_part1", exact=True)
    assert len(hits_routine) == 1
    assert hits_routine[0].kind == schema.EntryKind.ROUTINE

    hits_leaf = mmap.lookup("eval_screen_triple", exact=True)
    assert len(hits_leaf) == 1
    assert hits_leaf[0].issues == ("#1228",)

    hits_split = mmap.lookup("helper_step", exact=True)
    assert len(hits_split) == 1
    assert hits_split[0].mesa_name.endswith("do_evolve_step_part1")

    # Exact python_name full and leaf attribute.
    hits_py = mmap.lookup("StarExtras", exact=True)
    assert [e.mesa_name for e in hits_py] == ["extras_startup"]
    hits_py_full = mmap.lookup("spyres.star.HistoryRow.star_age", exact=True)
    assert [e.mesa_name for e in hits_py_full] == ["star_age"]

    # Substring search ranks exact MESA match ahead of partial/Rust matches.
    ranked = mmap.lookup("initial_mass")
    assert ranked[0].mesa_name == "initial_mass"

    # Filters and limit behavior.
    assert [e.mesa_name for e in mmap.lookup("star", kind="field")] == [
        "star:star_mass",
        "star_age",
    ]
    assert (
        mmap.lookup("model_number", status="partial")[0].mesa_name
        == "model_number"
    )
    assert mmap.lookup("model_number", status="ported") == ()
    assert mmap.lookup("") == ()
    assert mmap.lookup("   ") == ()
    assert mmap.lookup("star", limit=2) == mmap.lookup("star")[:2]
    assert mmap.lookup("star", limit=0) == ()

    with pytest.raises(ValueError, match="non-negative"):
        mmap.lookup("star", limit=-1)
    with pytest.raises(ValueError):
        mmap.lookup("star", kind="invalid_kind")
    with pytest.raises(ValueError):
        mmap.lookup("star", status="invalid_status")

    # Exact bare suffix after ':' for columns and fields, plus ambiguity.
    hits_log_l = mmap.lookup("log_L", exact=True)
    assert [e.mesa_name for e in hits_log_l] == ["history:log_L"]
    hits_mass = mmap.lookup("star_mass", exact=True)
    assert [e.mesa_name for e in hits_mass] == [
        "history:star_mass",
        "profile:star_mass",
        "star:star_mass",
    ]
    ambig_rep = lookup.build_lookup_report(
        mmap.entries,
        mmap.entry_origins,
        "star_mass",
        exact=True,
    )
    ambig_text = lookup.format_lookup_text(ambig_rep)
    assert ambig_text.startswith("Ambiguous query 'star_mass'")
    assert "found 3 entries" in ambig_text

    # Verify entry_search_keys, build_lookup_report, and format_lookup_text.
    routine_entry = hits_leaf[0]
    keys = lookup.entry_search_keys(routine_entry)
    assert "eval_screen_triple" in keys.primary
    assert "screen_net::eval_screen_triple" in keys.primary
    rep = lookup.build_lookup_report(
        mmap.entries,
        mmap.entry_origins,
        "eval_screen_triple",
        kind="routine",
        exact=True,
    )
    rendered_text = lookup.format_lookup_text(rep)
    assert "eval_screen_triple" in rendered_text
    assert "#1228" in rendered_text


def test_real_repo_lookup_attaches_routines_and_issues_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real repo map lookup attaches routine_table rows and snapshot issues."""

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network or git subprocess calls forbidden")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid)
    monkeypatch.setattr(subprocess, "run", _forbid)

    loaded = store.load_migration_map(REAL_MAP_DIR)
    ctrl_hits = loaded.lookup("initial_mass", kind="control", exact=True)
    assert len(ctrl_hits) == 1
    assert ctrl_hits[0].namelist == "controls"

    triple_hits = loaded.lookup(
        "eval_screen_triple", kind="routine", exact=True
    )
    assert len(triple_hits) == 1
    assert "#1228" in triple_hits[0].issues

    log_l_hits = loaded.lookup("log_L", exact=True)
    assert [e.mesa_name for e in log_l_hits] == ["history:log_L"]
    mass_hits = loaded.lookup("star_mass", exact=True)
    assert len(mass_hits) == 3
    mass_rep = lookup.build_lookup_report(
        loaded.entries,
        loaded.entry_origins,
        "star_mass",
        exact=True,
    )
    assert lookup.format_lookup_text(mass_rep).startswith(
        "Ambiguous query 'star_mass'"
    )


def test_cli_map_lookup_formats_filters_and_exits_one_on_miss_or_error(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``spyres map lookup`` handles formatting, filters, 0-match, and errs."""
    map_dir = _seed_fragment_repo(tmp_path)

    # Human-readable detail output shows all required fields.
    rc = cli.main(
        [
            "map",
            "lookup",
            "zbase",
            "--kind",
            "control",
            "--exact",
            "--no-routines",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
        ]
    )
    cap = capsys.readouterr()
    assert rc == 0, cap.err
    assert "kap::Zbase" in cap.out
    assert "inert_unless_enabled" in cap.out
    assert "kap/defaults/kap.defaults:41" in cap.out
    assert "KapConfig::zbase" in cap.out
    assert "rename:zbase" in cap.out
    assert "use_Type2_opacities" in cap.out

    # JSON output, status filter, and python_name search.
    rc_json = cli.main(
        [
            "map",
            "lookup",
            "StarModel",
            "--status",
            "ported",
            "--exact",
            "--json",
            "--no-routines",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
        ]
    )
    cap_json = capsys.readouterr()
    assert rc_json == 0, cap_json.err
    payload = json.loads(cap_json.out)
    assert payload["count"] == 1
    assert payload["matches"][0]["mesa_name"] == "initial_mass"
    assert payload["matches"][0]["python_name"] == "spyres.star.StarModel"
    assert payload["matches"][0]["origin"] == "controls.toml#rows[0]"

    # Zero matches exits 1 with clear message / empty matches JSON.
    rc_none = cli.main(
        [
            "map",
            "lookup",
            "totally_missing_item",
            "--no-routines",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
        ]
    )
    cap_none = capsys.readouterr()
    assert rc_none == 1, cap_none.out
    assert "No migration map entries matched" in cap_none.out

    rc_none_json = cli.main(
        [
            "map",
            "lookup",
            "totally_missing_item",
            "--json",
            "--no-routines",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
        ]
    )
    cap_none_json = capsys.readouterr()
    assert rc_none_json == 1
    assert json.loads(cap_none_json.out)["count"] == 0

    # Invalid arguments exit 1 cleanly.
    with pytest.raises(SystemExit) as exc_empty:
        cli.main(["map", "lookup", "   ", "--map-dir", str(map_dir)])
    assert exc_empty.value.code == 1
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc_kind:
        cli.main(["map", "lookup", "initial_mass", "--kind", "bogus"])
    assert exc_kind.value.code == 1
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc_limit:
        cli.main(["map", "lookup", "initial_mass", "--limit", "-2"])
    assert exc_limit.value.code == 1
    capsys.readouterr()

    # Map load failure exits 1 with stderr diagnostics.
    rc_bad_dir = cli.main(
        [
            "map",
            "lookup",
            "initial_mass",
            "--map-dir",
            str(tmp_path / "does_not_exist"),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert rc_bad_dir == 1
    assert "ERROR:" in capsys.readouterr().err

    rc_bad_snap = cli.main(
        [
            "map",
            "lookup",
            "initial_mass",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--github-snapshot",
            str(tmp_path / "missing_snap.json"),
        ]
    )
    assert rc_bad_snap == 1
    assert "ERROR:" in capsys.readouterr().err


def test_cli_map_lookup_succeeds_without_rust_or_inventory(
    tmp_path: pathlib.Path,
) -> None:
    """``spyres map lookup`` is pure Python without ``_rust``."""
    map_dir = _seed_fragment_repo(tmp_path)
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    env.setdefault("JAX_PLATFORMS", "cpu")
    script = (
        "import sys\n"
        "sys.modules['spyres._rust'] = None\n"
        "sys.modules['spyres.testing.inventory'] = None\n"
        "from spyres import cli\n"
        "rc = cli.main(['map', 'lookup', 'do_evolve_step_part1', '--exact', "
        "'--json', '--no-routines', '--map-dir', "
        f"{map_dir.as_posix()!r}, '--repo-root', {tmp_path.as_posix()!r}])\n"
        "raise SystemExit(rc)\n"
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
    payload = json.loads(proc.stdout)
    assert payload["count"] == 1
    assert payload["matches"][0]["status"] == "partial"


def test_render_migration_map_pages_emits_measured_disclosure_and_scales() -> (
    None
):
    """Renderer emits measured/not-measured disclosures and scales to 8,000+."""
    renderer = _load_script_module("render_migration_map_pages", RENDERER_PATH)

    small_map = _build_synthetic_map(extra_routines=0)
    small_files = renderer.render_migration_map_files(small_map)
    expected_uris = {
        "mesa-to-spyres/index.md",
        "mesa-to-spyres/summary.json",
        "mesa-to-spyres/controls.md",
        "mesa-to-spyres/controls.json",
        "mesa-to-spyres/columns.md",
        "mesa-to-spyres/columns.json",
        "mesa-to-spyres/hooks.md",
        "mesa-to-spyres/hooks.json",
        "mesa-to-spyres/fields.md",
        "mesa-to-spyres/fields.json",
        "mesa-to-spyres/routines.md",
        "mesa-to-spyres/routines.json",
        "mesa-to-spyres/internal-writes.md",
        "mesa-to-spyres/internal-writes.json",
    }
    assert set(small_files) == expected_uris

    summary_json = json.loads(small_files["mesa-to-spyres/summary.json"])
    assert summary_json["total_entries"] == len(small_map.entries)
    assert summary_json["kind_counts"] == small_map.kind_counts()
    assert summary_json["measured_count"] == 2
    assert summary_json["not_measured_count"] == len(small_map.entries) - 2

    controls_json = json.loads(small_files["mesa-to-spyres/controls.json"])
    assert controls_json["total"] == 4
    assert controls_json["measured_count"] == 1
    assert controls_json["not_measured_count"] == 3
    ctrl_by_name = {r["mesa_name"]: r for r in controls_json["rows"]}
    assert ctrl_by_name["initial_mass"]["evidence_measured"] is True
    assert ctrl_by_name["initial_mass"]["evidence_marker"] == ""
    assert ctrl_by_name["Zbase"]["evidence_measured"] is False
    assert ctrl_by_name["Zbase"]["evidence_marker"] == "not measured (#2058)"
    assert controls_json["namelists"] == [
        "controls",
        "kap",
        "pgstar",
        "star_job",
    ]
    assert controls_json["packages"] == ["kap", "star"]

    index_md = small_files["mesa-to-spyres/index.md"]
    assert (
        "ported; measured only where evidence names a case, oracle or test"
        in index_md
    )
    assert "| Category | Entries | Measured | Not Measured |" in index_md
    assert "#2058" in index_md
    assert "#2072" in index_md
    assert "not yet indexed" not in index_md
    assert "internal-writes.md" in index_md
    assert "internal-writes.json" in index_md
    assert "--kind internal_write" in index_md
    assert "spyres map check" in index_md
    for slug in (
        "controls",
        "columns",
        "hooks",
        "fields",
        "routines",
        "internal-writes",
    ):
        page_md = small_files[f"mesa-to-spyres/{slug}.md"]
        assert (
            "| Status | Entries | Measured | Not Measured | Share | Meaning |"
            in page_md
        )
        assert "not measured (#2058)" in page_md
        assert (
            "ported; measured only where evidence names a case, oracle or test"
            in page_md
        )
        assert "Internal Writes" in page_md

    for uri, text in small_files.items():
        assert "\u2014" not in text, uri
        assert "DECISIONS" not in text, uri

    # Large 8,200+ row map scales cleanly without freezing or truncating JSON.
    large_map = _build_synthetic_map(extra_routines=8200)
    large_files = renderer.render_migration_map_files(large_map)
    large_routines = json.loads(large_files["mesa-to-spyres/routines.json"])
    assert large_routines["total"] == 8204
    assert len(large_routines["rows"]) == 8204
    assert "8,204" in large_files["mesa-to-spyres/routines.md"]
    assert "8,204" in large_files["mesa-to-spyres/index.md"]


def test_render_migration_map_pages_real_repo_wires_hooks_and_discloses() -> (
    None
):
    """Real repo renderer uses canonical evidence counts on all pages."""
    renderer = _load_script_module("render_migration_map_pages", RENDERER_PATH)
    real_files = renderer.render_migration_map_site_files(REPO_ROOT)
    summary = json.loads(real_files["mesa-to-spyres/summary.json"])
    assert summary["measured_by_kind_status"]["routine"]["ported"] == 4968
    assert summary["not_measured_by_kind_status"]["routine"]["ported"] == 572
    assert (
        summary["measured_count"] + summary["not_measured_count"]
        == summary["total_entries"]
    )
    assert "not measured (#2058)" in real_files["mesa-to-spyres/routines.md"]
    assert (
        "ported; measured only where evidence names a case, oracle or test"
        in real_files["mesa-to-spyres/index.md"]
    )


def test_mkdocs_hooks_exposes_generated_mesa_to_spyres_files(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real repo renders 7,997+ routines and ``mkdocs_hooks`` wires all URIs."""

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network calls are forbidden")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid)

    renderer = _load_script_module("render_migration_map_pages", RENDERER_PATH)
    real_files = renderer.render_migration_map_site_files(REPO_ROOT)
    routines_payload = json.loads(real_files["mesa-to-spyres/routines.json"])
    assert routines_payload["total"] >= 7997
    assert len(routines_payload["rows"]) == routines_payload["total"]

    # Stub mkdocs modules so this test runs in Python shards without mkdocs.
    mkdocs_mod = types.ModuleType("mkdocs")
    mkdocs_cfg_pkg = types.ModuleType("mkdocs.config")
    mkdocs_cfg_mod = types.ModuleType("mkdocs.config.defaults")
    mkdocs_cfg_mod.MkDocsConfig = object  # type: ignore[attr-defined]
    mkdocs_struct_pkg = types.ModuleType("mkdocs.structure")
    mkdocs_files_mod = types.ModuleType("mkdocs.structure.files")
    mkdocs_pages_mod = types.ModuleType("mkdocs.structure.pages")

    class _StubFile:
        def __init__(self, src_uri: str, content: str) -> None:
            self.src_uri = src_uri
            self.content = content

        @classmethod
        def generated(
            cls,
            _config: Any,
            src_uri: str,
            *,
            content: str = "",
        ) -> _StubFile:
            return cls(src_uri=src_uri, content=content)

    class _StubFiles:
        def __init__(self, items: list[_StubFile]) -> None:
            self._items = list(items)

        def get_file_from_path(self, path: str) -> _StubFile | None:
            for item in self._items:
                if item.src_uri == path:
                    return item
            return None

        def remove(self, item: _StubFile) -> None:
            self._items.remove(item)

        def append(self, item: _StubFile) -> None:
            self._items.append(item)

        def __iter__(self) -> Iterator[_StubFile]:
            return iter(self._items)

    mkdocs_files_mod.File = _StubFile  # type: ignore[attr-defined]
    mkdocs_files_mod.Files = _StubFiles  # type: ignore[attr-defined]
    mkdocs_pages_mod.Page = object  # type: ignore[attr-defined]
    for mod_name, mod_obj in (
        ("mkdocs", mkdocs_mod),
        ("mkdocs.config", mkdocs_cfg_pkg),
        ("mkdocs.config.defaults", mkdocs_cfg_mod),
        ("mkdocs.structure", mkdocs_struct_pkg),
        ("mkdocs.structure.files", mkdocs_files_mod),
        ("mkdocs.structure.pages", mkdocs_pages_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    # Check mkdocs_hooks integrates migration-map generation into render &
    # on_files cleanly without running slow full-history dashboard collection.
    hooks = _load_script_module("mkdocs_hooks_test_stub", HOOKS_PATH)
    monkeypatch.delitem(sys.modules, "mkdocs_hooks_test_stub", raising=False)
    monkeypatch.setattr(
        hooks.fetch, "resolve_mesa_test_inputs_dir", lambda: REPO_ROOT
    )
    monkeypatch.setattr(
        hooks.dashboard, "load_published_history", lambda _root: []
    )
    monkeypatch.setattr(
        hooks.dashboard,
        "build_dashboard_data",
        lambda *_args, **_kwargs: {"stub": True},
    )
    monkeypatch.setattr(
        hooks.dashboard,
        "render_site_files",
        lambda _data: {"benchmarks/progress-dashboard.md": "# Stub\n"},
    )
    monkeypatch.setattr(
        hooks.render_coverage_map_page,
        "render_coverage_map_markdown",
        lambda _root: "# Stub\n",
    )
    monkeypatch.setattr(
        hooks._scorecard,
        "render_module_scorecard_markdown",
        lambda _root: "# Stub\n",
    )
    monkeypatch.setattr(
        hooks.render_case_status_history,
        "render_page",
        lambda _root: "# Stub\n",
    )
    monkeypatch.setattr(
        hooks.routine_table,
        "render_outputs",
        lambda root: {
            root / hooks.routine_table.MD_RELPATH: "# Stub\n",
            root / hooks.routine_table.JSON_RELPATH: "{}\n",
            root / hooks._oracle_provenance.REPORT_MD_RELPATH: "# Stub\n",
            root / hooks._oracle_provenance.REPORT_JSON_RELPATH: "{}\n",
        },
    )
    monkeypatch.setattr(
        hooks.build_python_inventory,
        "render_outputs",
        lambda root: {
            root / hooks.build_python_inventory.MD_RELPATH: "# Stub\n",
            root / hooks.build_python_inventory.JSON_RELPATH: "{}\n",
        },
    )

    generated, _data = hooks.render_generated_docs(REPO_ROOT)
    for expected_uri in (
        "mesa-to-spyres/index.md",
        "mesa-to-spyres/summary.json",
        "mesa-to-spyres/controls.md",
        "mesa-to-spyres/controls.json",
        "mesa-to-spyres/routines.md",
        "mesa-to-spyres/routines.json",
        "mesa-to-spyres/internal-writes.md",
        "mesa-to-spyres/internal-writes.json",
    ):
        assert expected_uri in generated

    cfg = types.SimpleNamespace(
        config_file_path=str(REPO_ROOT / "mkdocs.yml"),
        docs_dir=str(REPO_ROOT / "docs"),
        site_dir=str(tmp_path / "site"),
        use_directory_urls=True,
    )
    files_obj = _StubFiles([])
    out_files = hooks.on_files(files_obj, cfg)
    out_uris = {f.src_uri for f in out_files}
    assert "mesa-to-spyres/index.md" in out_uris
    assert "mesa-to-spyres/routines.json" in out_uris
    assert "mesa-to-spyres/internal-writes.md" in out_uris
    assert "mesa-to-spyres/internal-writes.json" in out_uris


def test_mkdocs_nav_places_mesa_to_spyres_after_how_it_works_untracked() -> (
    None
):
    """``mkdocs.yml`` puts ``MESA to SPYRES`` after ``How It Works``."""
    raw_yml = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    # Ignore !!python/name tags only used inside markdown_extensions.
    nav_part = "nav:\n" + raw_yml.split("\nnav:\n", 1)[1]
    nav_data = yaml.safe_load(nav_part)["nav"]

    top_sections: list[tuple[str, Any]] = [
        next(iter(item.items())) for item in nav_data if isinstance(item, dict)
    ]
    top_names = [name for name, _ in top_sections]
    assert "MESA to SPYRES" in top_names
    assert "How It Works" in top_names
    assert "Reference" in top_names
    assert (
        top_names.index("MESA to SPYRES") == top_names.index("How It Works") + 1
    )
    assert top_names.index("MESA to SPYRES") != top_names.index("Reference")

    mesa_nav = dict(top_sections)["MESA to SPYRES"]
    assert mesa_nav == [
        {"Overview": "mesa-to-spyres/index.md"},
        {"Controls": "mesa-to-spyres/controls.md"},
        {"Columns": "mesa-to-spyres/columns.md"},
        {"Hooks": "mesa-to-spyres/hooks.md"},
        {"State Fields": "mesa-to-spyres/fields.md"},
        {"Routines": "mesa-to-spyres/routines.md"},
        {"Internal Writes": "mesa-to-spyres/internal-writes.md"},
    ]

    assert "javascripts/migration-map.js" in raw_yml
    assert (REPO_ROOT / "docs" / "javascripts" / "migration-map.js").is_file()

    # Ensure generated mesa-to-spyres files are never tracked or committed.
    assert not (REPO_ROOT / "docs" / "mesa-to-spyres").exists()
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "docs/mesa-to-spyres"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == ""


def test_internal_write_lookup_searches_fields_and_filters_by_kind(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``spyres map lookup`` indexes and filters ``internal_writes.toml``."""
    map_dir = _seed_fragment_repo(tmp_path)
    (map_dir / "internal_writes.toml").write_text(
        "schema_version = 1\n\n"
        "[[internal_writes]]\n"
        'site_id = "demo_mod:initial_mass:l42"\n'
        'namelist = "controls"\n'
        'mesa_name = "initial_mass"\n'
        'mesa_source = "star/private/demo_mod.f90:42"\n'
        'rust_target = "crates/spyres-star/src/controls.rs::'
        'star_evolve_step_part1"\n'
        'status = "ported"\n'
        'trigger = "when adjusting starting mass during demo setup"\n'
        'evidence = "case:star/1.3M_ms_high_Z"\n'
        'issues = ["#1815"]\n'
        'notes = "runtime adjustment note"\n\n'
        "[[internal_writes]]\n"
        'site_id = "demo_ast:save_mode_filename:l99"\n'
        'namelist = "astero_search_controls"\n'
        'mesa_name = "save_mode_filename"\n'
        'mesa_source = "astero/private/demo_ast.f90:99"\n'
        'rust_target = ""\n'
        'status = "unimplemented"\n'
        'trigger = "when saving mode output"\n'
        'evidence = ""\n'
        'issues = ["#1704"]\n',
        encoding="utf-8",
    )
    loaded = store.load_migration_map(
        map_dir, repo_root=tmp_path, include_routines=False
    )
    iw_entry = loaded.internal_writes[0]
    keys = lookup.entry_search_keys(iw_entry)
    assert "demo_mod:initial_mass:l42" in keys.primary
    assert "initial_mass" in keys.primary
    assert "controls::initial_mass" in keys.primary
    assert "controls.initial_mass" in keys.primary
    assert "controls" in keys.secondary
    assert "star/private/demo_mod.f90:42" in keys.secondary
    assert "star/private/demo_mod.f90" in keys.secondary
    assert "star_evolve_step_part1" in keys.secondary
    assert "#1815" in keys.secondary

    assert [
        e.site_id
        for e in lookup.lookup_internal_writes(
            loaded.internal_writes, "demo_mod:initial_mass:l42", exact=True
        )
    ] == ["demo_mod:initial_mass:l42"]
    assert lookup.lookup_internal_writes(loaded.internal_writes, "   ") == ()
    assert (
        lookup.lookup_internal_writes(loaded.internal_writes, "mass", limit=0)
        == ()
    )
    assert [
        e.site_id
        for e in lookup.lookup_internal_writes(
            loaded.internal_writes,
            "save_mode_filename",
            status="unimplemented",
        )
    ] == ["demo_ast:save_mode_filename:l99"]
    with pytest.raises(ValueError, match="non-negative"):
        lookup.lookup_internal_writes(loaded.internal_writes, "mass", limit=-1)
    with pytest.raises(ValueError):
        lookup.lookup_internal_writes(
            loaded.internal_writes, "mass", status="bogus"
        )
    with pytest.raises(ValueError, match="valid lookup kind"):
        lookup.build_lookup_report(
            loaded.entries,
            loaded.entry_origins,
            "mass",
            internal_writes=loaded.internal_writes,
            kind="bogus",
        )

    # Combined CLI lookup returns both control and internal_write matches.
    rc_both = cli.main(
        [
            "map",
            "lookup",
            "initial_mass",
            "--exact",
            "--json",
            "--no-routines",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
        ]
    )
    cap_both = capsys.readouterr()
    assert rc_both == 0, cap_both.err
    payload_both = json.loads(cap_both.out)
    assert payload_both["count"] == 2
    assert [m["kind"] for m in payload_both["matches"]] == [
        "control",
        "internal_write",
    ]
    assert payload_both["matches"][1]["site_id"] == "demo_mod:initial_mass:l42"
    assert (
        payload_both["matches"][1]["origin"]
        == "internal_writes.toml#internal_writes[0]"
    )

    # Filtering by --kind control excludes internal writes.
    rc_ctrl = cli.main(
        [
            "map",
            "lookup",
            "initial_mass",
            "--kind",
            "control",
            "--exact",
            "--json",
            "--no-routines",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
        ]
    )
    cap_ctrl = capsys.readouterr()
    assert rc_ctrl == 0, cap_ctrl.err
    assert json.loads(cap_ctrl.out)["count"] == 1

    # Search by site_id, mesa_name, namelist, mesa_source, rust_target, trigger.
    for query in (
        "demo_mod:initial_mass:l42",
        "initial_mass",
        "controls",
        "star/private/demo_mod.f90:42",
        "star_evolve_step_part1",
        "adjusting starting mass",
    ):
        rc_iw = cli.main(
            [
                "map",
                "lookup",
                query,
                "--kind",
                "internal_write",
                "--no-routines",
                "--map-dir",
                str(map_dir),
                "--repo-root",
                str(tmp_path),
            ]
        )
        cap_iw = capsys.readouterr()
        assert rc_iw == 0, f"{query}: {cap_iw.err}\n{cap_iw.out}"
        assert "internal_write" in cap_iw.out
        assert "demo_mod:initial_mass:l42" in cap_iw.out
        assert "Trigger:" in cap_iw.out
        assert "internal_writes.toml#internal_writes[0]" in cap_iw.out


def test_real_repo_lookup_and_renderer_index_internal_writes(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real repo lookup and MkDocs payloads index all internal_writes rows."""

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network or subprocess calls forbidden")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid)
    monkeypatch.setattr(subprocess, "run", _forbid)

    loaded = store.load_migration_map(REAL_MAP_DIR)
    expected_iw = len(loaded.internal_writes)
    assert expected_iw >= 100

    rc_site = cli.main(
        [
            "map",
            "lookup",
            "adipls_support:save_mode_filename:l183",
            "--exact",
            "--json",
            "--map-dir",
            str(REAL_MAP_DIR),
            "--repo-root",
            str(REPO_ROOT),
        ]
    )
    cap_site = capsys.readouterr()
    assert rc_site == 0, cap_site.err
    site_payload = json.loads(cap_site.out)
    assert site_payload["count"] == 1
    row = site_payload["matches"][0]
    assert row["kind"] == "internal_write"
    assert row["namelist"] == "astero_search_controls"
    assert row["mesa_name"] == "save_mode_filename"
    assert row["mesa_source"] == "astero/private/adipls_support.f90:183"
    assert "resolve_mode_save_path" in row["rust_target"]

    rc_name = cli.main(
        [
            "map",
            "lookup",
            "max_years_for_timestep",
            "--kind",
            "internal_write",
            "--exact",
            "--json",
            "--map-dir",
            str(REAL_MAP_DIR),
            "--repo-root",
            str(REPO_ROOT),
        ]
    )
    cap_name = capsys.readouterr()
    assert rc_name == 0, cap_name.err
    name_payload = json.loads(cap_name.out)
    expected_max_yr = sum(
        1
        for iw in loaded.internal_writes
        if iw.mesa_name.lower() == "max_years_for_timestep"
    )
    assert name_payload["count"] == expected_max_yr

    rc_unimpl = cli.main(
        [
            "map",
            "lookup",
            "fill_arrays_with_nans",
            "--kind",
            "internal_write",
            "--status",
            "unimplemented",
            "--json",
            "--map-dir",
            str(REAL_MAP_DIR),
            "--repo-root",
            str(REPO_ROOT),
        ]
    )
    cap_unimpl = capsys.readouterr()
    assert rc_unimpl == 0, cap_unimpl.err
    unimpl_payload = json.loads(cap_unimpl.out)
    assert unimpl_payload["count"] == 1
    assert (
        unimpl_payload["matches"][0]["site_id"]
        == "run_star_support:fill_arrays_with_nans:l3629"
    )
    assert "#1704" in unimpl_payload["matches"][0]["issues"]

    renderer = _load_script_module("render_migration_map_pages", RENDERER_PATH)
    real_files = renderer.render_migration_map_site_files(REPO_ROOT)
    iw_payload = json.loads(real_files["mesa-to-spyres/internal-writes.json"])
    assert iw_payload["kind"] == "internal_write"
    assert iw_payload["total"] == expected_iw
    assert len(iw_payload["rows"]) == expected_iw
    assert (
        iw_payload["measured_count"] + iw_payload["not_measured_count"]
        == expected_iw
    )
    assert sum(iw_payload["status_counts"].values()) == expected_iw
    assert iw_payload["namelists"]
    assert iw_payload["packages"] == ["astero", "binary", "star"]
    sample_row = next(
        r
        for r in iw_payload["rows"]
        if r["site_id"] == "adipls_support:save_mode_filename:l183"
    )
    assert sample_row["transform"] == sample_row["site_id"]
    assert sample_row["read_when"] == sample_row["trigger"]
    assert sample_row["evidence_measured"] is True

    summary = json.loads(real_files["mesa-to-spyres/summary.json"])
    assert summary["internal_write_count"] == expected_iw
    assert (
        summary["internal_writes_measured_count"]
        == (iw_payload["measured_count"])
    )
    assert (
        summary["internal_writes_not_measured_count"]
        == (iw_payload["not_measured_count"])
    )
    assert (
        summary["internal_writes_status_counts"] == iw_payload["status_counts"]
    )

    iw_md = real_files["mesa-to-spyres/internal-writes.md"]
    assert 'data-map-kind="internal_write"' in iw_md
    assert 'data-map-json="internal-writes.json"' in iw_md
    assert f"{expected_iw:,}" in iw_md
    assert "not measured (#2058)" in iw_md

    index_md = real_files["mesa-to-spyres/index.md"]
    assert "not yet indexed" not in index_md
    assert f"`{expected_iw:,}` catalogued sites" in index_md
    assert "internal-writes.md" in index_md
    assert "internal-writes.json" in index_md
