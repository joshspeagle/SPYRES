# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``spyres.migrate`` schema, store, validator, and CLI."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tomllib

import pytest

from spyres import cli
from spyres.migrate import check, schema, store

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
REAL_MAP_DIR: pathlib.Path = REPO_ROOT / "benchmarks" / "migration_map"
# Flipped to True by V2-M7 (#2004) once all fragments are regenerated and
# benchmarks/migration_map_evidence_allowlist.toml is deleted.
REQUIRE_ZERO_REAL_MAP_WARNINGS: bool = False


def _seed_rust_crate(repo_root: pathlib.Path) -> None:
    """Create minimal Rust files and case manifest under ``repo_root``."""
    src_dir = repo_root / "crates" / "spyres-star" / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "controls.rs").write_text(
        "// comment_only_sym should never resolve\n"
        'pub const DOC_TAG: &str = "string_only_sym";\n'
        "pub struct StarControls {\n"
        "    pub initial_mass: f64,\n"
        "    pub mesh_delta_coeff: f64,\n"
        "}\n"
        "impl StarControls {\n"
        "    pub fn validate(&self) -> bool {\n"
        "        true\n"
        "    }\n"
        "}\n"
        "pub trait StarExtras {\n"
        "    fn extras_startup(&mut self);\n"
        "}\n"
        "pub fn do_step() {}\n"
        "pub mod nested {\n"
        "    pub fn inner_fn() {}\n"
        "}\n",
        encoding="utf-8",
    )
    star_lib = repo_root / "crates" / "spyres-star" / "src" / "lib.rs"
    star_lib.write_text(
        "#[test]\nfn do_step() {}\n"
        "#[test]\nfn unused_flag_ignored() {}\n"
        "#[test]\nfn legacy_scratch_not_applicable() {}\n"
        "#[test]\nfn evolve_relax_dt() {}\n",
        encoding="utf-8",
    )
    schema_test = repo_root / "crates" / "spyres-schema" / "tests" / "pg.rs"
    schema_test.parent.mkdir(parents=True, exist_ok=True)
    schema_test.write_text(
        "#[test]\nfn pgstar_headless_omitted() {}\n",
        encoding="utf-8",
    )
    kap_test = repo_root / "crates" / "spyres-kap" / "tests" / "kap_golden.rs"
    kap_test.parent.mkdir(parents=True, exist_ok=True)
    kap_test.write_text(
        "#[test]\nfn test_kap_co_enhanced_matches_fortran_golden_test_2() {}\n",
        encoding="utf-8",
    )
    py_test = repo_root / "tests" / "migrate" / "test_migration_map.py"
    py_test.parent.mkdir(parents=True, exist_ok=True)
    py_test.write_text(
        "def test_source_path_evidence_rejected():\n    pass\n"
        "def test_foo():\n    pass\n",
        encoding="utf-8",
    )
    manifest = repo_root / check.DEFAULT_CASE_MANIFEST_RELPATH
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        "[[cases]]\n"
        'suite = "star"\n'
        'case = "1.3M_ms_high_Z"\n\n'
        "[[cases]]\n"
        'suite = "star"\n'
        'case = "1M_pre_ms_to_wd"\n\n'
        "[[cases]]\n"
        'suite = "star"\n'
        'case = "12M_pre_ms_to_core_collapse"\n\n'
        "[[cases]]\n"
        'suite = "binary"\n'
        'case = "double_bh"\n\n'
        "[[cases]]\n"
        'suite = "astero"\n'
        'case = "astero_gyre"\n',
        encoding="utf-8",
    )


def _write_toml(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _join_blocks(*blocks: str) -> str:
    return "\n".join(blocks)


def _valid_row(
    *,
    kind: str = "control",
    namelist: str | None = "controls",
    mesa_name: str = "initial_mass",
    mesa_source: str = "star/defaults/controls.defaults:36",
    rust_target: str = (
        "crates/spyres-star/src/controls.rs::StarControls::initial_mass"
    ),
    python_name: str = "",
    status: str = "ported",
    transform: str = "identity",
    evidence: str = "case:star/1.3M_ms_high_Z",
    issues: list[str] | None = None,
    read_when: str | None = None,
    notes: str | None = None,
    plot_support: str | None = None,
    plot_option: str | None = None,
) -> str:
    lines = ["[[rows]]", f'kind = "{kind}"']
    if namelist is not None:
        lines.append(f'namelist = "{namelist}"')
    lines.extend(
        [
            f'mesa_name = "{mesa_name}"',
            f'mesa_source = "{mesa_source}"',
            f'rust_target = "{rust_target}"',
            f'python_name = "{python_name}"',
            f'status = "{status}"',
            f'transform = "{transform}"',
            f'evidence = "{evidence}"',
            f"issues = {json.dumps(issues if issues is not None else [])}",
        ]
    )
    if read_when is not None:
        lines.append(f'read_when = "{read_when}"')
    if notes is not None:
        lines.append(f'notes = "{notes}"')
    if plot_support is not None:
        lines.append(f'plot_support = "{plot_support}"')
    if plot_option is not None:
        lines.append(f'plot_option = "{plot_option}"')
    return "\n".join(lines) + "\n"


def _seed_synthetic_all_kinds(map_dir: pathlib.Path) -> None:
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                kind="control",
                namelist="controls",
                mesa_name="initial_mass",
                status="ported",
            ),
            _valid_row(
                kind="control",
                namelist="kap",
                mesa_name="initial_mass",
                mesa_source="kap/defaults/kap.defaults:41",
                rust_target="crates/spyres-star/src/controls.rs::StarControls",
                status="inert_unless_enabled",
                read_when="use_type2",
                notes="Distinct namelist keeps key unique.",
            ),
            _valid_row(
                kind="control",
                namelist="pgstar",
                mesa_name="Grid1_win_flag",
                mesa_source="star/defaults/pgstar.defaults:10",
                rust_target="",
                status="headless_plotting",
                plot_support="approximated",
                plot_option=(
                    "spyres.plotting.pgstar.case:enabled_panels:grid1_win_flag"
                ),
                transform="none",
                evidence="test:spyres-schema::pgstar_headless_omitted",
            ),
            _valid_row(
                kind="control",
                namelist="star_job",
                mesa_name="unused_flag",
                mesa_source="star/defaults/star_job.defaults:12",
                rust_target="",
                status="unused",
                transform="",
                evidence="test:spyres-star::unused_flag_ignored",
            ),
        ),
    )
    _write_toml(
        map_dir / "columns.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                kind="column",
                namelist=None,
                mesa_name="model_number",
                mesa_source="star/defaults/history_columns.list:41",
                rust_target="crates/spyres-star/src/controls.rs::do_step",
                status="partial",
                issues=["#1817"],
            ),
        ),
    )
    _write_toml(
        map_dir / "hooks.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                kind="hook",
                namelist=None,
                mesa_name="extras_startup",
                mesa_source="star/job/other_extras.f90:10-20",
                rust_target=(
                    "crates/spyres-star/src/controls.rs::"
                    "StarExtras::extras_startup"
                ),
                status="ported",
            ),
        ),
    )
    _write_toml(
        map_dir / "fields.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                kind="field",
                namelist=None,
                mesa_name="star_age",
                mesa_source="star_data/public/star_data_step_work.inc:795",
                rust_target="",
                status="unimplemented",
                transform="",
                evidence="",
                issues=["joshspeagle/SPYRES#1817"],
            ),
            _valid_row(
                kind="field",
                namelist=None,
                mesa_name="legacy_scratch",
                mesa_source="star_data/public/star_data_def.inc:10",
                rust_target="",
                status="not_applicable",
                transform="",
                evidence="test:spyres-star::legacy_scratch_not_applicable",
            ),
        ),
    )
    _write_toml(
        map_dir / "routines.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                kind="routine",
                namelist=None,
                mesa_name="do_step",
                mesa_source="star/private/evolve.f90:100",
                rust_target="",
                status="deferred",
                transform="",
                evidence="",
                issues=["#804"],
            ),
        ),
    )
    _write_toml(
        map_dir / "internal_writes.toml",
        "schema_version = 1\n\n"
        "[[internal_writes]]\n"
        'site_id = "evolve:relax_dt"\n'
        'namelist = "controls"\n'
        'mesa_name = "max_timestep"\n'
        'mesa_source = "star/private/evolve.f90:710"\n'
        'rust_target = "crates/spyres-star/src/controls.rs::do_step"\n'
        'status = "ported"\n'
        'trigger = "during initial timestep relaxation"\n'
        'evidence = "test:spyres-star::evolve_relax_dt"\n'
        "issues = []\n",
    )


def test_real_repository_migration_map_passes_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Committed ``benchmarks/migration_map`` validates cleanly via CLI."""
    loaded = store.load_migration_map(REAL_MAP_DIR)
    assert loaded.schema_version == 1
    assert set(loaded.kind_counts()) == {k.value for k in schema.EntryKind}
    assert all(count >= 1 for count in loaded.kind_counts().values())
    assert loaded.get_control("controls", "initial_mass") is not None
    assert loaded.get_control("kap", "zbase") is not None
    manifest_cases, manifest_errors = check.load_case_manifest_ids(REPO_ROOT)
    assert not manifest_errors
    expected_python_names = {
        ("control", "controls", "initial_mass"): "controls.initial_mass",
        ("control", "kap", "zbase"): "kap.zbase",
        ("field", "star_age"): "star_age",
        ("hook", "extras_startup"): "extras_startup",
    }
    seed_keys_seen: set[tuple[str, ...]] = set()
    for entry in loaded.entries:
        if entry.identity_key not in check.M0_SEED_IDENTITY_KEYS:
            continue
        seed_keys_seen.add(entry.identity_key)
        assert entry.python_name == expected_python_names[entry.identity_key]
        assert (
            schema.find_source_path_evidence(
                entry.evidence, valid_cases=manifest_cases
            )
            is None
        )
    assert seed_keys_seen == check.M0_SEED_IDENTITY_KEYS

    rc = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(REAL_MAP_DIR),
            "--repo-root",
            str(REPO_ROOT),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert "Migration map OK:" in captured.out
    assert "ERROR:" not in captured.err
    if REQUIRE_ZERO_REAL_MAP_WARNINGS:
        assert not captured.err

    rc_wc = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(REAL_MAP_DIR),
            "--repo-root",
            str(REPO_ROOT),
            "--warning-counts",
        ]
    )
    cap_wc = capsys.readouterr()
    assert rc_wc == 0, cap_wc.err
    assert "ERROR:" not in cap_wc.err
    wc_parsed = tomllib.loads(cap_wc.out)
    assert set(wc_parsed) == {"max_unevidenced"}
    wc_counts = wc_parsed["max_unevidenced"]
    assert isinstance(wc_counts, dict)
    allowlist_path = (
        REAL_MAP_DIR.parent / "migration_map_evidence_allowlist.toml"
    )
    assert not allowlist_path.exists()
    ratchet_path = REAL_MAP_DIR.parent / check.DEFAULT_UNEVIDENCED_RATCHET_NAME
    assert ratchet_path.is_file()
    ratchet, ratchet_errs = check.load_unevidenced_ratchet(ratchet_path)
    assert not ratchet_errs, ratchet_errs
    assert ratchet is not None
    assert ratchet.tracking_issue == check.DEFAULT_UNEVIDENCED_ISSUE
    assert wc_parsed == {"max_unevidenced": dict(ratchet.max_unevidenced)}
    assert sum(wc_counts.values()) == 357
    assert "357 unevidenced row(s) tracked under #2058" in cap_wc.err


def test_real_repository_migration_map_json_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``spyres map check --json`` emits valid structured JSON and exit 0."""
    rc = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(REAL_MAP_DIR),
            "--repo-root",
            str(REPO_ROOT),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert not payload["errors"]
    assert payload["warning_count"] == len(payload["warnings"])
    assert (
        sum(payload["warnings_by_fragment"].values())
        == payload["warning_count"]
    )
    if REQUIRE_ZERO_REAL_MAP_WARNINGS:
        assert payload["warnings_by_fragment"] == {}
        assert payload["warnings"] == []
        assert payload["warning_count"] == 0
    assert payload["entry_count"] >= 5
    assert set(payload["counts_by_kind"]) == {k.value for k in schema.EntryKind}


def test_all_five_kinds_all_statuses_and_dump_roundtrip(
    tmp_path: pathlib.Path,
) -> None:
    """Synthetic fragments covering all 5 kinds and 8 statuses round-trip."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _seed_synthetic_all_kinds(map_dir)

    report = check.check_migration_map(
        map_dir, tmp_path, include_routines=False
    )
    assert report.ok, report.errors
    assert report.entry_count == 9
    assert report.internal_write_count == 1
    assert report.counts_by_kind == {
        "control": 4,
        "column": 1,
        "hook": 1,
        "field": 2,
        "routine": 1,
    }

    loaded = store.load_migration_map(map_dir, include_routines=False)
    assert loaded.get("hook", "extras_startup") is not None
    assert loaded.get_internal_write("evolve:relax_dt") is not None
    assert loaded.get("control", "initial_mass", namelist="kap") is not None

    roundtrip_dir = tmp_path / "roundtrip"
    for kind in schema.EntryKind:
        _write_toml(
            roundtrip_dir / f"{kind.value}s.toml",
            store.dump_fragment_toml(loaded.by_kind(kind)),
        )
    _write_toml(
        roundtrip_dir / "internal_writes.toml",
        store.dump_fragment_toml((), internal_writes=loaded.internal_writes),
    )
    rt_report = check.check_migration_map(
        roundtrip_dir, tmp_path, include_routines=False
    )
    assert rt_report.ok, rt_report.errors
    assert rt_report.entry_count == len(loaded.entries)


def test_duplicate_keys_rejected_within_and_across_fragments(
    tmp_path: pathlib.Path,
) -> None:
    """Duplicate identity keys fail both within one file and across files."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _write_toml(
        map_dir / "controls_a.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(kind="control", namelist="controls", mesa_name="Zbase"),
            _valid_row(kind="control", namelist="controls", mesa_name="zbase"),
        ),
    )
    _write_toml(
        map_dir / "controls_b.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(kind="control", namelist="controls", mesa_name="Zbase"),
            _valid_row(
                kind="routine",
                namelist=None,
                mesa_name="do_step",
                mesa_source="star/private/evolve.f90:10",
                rust_target="crates/spyres-star/src/controls.rs::do_step",
            ),
        ),
    )
    _write_toml(
        map_dir / "routines_b.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                kind="routine",
                namelist=None,
                mesa_name="do_step",
                mesa_source="star/private/evolve.f90:10",
                rust_target="crates/spyres-star/src/controls.rs::do_step",
            ),
        ),
    )

    report = check.check_migration_map(map_dir, tmp_path)
    assert not report.ok
    joined = "\n".join(report.errors)
    assert "duplicate identity key ('control', 'controls', 'zbase')" in joined
    assert "duplicate identity key ('routine', 'do_step')" in joined


@pytest.mark.parametrize(
    ("bad_field", "replacement", "expected_substr"),
    [
        ("kind", 'kind = "widget"', "unknown kind"),
        ("status", 'status = "almost_done"', "unknown status"),
        (
            "mesa_source",
            f'mesa_source = "controls.defaults{":"}36"',
            "mesa_source",
        ),
        ("mesa_source", 'mesa_source = "star/defaults/x.f90"', "mesa_source"),
        (
            "mesa_source",
            f'mesa_source = "star/defaults/x.f90{":"}0"',
            "mesa_source",
        ),
        (
            "mesa_source",
            f'mesa_source = "star/defaults/x.f90{":"}20-10"',
            "mesa_source",
        ),
        (
            "mesa_source",
            'mesa_source = "crates/spyres-star/src/controls.rs:1"',
            "expected upstream MESA path",
        ),
        ("issues", 'issues = ["1817"]', "malformed issue reference"),
        ("issues", 'issues = ["#0"]', "malformed issue reference"),
        ("issues", 'issues = ["BAD-1"]', "malformed issue reference"),
        ("issues", 'issues = ["#1817", "#1817"]', "duplicate issue"),
        ("issues", 'issues = "#1817"', "must be a list of strings"),
        ("transform", 'transform = ""', "requires non-empty 'transform'"),
        ("evidence", 'evidence = ""', "requires non-empty 'evidence'"),
        ("rust_target", 'rust_target = ""', "requires non-empty 'rust_target'"),
    ],
)
def test_invalid_field_values_rejected(
    tmp_path: pathlib.Path,
    bad_field: str,
    replacement: str,
    expected_substr: str,
) -> None:
    """Malformed kinds, statuses, citations, issues, and blanks are rejected."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    base_lines = _valid_row().splitlines()
    mutated = [
        replacement if line.startswith(f"{bad_field} =") else line
        for line in base_lines
    ]
    _write_toml(map_dir / "controls.toml", "\n".join(mutated) + "\n")

    report = check.check_migration_map(map_dir, tmp_path)
    assert not report.ok
    assert any(expected_substr in err for err in report.errors), report.errors


@pytest.mark.parametrize(
    "missing_key",
    [
        "kind",
        "namelist",
        "mesa_name",
        "mesa_source",
        "rust_target",
        "python_name",
        "status",
        "transform",
        "evidence",
        "issues",
    ],
)
def test_missing_required_field_rejected(
    tmp_path: pathlib.Path,
    missing_key: str,
) -> None:
    """Removing any required row key fails validation loudly."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    lines = [
        line
        for line in _valid_row().splitlines()
        if not line.startswith(f"{missing_key} =")
    ]
    _write_toml(map_dir / "controls.toml", "\n".join(lines) + "\n")

    report = check.check_migration_map(map_dir, tmp_path)
    assert not report.ok
    assert any(missing_key in err for err in report.errors), report.errors


def test_unknown_fields_stem_mismatches_and_bad_schema_rejected(
    tmp_path: pathlib.Path,
) -> None:
    """Unknown keys, wrong-stem kinds, bool schema_version, and stray files."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = true",
            'unexpected_top = "bad"\n',
            f"{_valid_row(kind='hook', namelist='x', mesa_name='extras')}"
            'extra_col = "nope"\n',
        ),
    )
    (map_dir / "stray.txt").write_text("bad\n", encoding="utf-8")
    report = check.check_migration_map(map_dir, tmp_path)
    assert not report.ok
    joined = "\n".join(report.errors)
    assert "schema_version" in joined
    assert "unknown top-level key(s): ['unexpected_top']" in joined
    assert "unknown field(s): ['extra_col']" in joined
    assert "does not match fragment kind 'control'" in joined
    assert "only valid for kind 'control'" in joined
    assert "unexpected non-TOML entry" in joined


@pytest.mark.parametrize("status", ["partial", "unimplemented", "deferred"])
def test_missing_issues_on_gap_statuses_rejected(
    tmp_path: pathlib.Path,
    status: str,
) -> None:
    """Gap statuses (partial, unimplemented, deferred) require issues."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    rust_target = (
        "crates/spyres-star/src/controls.rs::do_step"
        if status == "partial"
        else ""
    )
    transform = "identity" if status == "partial" else ""
    evidence = "case:star/1M_pre_ms_to_wd"
    _write_toml(
        map_dir / "routines.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                kind="routine",
                namelist=None,
                mesa_name="do_step",
                mesa_source="star/private/evolve.f90:10",
                rust_target=rust_target,
                status=status,
                transform=transform,
                evidence=evidence,
                issues=[],
            ),
        ),
    )
    report = check.check_migration_map(map_dir, tmp_path)
    assert not report.ok
    assert any("requires at least one issue" in err for err in report.errors)


@pytest.mark.parametrize(
    ("bad_target", "expected_substr"),
    [
        (
            "crates/spyres-star/src/missing_file.rs::do_step",
            "unresolved rust_target file",
        ),
        (
            "crates/spyres-star/src/controls.rs::missing_symbol",
            "unresolved Rust symbol 'missing_symbol'",
        ),
        (
            "crates/spyres-star/src/controls.rs::comment_only_sym",
            "unresolved Rust symbol 'comment_only_sym'",
        ),
        (
            "crates/spyres-star/src/controls.rs::string_only_sym",
            "unresolved Rust symbol 'string_only_sym'",
        ),
        (
            "crates/spyres-star/src/controls.rs::StarControls::missing_field",
            "unresolved Rust symbol 'StarControls::missing_field'",
        ),
        (
            "crates/spyres-star/src/controls.rs::StarControls::fn",
            "unresolved Rust symbol 'StarControls::fn'",
        ),
        (
            "crates/spyres-star/src/controls.rs::StarControls::do_step",
            "unresolved Rust symbol 'StarControls::do_step'",
        ),
        (
            "crates/spyres-star/src/controls.rs::StarControls::extras_startup",
            "unresolved Rust symbol 'StarControls::extras_startup'",
        ),
        (
            "crates/spyres-star/src/controls.rs::MissingStruct::initial_mass",
            "unresolved Rust symbol 'MissingStruct::initial_mass'",
        ),
        (
            "crates/spyres-star/src/controls.rs:9999",
            "exceeds crates/spyres-star/src/controls.rs length",
        ),
        (
            "src/spyres/cli.py::main",
            "path must match 'crates/<crate>/src/<rel>.rs'",
        ),
    ],
)
def test_unresolved_rust_targets_rejected(
    tmp_path: pathlib.Path,
    bad_target: str,
    expected_substr: str,
) -> None:
    """Missing Rust files, out-of-range lines, and bad symbols fail."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = 1\n", _valid_row(rust_target=bad_target)
        ),
    )
    report = check.check_migration_map(map_dir, tmp_path)
    assert not report.ok
    assert any(expected_substr in err for err in report.errors), report.errors


def test_cli_exit_codes_and_stderr_on_invalid_map(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``spyres map check`` returns 1 with stderr errors and --json report."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                rust_target="crates/spyres-star/src/controls.rs::does_not_exist"
            ),
        ),
    )

    rc_plain = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
        ]
    )
    cap_plain = capsys.readouterr()
    assert rc_plain == 1
    assert "ERROR:" in cap_plain.err
    assert "does_not_exist" in cap_plain.err

    rc_json = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--json",
        ]
    )
    cap_json = capsys.readouterr()
    assert rc_json == 1
    payload = json.loads(cap_json.out)
    assert payload["ok"] is False
    assert any("does_not_exist" in err for err in payload["errors"])
    assert "ERROR:" in cap_json.err


def test_cli_bare_map_command_and_mesa_dir_check(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Bare ``spyres map`` exits 1 and ``--mesa-dir`` catches bad lines."""
    assert cli.main(["map"]) == 1
    assert "spyres map" in capsys.readouterr().err

    _seed_rust_crate(tmp_path)
    mesa_dir = tmp_path / "mesa"
    _write_toml(
        mesa_dir / "star" / "defaults" / "controls.defaults",
        "! header\ninitial_mass = 1\n",
    )
    map_dir = tmp_path / "map"
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(mesa_source="star/defaults/controls.defaults:2"),
        ),
    )
    rc_ok = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--mesa-dir",
            str(mesa_dir),
            "--no-routines",
        ]
    )
    assert rc_ok == 0
    capsys.readouterr()

    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(mesa_source="star/defaults/controls.defaults:999"),
        ),
    )
    rc_bad = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--mesa-dir",
            str(mesa_dir),
        ]
    )
    assert rc_bad == 1
    assert "exceeds star/defaults/controls.defaults" in capsys.readouterr().err


def test_cli_map_check_succeeds_without_rust_extension() -> None:
    """``spyres map check`` is pure Python and runs with ``_rust`` blocked."""
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    env.setdefault("JAX_PLATFORMS", "cpu")
    script = (
        "import sys\n"
        "sys.modules['spyres._rust'] = None\n"
        "from spyres import cli\n"
        "rc = cli.main(['map', 'check', '--repo-root', "
        f"{REPO_ROOT.as_posix()!r}])\n"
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
    assert "Migration map OK:" in proc.stdout


@pytest.mark.parametrize(
    "bad_evidence",
    [
        "crates/spyres-star/src/controls.rs",
        "src/spyres/cli.py",
        "tests/migrate/test_migration_map.py",
        "star/defaults/controls.defaults:36",
        "kap/private/kap_eval.f90:631",
        "star/private",
        "case:star/private",
        "foo/bar",
        "./local/file.rs",
        "controls.rs::StarControls",
        "controls.rs#L42",
        "star/private/evolve.f90#L10-L20",
        "https://github.com/joshspeagle/SPYRES/blob/main/src/spyres/cli.py",
        "~/mesa/star/defaults/controls.defaults",
        (
            "benchmarks/fortran_mesa/gyre_special_oracles/"
            "mesa_26_4_1_gyre_special.hex"
        ),
        "mesa_26_4_1_gyre_special.hex",
        "oracle:module_hex/eos",
        "oracle:foo.hex",
        "oracle:foo.",
        "oracle:",
        "x:crates/spyres-star/src/controls.rs",
        "x:crates/foo",
        "trust me",
        "adipls_gensr_oracles",
        "Fortran scratch pointer only.",
        "case:star/1.3M_ms_high_Z junk",
        "oracle:gyre_lapack_nan_oracle junk",
        "test:spyres-star::do_step junk",
        "tests/migrate/test_migration_map.py::test_foo junk",
        "tests/../src/spyres/cli.py::main",
        "tests/./test_migration_map.py::test_foo",
        "test:foo",
    ],
)
def test_source_path_evidence_rejected(
    tmp_path: pathlib.Path,
    bad_evidence: str,
) -> None:
    """Source-path and path-like ``evidence`` values fail without allowlist."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                mesa_name="mesh_delta_coeff",
                rust_target=(
                    "crates/spyres-star/src/controls.rs::"
                    "StarControls::mesh_delta_coeff"
                ),
                evidence=bad_evidence,
            ),
        ),
    )
    report = check.check_migration_map(map_dir, tmp_path)
    assert not report.ok
    assert report.warnings == ()
    assert any("never a source path" in err for err in report.errors), (
        report.errors
    )


@pytest.mark.parametrize(
    "good_evidence",
    [
        "case:star/1.3M_ms_high_Z",
        "star/1M_pre_ms_to_wd",
        "binary/double_bh",
        "astero/astero_gyre",
        "oracle:gyre_lapack_nan_oracle",
        "oracle:adipls_gensr_oracles",
        (
            "case:star/1.3M_ms_high_Z oracle:gyre_lapack_nan_oracle "
            "test:spyres-star::do_step"
        ),
        (
            "test:spyres-kap::kap_golden::"
            "test_kap_co_enhanced_matches_fortran_golden_test_2"
        ),
        (
            "tests/migrate/test_migration_map.py::"
            "test_source_path_evidence_rejected"
        ),
        (
            "test:tests/migrate/test_migration_map.py::"
            "test_source_path_evidence_rejected"
        ),
        "tests/migrate/test_migration_map.py::test_foo[param_1]",
    ],
)
def test_valid_case_oracle_and_test_evidence_accepted(
    tmp_path: pathlib.Path,
    good_evidence: str,
) -> None:
    """Case, oracle, and test IDs are accepted with zero errors or warnings."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                mesa_name="mesh_delta_coeff",
                rust_target=(
                    "crates/spyres-star/src/controls.rs::"
                    "StarControls::mesh_delta_coeff"
                ),
                evidence=good_evidence,
            ),
        ),
    )
    report = check.check_migration_map(
        map_dir, tmp_path, include_routines=False
    )
    assert report.ok, report.errors
    assert report.errors == ()
    assert report.warnings == ()


@pytest.mark.parametrize(
    "good_target",
    [
        "crates/spyres-star/src/controls.rs::StarControls::validate",
        "crates/spyres-star/src/controls.rs::nested::inner_fn",
    ],
)
def test_owner_scoped_rust_members_accepted(
    tmp_path: pathlib.Path,
    good_target: str,
) -> None:
    """Methods in the owner's impl block and nested mod items resolve."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                mesa_name="mesh_delta_coeff",
                rust_target=good_target,
            ),
        ),
    )
    report = check.check_migration_map(
        map_dir, tmp_path, include_routines=False
    )
    assert report.ok, report.errors


def test_missing_case_manifest_fails_closed(tmp_path: pathlib.Path) -> None:
    """Missing ``case_manifest.toml`` returns an explicit validation error."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks("schema_version = 1\n", _valid_row()),
    )
    manifest_path = tmp_path / check.DEFAULT_CASE_MANIFEST_RELPATH
    manifest_path.unlink()

    ids, manifest_errors = check.load_case_manifest_ids(tmp_path)
    assert ids is None
    assert len(manifest_errors) == 1
    assert "missing required case manifest" in manifest_errors[0]

    report = check.check_migration_map(map_dir, tmp_path)
    assert not report.ok
    assert any(
        "missing required case manifest" in err for err in report.errors
    ), report.errors


def test_allowlisted_fragment_warns_and_m0_seed_row_still_errors(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Non-D-10 evidence errors; empty evidence requires #2058 ratchet."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _write_toml(
        tmp_path / check.DEFAULT_UNEVIDENCED_RATCHET_NAME,
        "schema_version = 1\n"
        'tracking_issue = "#2058"\n\n'
        "[max_unevidenced]\n"
        '"control:ported" = 1\n'
        '"internal_write:ported" = 1\n',
    )
    _write_toml(
        map_dir / "controls_astero.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                namelist="astero_search_controls",
                mesa_name="mesh_delta_coeff",
                rust_target=(
                    "crates/spyres-star/src/controls.rs::"
                    "StarControls::mesh_delta_coeff"
                ),
                evidence="",
                issues=["#2058"],
            ),
        ),
    )
    _write_toml(
        map_dir / "internal_writes.toml",
        "schema_version = 1\n\n"
        "[[internal_writes]]\n"
        'site_id = "evolve:relax_dt"\n'
        'namelist = "controls"\n'
        'mesa_name = "max_timestep"\n'
        'mesa_source = "star/private/evolve.f90:710"\n'
        'rust_target = "crates/spyres-star/src/controls.rs::do_step"\n'
        'status = "ported"\n'
        'trigger = "during initial timestep relaxation"\n'
        'evidence = ""\n'
        'issues = ["#2058"]\n',
    )

    report = check.check_migration_map(
        map_dir, tmp_path, include_routines=False
    )
    assert report.ok, report.errors
    assert report.warnings == ()
    assert report.unevidenced_by_kind_status == {
        "control:ported": 1,
        "internal_write:ported": 1,
    }

    rc_plain = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--no-routines",
        ]
    )
    cap_plain = capsys.readouterr()
    assert rc_plain == 0
    assert "2 unevidenced tracked under #2058" in cap_plain.out
    assert "2 unevidenced row(s) tracked under #2058" in cap_plain.err

    rc_json = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--no-routines",
            "--json",
        ]
    )
    cap_json = capsys.readouterr()
    assert rc_json == 0
    payload = json.loads(cap_json.out)
    assert payload["ok"] is True
    assert payload["warning_count"] == 0
    assert payload["unevidenced_count"] == 2
    assert payload["unevidenced_by_kind_status"] == {
        "control:ported": 1,
        "internal_write:ported": 1,
    }

    rc_wc = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--no-routines",
            "--warning-counts",
        ]
    )
    cap_wc = capsys.readouterr()
    assert rc_wc == 0
    assert tomllib.loads(cap_wc.out) == {
        "max_unevidenced": {
            "control:ported": 1,
            "internal_write:ported": 1,
        }
    }
    assert "2 unevidenced row(s) tracked under #2058 across 2 bucket(s)" in (
        cap_wc.err
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "map",
                "check",
                "--map-dir",
                str(map_dir),
                "--repo-root",
                str(tmp_path),
                "--json",
                "--warning-counts",
            ]
        )
    assert exc_info.value.code == 1
    capsys.readouterr()

    # Source path in evidence always hard-errors even with ratchet present.
    _write_toml(
        map_dir / "controls_custom.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                namelist="controls",
                mesa_name="unlisted_ctrl",
                rust_target="crates/spyres-star/src/controls.rs::do_step",
                evidence="crates/spyres-star/src/controls.rs",
            ),
        ),
    )
    rc_src = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
        ]
    )
    cap_src = capsys.readouterr()
    assert rc_src == 1
    assert "controls_custom.toml#rows[0]" in cap_src.err
    assert "never a source path" in cap_src.err
    (map_dir / "controls_custom.toml").unlink()

    # Empty evidence missing #2058 fails closed.
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                namelist="controls",
                mesa_name="initial_mass",
                evidence="",
                issues=[],
            ),
        ),
    )
    rc_missing_issue = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--no-routines",
        ]
    )
    cap_missing_issue = capsys.readouterr()
    assert rc_missing_issue == 1
    assert "requires non-empty 'evidence'" in cap_missing_issue.err

    # Non-empty evidence citing stale #2058 fails closed.
    _write_toml(
        map_dir / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                namelist="controls",
                mesa_name="initial_mass",
                evidence="case:star/1.3M_ms_high_Z",
                issues=["#2058"],
            ),
        ),
    )
    rc_stale_issue = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--no-routines",
        ]
    )
    cap_stale_issue = capsys.readouterr()
    assert rc_stale_issue == 1
    assert "must not cite '#2058'" in cap_stale_issue.err


def test_allowlist_exact_ceilings_and_warning_counts_cli(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing, exceeded, and slack unevidenced ceilings all fail closed."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    ratchet_path = tmp_path / check.DEFAULT_UNEVIDENCED_RATCHET_NAME
    _write_toml(
        map_dir / "controls_astero.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                namelist="astero_search_controls",
                mesa_name="ctrl_one",
                rust_target="crates/spyres-star/src/controls.rs::do_step",
                evidence="",
                issues=["#2058"],
            ),
            _valid_row(
                namelist="astero_search_controls",
                mesa_name="ctrl_two",
                rust_target="crates/spyres-star/src/controls.rs::do_step",
                evidence="",
                issues=["#2058"],
            ),
        ),
    )

    _write_toml(
        ratchet_path,
        'schema_version = 1\ntracking_issue = "#2058"\n\n[max_unevidenced]\n',
    )
    rc_missing = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(map_dir),
            "--repo-root",
            str(tmp_path),
            "--warning-counts",
        ]
    )
    cap_missing = capsys.readouterr()
    assert rc_missing == 1
    assert tomllib.loads(cap_missing.out) == {
        "max_unevidenced": {"control:ported": 2}
    }
    assert "have no committed ceiling" in cap_missing.err

    _write_toml(
        ratchet_path,
        "schema_version = 1\n"
        'tracking_issue = "#2058"\n\n'
        "[max_unevidenced]\n"
        '"control:ported" = 1\n',
    )
    rep_high = check.check_migration_map(
        map_dir, tmp_path, include_routines=False
    )
    assert not rep_high.ok
    assert any("exceeds committed ceiling (1)" in e for e in rep_high.errors)

    _write_toml(
        ratchet_path,
        "schema_version = 1\n"
        'tracking_issue = "#2058"\n\n'
        "[max_unevidenced]\n"
        '"control:ported" = 3\n',
    )
    rep_slack = check.check_migration_map(
        map_dir, tmp_path, include_routines=False
    )
    assert not rep_slack.ok
    assert any("below committed ceiling (3)" in e for e in rep_slack.errors), (
        rep_slack.errors
    )

    _write_toml(
        ratchet_path,
        "schema_version = 1\n"
        'tracking_issue = "#2058"\n\n'
        "[max_unevidenced]\n"
        '"control:ported" = 2\n',
    )
    rep_exact = check.check_migration_map(
        map_dir, tmp_path, include_routines=False
    )
    assert rep_exact.ok, rep_exact.errors

    _write_toml(
        map_dir / "controls_astero.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                namelist="astero_search_controls",
                mesa_name="ctrl_one",
                rust_target="crates/spyres-star/src/controls.rs::do_step",
                evidence="case:star/1.3M_ms_high_Z",
            ),
        ),
    )
    rep_zero_slack = check.check_migration_map(
        map_dir, tmp_path, include_routines=False
    )
    assert not rep_zero_slack.ok
    assert any(
        "below committed ceiling (2)" in e for e in rep_zero_slack.errors
    ), rep_zero_slack.errors


def test_real_unevidenced_ratchet_does_not_increase_vs_origin_main() -> None:
    """Committed unevidenced ratchet never increases relative to origin/main."""
    rel = f"benchmarks/{check.DEFAULT_UNEVIDENCED_RATCHET_NAME}"
    exists_proc = subprocess.run(
        ["git", "cat-file", "-e", f"origin/main:{rel}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if exists_proc.returncode != 0:
        base: check.UnevidencedRatchet | None = None
    else:
        proc = subprocess.run(
            ["git", "show", f"origin/main:{rel}"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.strip()
        base, base_errs = check.parse_unevidenced_ratchet_text(
            proc.stdout, origin=f"origin/main:{rel}"
        )
        assert not base_errs, base_errs
    current_path = REPO_ROOT / rel
    current, errs = check.load_unevidenced_ratchet(current_path)
    assert not errs, errs
    assert current is not None
    ratchet_errs = check.check_unevidenced_ratchet(base, current)
    if (
        base is not None
        and base.max_unevidenced.get("routine:partial") == 13
        and current.max_unevidenced.get("routine:partial") == 14
    ):
        # Single approved #2101 hidden-work exception for
        # star/job/run_star_support.f90::do_report_mass_not_fe56 (#2103 adds
        # its normal-path test so the ceiling returns to 13).
        ratchet_lines = current_path.read_text(encoding="utf-8").splitlines()
        rp_idx = next(
            (
                i
                for i, line in enumerate(ratchet_lines)
                if line.strip() == '"routine:partial" = 14'
            ),
            -1,
        )
        assert rp_idx > 0
        comment_line = ratchet_lines[rp_idx - 1]
        assert "#2101" in comment_line
        assert "do_report_mass_not_fe56" in comment_line
        routines_data = tomllib.loads(
            (REAL_MAP_DIR / "routines.toml").read_text(encoding="utf-8")
        )
        row = next(
            (
                r
                for r in routines_data.get("rows", [])
                if r.get("mesa_name")
                == "star/job/run_star_support.f90::do_report_mass_not_fe56"
            ),
            None,
        )
        assert row is not None
        assert row.get("status") == "partial"
        assert row.get("evidence") == ""
        issues = set(row.get("issues", []))
        assert {"#2101", "#2058"} <= issues
        allowed = (
            "unevidenced ceiling for 'routine:partial' increased from "
            "13 to 14; ceiling may only go down"
        )
        ratchet_errs = [e for e in ratchet_errs if e != allowed]
    if (
        base is not None
        and base.max_unevidenced.get("routine:ported") == 266
        and current.max_unevidenced.get("routine:ported") == 267
    ):
        # Single approved #2058 L-v020-callchain-coverage exception for
        # astero/private/extras_support.f90::get_all_el_info whose claimed test
        # returns early when SPYRES_ADIPLS_CAPTURES is unset.
        ratchet_lines = current_path.read_text(encoding="utf-8").splitlines()
        rp_idx = next(
            (
                i
                for i, line in enumerate(ratchet_lines)
                if line.strip() == '"routine:ported" = 267'
            ),
            -1,
        )
        assert rp_idx > 0
        comment_line = ratchet_lines[rp_idx - 1]
        assert "#2058" in comment_line
        assert "L-v020-callchain-coverage" in comment_line
        assert (
            "astero/private/extras_support.f90::get_all_el_info" in comment_line
        )
        routines_data = tomllib.loads(
            (REAL_MAP_DIR / "routines.toml").read_text(encoding="utf-8")
        )
        row = next(
            (
                r
                for r in routines_data.get("rows", [])
                if r.get("mesa_name")
                == "astero/private/extras_support.f90::get_all_el_info"
            ),
            None,
        )
        assert row is not None
        assert row.get("status") == "ported"
        assert row.get("evidence") == ""
        assert "#2058" in set(row.get("issues", []))
        allowed = (
            "unevidenced ceiling for 'routine:ported' increased from "
            "266 to 267; ceiling may only go down"
        )
        ratchet_errs = [e for e in ratchet_errs if e != allowed]
    assert ratchet_errs == []


def test_duplicate_row_reports_its_own_origin_for_target_and_evidence_errors(
    tmp_path: pathlib.Path,
) -> None:
    """Duplicate rows report target and evidence errors at their own origin."""
    _seed_rust_crate(tmp_path)
    map_dir = tmp_path / "map"
    _write_toml(
        map_dir / "controls_a.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                namelist="controls",
                mesa_name="mesh_delta_coeff",
                rust_target="crates/spyres-star/src/controls.rs::do_step",
                evidence="case:star/1.3M_ms_high_Z",
            ),
        ),
    )
    _write_toml(
        map_dir / "controls_b.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                namelist="controls",
                mesa_name="mesh_delta_coeff",
                rust_target="crates/spyres-star/src/controls.rs::no_such_sym",
                evidence="crates/spyres-star/src/controls.rs",
            ),
        ),
    )
    _write_toml(
        map_dir / "internal_writes_a.toml",
        "schema_version = 1\n\n"
        "[[internal_writes]]\n"
        'site_id = "evolve:relax_dt"\n'
        'namelist = "controls"\n'
        'mesa_name = "max_timestep"\n'
        'mesa_source = "star/private/evolve.f90:710"\n'
        'rust_target = "crates/spyres-star/src/controls.rs::do_step"\n'
        'status = "ported"\n'
        'trigger = "during initial timestep relaxation"\n'
        'evidence = "case:star/1.3M_ms_high_Z"\n'
        "issues = []\n",
    )
    _write_toml(
        map_dir / "internal_writes_b.toml",
        "schema_version = 1\n\n"
        "[[internal_writes]]\n"
        'site_id = "evolve:relax_dt"\n'
        'namelist = "controls"\n'
        'mesa_name = "max_timestep"\n'
        'mesa_source = "star/private/evolve.f90:710"\n'
        'rust_target = "crates/spyres-star/src/controls.rs::bad_iw_sym"\n'
        'status = "ported"\n'
        'trigger = "during initial timestep relaxation"\n'
        'evidence = "crates/spyres-star/src/controls.rs"\n'
        "issues = []\n",
    )
    report = check.check_migration_map(map_dir, tmp_path)
    assert not report.ok
    joined = "\n".join(report.errors)
    assert (
        "controls_b.toml#rows[0]: unresolved Rust symbol 'no_such_sym'"
        in joined
    )
    assert "controls_b.toml#rows[0]: evidence must be a case" in joined
    assert (
        "internal_writes_b.toml#internal_writes[0]: unresolved Rust symbol "
        "'bad_iw_sym'" in joined
    )
    assert (
        "internal_writes_b.toml#internal_writes[0]: evidence must be a case"
        in joined
    )


def test_schema_validates_fortran_type_on_controls_only() -> None:
    """Valid normalized ``fortran_type`` passes on controls and rejects bad."""
    base = {
        "kind": "control",
        "namelist": "controls",
        "mesa_name": "initial_mass",
        "mesa_source": "star/defaults/controls.defaults:36",
        "rust_target": "",
        "python_name": "",
        "status": "unimplemented",
        "transform": "",
        "evidence": "",
        "issues": ["#2024"],
    }
    for valid_ft in (
        "real",
        "real(dp)",
        "integer",
        "logical",
        "character",
        "character(len=strlen)",
        "real(dp), dimension(0:3,max_nl)",
        "character(len=64), dimension(max_rows,max_cols)",
    ):
        entry, errs = schema.parse_row_mapping(
            {**base, "fortran_type": valid_ft},
            origin="controls.toml#rows[0]",
        )
        assert entry is not None and entry.fortran_type == valid_ft
        assert errs == []

    bad_entry, bad_errs = schema.parse_row_mapping(
        {**base, "fortran_type": "real(dp)(0:3)"},
        origin="controls.toml#rows[0]",
    )
    assert bad_entry is None
    assert any("malformed fortran_type" in err for err in bad_errs)

    non_ctrl = {
        **base,
        "kind": "column",
        "namelist": "",
        "mesa_name": "history:model_number",
        "fortran_type": "integer",
    }
    nc_entry, nc_errs = schema.parse_row_mapping(
        non_ctrl, origin="columns.toml#rows[0]"
    )
    assert nc_entry is None
    assert any("only valid for kind 'control'" in err for err in nc_errs)


def test_evidence_test_token_existence_validation(
    tmp_path: pathlib.Path,
) -> None:
    """``spyres map check`` validates Rust and Python ``test:`` targets."""
    _seed_rust_crate(tmp_path)
    # 1. Rust src/ unit test, #[path] inline test, and nested integration test.
    src_dir = tmp_path / "crates" / "spyres-star" / "src" / "sub"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "runner.rs").write_text(
        '#[cfg(test)]\n#[path = "../unit_tests/inline/runner_t.rs"]\n'
        "mod tests;\n",
        encoding="utf-8",
    )
    inline_dir = (
        tmp_path / "crates" / "spyres-star" / "src" / "unit_tests" / "inline"
    )
    inline_dir.mkdir(parents=True, exist_ok=True)
    (inline_dir / "runner_t.rs").write_text(
        "#[test]\nfn inline_path_test() {}\n",
        encoding="utf-8",
    )
    (src_dir / "direct.rs").write_text(
        "#[cfg(test)]\nmod tests {\n    #[test]\n    fn direct_unit() {}\n}\n",
        encoding="utf-8",
    )
    nested_int = (
        tmp_path
        / "crates"
        / "spyres-star"
        / "tests"
        / "micro"
        / "micro_controls_161.rs"
    )
    nested_int.parent.mkdir(parents=True, exist_ok=True)
    nested_int.write_text(
        "#[test]\nfn nested_int_test() {}\n",
        encoding="utf-8",
    )
    # 2. Python class-method + parametrized test node.
    py_file = tmp_path / "tests" / "unit" / "test_sample.py"
    py_file.parent.mkdir(parents=True, exist_ok=True)
    py_file.write_text(
        "class TestSuite:\n    def test_case(self, x):\n        pass\n",
        encoding="utf-8",
    )

    good_map = tmp_path / "good_map"
    _write_toml(
        good_map / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                mesa_name="a_direct_unit",
                evidence="test:spyres-star::sub::direct::tests::direct_unit",
            ),
            _valid_row(
                mesa_name="b_inline_path",
                evidence="test:spyres-star::sub::runner::tests::inline_path_test",
            ),
            _valid_row(
                mesa_name="c_nested_full",
                evidence=(
                    "test:spyres-star::micro::micro_controls_161::"
                    "nested_int_test"
                ),
            ),
            _valid_row(
                mesa_name="d_underscore_stem",
                evidence="test:spyres_star::micro_controls_161::nested_int_test",
            ),
            _valid_row(
                mesa_name="e_python_param",
                evidence=(
                    "test:tests/unit/test_sample.py::TestSuite::test_case[p1]"
                ),
            ),
        ),
    )
    good_report = check.check_migration_map(
        good_map, tmp_path, include_routines=False
    )
    assert good_report.ok, good_report.errors

    # 3. Renamed / missing targets fail loudly with clear diagnostics.
    bad_map = tmp_path / "bad_map"
    _write_toml(
        bad_map / "controls.toml",
        _join_blocks(
            "schema_version = 1\n",
            _valid_row(
                mesa_name="bad_rust_fn",
                evidence="test:spyres-star::sub::direct::tests::renamed_unit",
            ),
            _valid_row(
                mesa_name="bad_rust_mod",
                evidence="test:spyres-star::wrong::mod::direct_unit",
            ),
            _valid_row(
                mesa_name="bad_crate",
                evidence="test:spyres-missing::foo::bar",
            ),
            _valid_row(
                mesa_name="bad_py_fn",
                evidence=(
                    "test:tests/unit/test_sample.py::TestSuite::no_such_fn"
                ),
            ),
            _valid_row(
                mesa_name="bad_py_file",
                evidence="test:tests/unit/no_such_file.py::test_x",
            ),
        ),
    )
    bad_report = check.check_migration_map(
        bad_map, tmp_path, include_routines=False
    )
    assert not bad_report.ok
    joined = "\n".join(bad_report.errors)
    assert (
        "renamed_unit" in joined
        and "not found under crates/spyres-star/" in joined
    )
    assert "direct_unit" in joined and "found: test:spyres-star::" in joined
    assert "crates/spyres-missing" in joined
    assert "no_such_fn" in joined
    assert "no_such_file.py" in joined
