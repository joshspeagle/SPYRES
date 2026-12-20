# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for split TOML registry fragments, partition rules, and merger CLI."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from typing import Any

import pytest

from spyres.testing.harness import case_manifest, gap_markers
from spyres.testing.inventory import (
    _toml_fragments,
    check_generated_outputs,
    merge_registries,
    port_manifest,
    routine_gate,
    routine_na,
    taxonomy_types,
)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_apply_proposal_mod() -> Any:
    script = (
        _REPO_ROOT / "scripts" / "dashboard" / "apply_routine_map_proposal.py"
    )
    spec = importlib.util.spec_from_file_location(
        "apply_routine_map_proposal", script
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _seed_empty_port_manifest_repo(root: pathlib.Path) -> pathlib.Path:
    frag_dir = root / "benchmarks" / "dashboard" / "port_manifest"
    frag_dir.mkdir(parents=True, exist_ok=True)
    meta = port_manifest.dump_port_manifest_metadata(
        1,
        port_manifest.EXPECTED_UPSTREAM_VERSION,
        port_manifest.EXPECTED_UPSTREAM_COMMIT,
        port_manifest.EXPECTED_ARCHIVE_MD5,
    )
    (frag_dir / "_metadata.toml").write_text(meta, encoding="utf-8")
    for stem in sorted(_toml_fragments.UPSTREAM_FRAGMENT_STEMS):
        (frag_dir / f"{stem}.toml").write_text(
            port_manifest.dump_port_manifest_entries((), stem),
            encoding="utf-8",
        )
    return frag_dir


def _seed_empty_taxonomy_repo(root: pathlib.Path) -> pathlib.Path:
    frag_dir = root / "benchmarks" / "dashboard" / "test_taxonomy"
    frag_dir.mkdir(parents=True, exist_ok=True)
    (frag_dir / "_metadata.toml").write_text(
        taxonomy_types.dump_test_taxonomy_metadata(1), encoding="utf-8"
    )
    for stem in sorted(_toml_fragments.VALID_FRAGMENT_STEMS):
        (frag_dir / f"{stem}.toml").write_text(
            taxonomy_types.dump_test_taxonomy_entries((), stem),
            encoding="utf-8",
        )
    return frag_dir


def test_live_registries_merge_byte_identical() -> None:
    """Live fragment registries validate and composites stay untracked."""
    rc = merge_registries.main(
        ["--repo-root", str(_REPO_ROOT), "--check", "--quiet"]
    )
    assert rc == 0
    if (_REPO_ROOT / ".git").exists():
        for name, spec in merge_registries.REGISTRY_SPECS.items():
            proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(_REPO_ROOT),
                    "ls-files",
                    "--error-unmatch",
                    spec.target_path.as_posix(),
                ],
                check=False,
                capture_output=True,
            )
            if spec.committed_composite:
                assert proc.returncode == 0, name
            else:
                assert proc.returncode != 0, name


def test_stale_monolith_ignored_when_fragments_exist(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fragments take precedence over stale local monoliths with zero logs."""
    caplog.set_level("DEBUG")
    pm_dir = _seed_empty_port_manifest_repo(tmp_path)
    pm_entry = port_manifest.PortManifestEntry(
        upstream_path="const/public/const_def.f90",
        module="const",
        upstream_lines=42,
        upstream_sha256="a" * 64,
        spyres_files=("crates/spyres-const/src/lib.rs",),
    )
    (pm_dir / "const.toml").write_text(
        port_manifest.dump_port_manifest_entries((pm_entry,), "const"),
        encoding="utf-8",
    )
    stale_pm_entry = pm_entry_without_files(pm_entry)
    stale_pm_path = tmp_path / "benchmarks" / "dashboard" / "port_manifest.toml"
    stale_pm_path.write_text(
        port_manifest.dump_port_manifest(
            port_manifest.PortManifest(
                schema_version=1,
                upstream_version=port_manifest.EXPECTED_UPSTREAM_VERSION,
                upstream_commit=port_manifest.EXPECTED_UPSTREAM_COMMIT,
                archive_md5=port_manifest.EXPECTED_ARCHIVE_MD5,
                entries=(stale_pm_entry,),
            )
        ),
        encoding="utf-8",
    )

    tax_dir = _seed_empty_taxonomy_repo(tmp_path)
    tax_rec = taxonomy_types.TestFileRecord(
        path="tests/unit/test_from_frag.py",
        language="python",
        module="const",
        kind="invariant",
    )
    (tax_dir / "const.toml").write_text(
        taxonomy_types.dump_test_taxonomy_entries((tax_rec,), "const"),
        encoding="utf-8",
    )
    stale_tax_rec = taxonomy_types.TestFileRecord(
        path="tests/unit/test_stale_monolith.py",
        language="python",
        module="const",
        kind="regression",
    )
    stale_tax_path = (
        tmp_path / "benchmarks" / "dashboard" / "test_taxonomy.toml"
    )
    stale_tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=1, entries=(stale_tax_rec,)
            )
        ),
        encoding="utf-8",
    )

    na_dir = tmp_path / "benchmarks" / "dashboard" / "port_status_na"
    na_dir.mkdir(parents=True, exist_ok=True)
    na_frag = routine_na.NotApplicable(
        upstream_path="const/public/const_def.f90",
        routine="do_const_init",
        category="fortran_init",
        reason="From fragment.",
    )
    (na_dir / "const.toml").write_text(
        routine_na.dump_na((na_frag,)), encoding="utf-8"
    )
    stale_na_path = tmp_path / routine_na.NA_RELPATH
    stale_na_path.write_text(
        routine_na.dump_na(
            (
                routine_na.NotApplicable(
                    upstream_path="eos/public/eos_def.f90",
                    routine="stale_only",
                    category="stub",
                    reason="Stale.",
                ),
            )
        ),
        encoding="utf-8",
    )

    allow_dir = tmp_path / "benchmarks" / "dashboard" / "routine_map_allowlist"
    allow_dir.mkdir(parents=True, exist_ok=True)
    allow_frag = routine_gate.Violation(
        "fn_item",
        "const/public/const_def.f90",
        "do_const_init",
        "crates/spyres-const/src/lib.rs::PI",
        "PI",
    )
    (allow_dir / "const.toml").write_text(
        routine_gate.render_allowlist_fragment((allow_frag,), "const"),
        encoding="utf-8",
    )
    stale_allow_path = tmp_path / routine_gate.ALLOWLIST_RELPATH
    stale_allow_path.write_text(
        routine_gate.render_allowlist(
            [
                routine_gate.Violation(
                    "routine_key",
                    "eos/public/eos_def.f90",
                    "stale_key",
                    "crates/spyres-eos/src/lib.rs::x",
                    "stale_key",
                )
            ]
        ),
        encoding="utf-8",
    )

    pm_loaded = port_manifest.load_port_manifest(stale_pm_path)
    assert [e.upstream_path for e in pm_loaded.entries] == [
        "const/public/const_def.f90"
    ]
    assert pm_loaded.entries[0].spyres_files == (
        "crates/spyres-const/src/lib.rs",
    )

    tax_loaded = taxonomy_types.load_test_taxonomy(stale_tax_path)
    assert [r.path for r in tax_loaded.entries] == [
        "tests/unit/test_from_frag.py"
    ]

    na_loaded = routine_na.load_na(stale_na_path)
    assert na_loaded == [na_frag]

    counts, allow_loaded = routine_gate.load_allowlist(stale_allow_path)
    assert counts == {"routine_key": 0, "fn_item": 1}
    assert allow_loaded == [allow_frag]

    assert not caplog.records
    for name in (
        "port_manifest",
        "test_taxonomy",
        "port_status_na",
        "routine_map_allowlist",
    ):
        assert (
            merge_registries.merge_registry(
                name, tmp_path, check=True, quiet=True
            )
            == 0
        )


def pm_entry_without_files(
    entry: port_manifest.PortManifestEntry,
) -> port_manifest.PortManifestEntry:
    return port_manifest.PortManifestEntry(
        upstream_path=entry.upstream_path,
        module=entry.module,
        upstream_lines=entry.upstream_lines,
        upstream_sha256=entry.upstream_sha256,
    )


def test_star_upstream_subarea_partition_counts() -> None:
    """All 173 upstream star files partition into disjoint expected counts."""
    manifest = port_manifest.load_port_manifest(
        _REPO_ROOT / "benchmarks" / "dashboard" / "port_manifest.toml"
    )
    counts: dict[str, int] = {s: 0 for s in _toml_fragments.STAR_SUBAREA_STEMS}
    for entry in manifest.entries:
        if entry.module == "star":
            stem = _toml_fragments.upstream_fragment_stem(
                entry.upstream_path, entry.module
            )
            counts[stem] += 1
    assert counts == {
        "star": 68,
        "star__solver": 25,
        "star__init": 19,
        "star__step": 26,
        "star__io": 15,
        "star__rsp": 20,
    }


def test_fragment_wrong_star_subarea_rejected(tmp_path: pathlib.Path) -> None:
    """Placing an entry in the wrong star__* fragment fails loudly."""
    frag_dir = _seed_empty_port_manifest_repo(tmp_path)
    io_entry = port_manifest.PortManifestEntry(
        upstream_path="star/private/history.f90",
        module="star",
        upstream_lines=100,
        upstream_sha256="a" * 64,
    )
    (frag_dir / "star__solver.toml").write_text(
        port_manifest.dump_port_manifest_entries((io_entry,), "star__solver"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"star__io\.toml"):
        _toml_fragments.collect_and_validate_fragments(
            merge_registries.PORT_MANIFEST_SPEC, tmp_path
        )


def test_fragment_duplicate_key_across_files_rejected(
    tmp_path: pathlib.Path,
) -> None:
    """Declaring the same key in two fragment files raises ValueError."""
    frag_dir = _seed_empty_taxonomy_repo(tmp_path)
    rec = taxonomy_types.TestFileRecord(
        path="tests/test_example.py",
        language="python",
        module="const",
        kind="invariant",
    )
    (frag_dir / "const.toml").write_text(
        taxonomy_types.dump_test_taxonomy_entries((rec,), "const"),
        encoding="utf-8",
    )
    (frag_dir / "eos.toml").write_text(
        taxonomy_types.dump_test_taxonomy_entries(
            (
                taxonomy_types.TestFileRecord(
                    path="tests/test_example.py",
                    language="python",
                    module="eos",
                    kind="invariant",
                ),
            ),
            "eos",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate key"):
        _toml_fragments.collect_and_validate_fragments(
            merge_registries.TEST_TAXONOMY_SPEC, tmp_path
        )


def test_unknown_fragment_filename_rejected(tmp_path: pathlib.Path) -> None:
    """Unexpected TOML filenames inside a fragment directory fail loudly."""
    frag_dir = _seed_empty_port_manifest_repo(tmp_path)
    (frag_dir / "bogus.toml").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fragment stem"):
        _toml_fragments.collect_and_validate_fragments(
            merge_registries.PORT_MANIFEST_SPEC, tmp_path
        )


def test_allowlist_fragment_forbids_counts_table(
    tmp_path: pathlib.Path,
) -> None:
    """Allow-list fragments reject derived [counts] tables."""
    frag_dir = tmp_path / "benchmarks" / "dashboard" / "routine_map_allowlist"
    frag_dir.mkdir(parents=True, exist_ok=True)
    (frag_dir / "const.toml").write_text(
        "[counts]\nfn_item = 0\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="counts"):
        _toml_fragments.collect_and_validate_fragments(
            merge_registries.ROUTINE_MAP_ALLOWLIST_SPEC, tmp_path
        )


def test_unregistered_star_test_dir_rejected(tmp_path: pathlib.Path) -> None:
    """New crates/spyres-star/tests/<dir>/.rs dirs must be registered."""
    _seed_empty_taxonomy_repo(tmp_path)
    rogue = (
        tmp_path / "crates" / "spyres-star" / "tests" / "brand_new_dir" / "a.rs"
    )
    rogue.parent.mkdir(parents=True, exist_ok=True)
    rogue.write_text("#[test]\nfn t() {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unregistered"):
        _toml_fragments.collect_and_validate_fragments(
            merge_registries.TEST_TAXONOMY_SPEC, tmp_path
        )


def test_python_test_gap_missing_taxonomy_rejected(
    tmp_path: pathlib.Path,
) -> None:
    """Python test gaps absent from test_taxonomy fail known_gaps check."""
    _seed_empty_taxonomy_repo(tmp_path)
    kg_dir = tmp_path / "benchmarks" / "history_harness" / "known_gaps"
    kg_dir.mkdir(parents=True, exist_ok=True)
    tg = gap_markers.DeclaredTestGap(
        kind="python_xfail",
        file="tests/test_missing_from_taxonomy.py",
        test_name="test_foo",
        issue="#295",
        crate=None,
        role="physics_gap",
        expect_fail_when_run=True,
        reason="Unregistered test gap check.",
    )
    (kg_dir / "star.toml").write_text(
        merge_registries.dump_known_gaps((tg,)), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing from test_taxonomy"):
        _toml_fragments.collect_and_validate_fragments(
            merge_registries.KNOWN_GAPS_SPEC, tmp_path
        )


def test_apply_routine_map_proposal_updates_fragment_and_merges(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """apply_routine_map_proposal patches star__solver fragment and merges."""
    monkeypatch.chdir(tmp_path)
    mod = _load_apply_proposal_mod()
    frag_dir = _seed_empty_port_manifest_repo(tmp_path)
    entry = port_manifest.PortManifestEntry(
        upstream_path="star/private/star_solver.f90",
        module="star",
        upstream_lines=120,
        upstream_sha256="b" * 64,
    )
    (frag_dir / "star__solver.toml").write_text(
        port_manifest.dump_port_manifest_entries((entry,), "star__solver"),
        encoding="utf-8",
    )

    proposal_path = tmp_path / "proposal.toml"
    proposal_path.write_text(
        "\n".join(
            [
                "[[files]]",
                'upstream_path = "star/private/star_solver.f90"',
                'spyres_files = ["crates/spyres-star/src/solver/mod.rs"]',
                'notes = "Mapped solver routine."',
                "[files.routine_map]",
                'solve_star = "crates/spyres-star/src/solver/mod.rs::solve"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    rec_path = tmp_path / "record.toml"
    rec_path.write_text("files = []\n", encoding="utf-8")

    rc = mod.main(
        [
            "--proposal",
            str(proposal_path),
            "--record",
            "record.toml",
            "--manifest",
            str(tmp_path / "benchmarks" / "dashboard" / "port_manifest.toml"),
        ]
    )
    assert rc == 0
    frag_entries = port_manifest.parse_port_manifest_entries_text(
        (frag_dir / "star__solver.toml").read_text(encoding="utf-8")
    )
    assert frag_entries[0].routine_map == (
        ("solve_star", "crates/spyres-star/src/solver/mod.rs::solve"),
    )
    assert '  "star/private/star_solver.f90",' in rec_path.read_text(
        encoding="utf-8"
    )
    assert (
        merge_registries.merge_registry(
            "port_manifest", tmp_path, check=True, quiet=True
        )
        == 0
    )
    assert not (
        tmp_path / "benchmarks" / "dashboard" / "port_manifest.toml"
    ).exists()


def test_routine_gate_write_allowlist_deletes_emptied_fragment(
    tmp_path: pathlib.Path,
) -> None:
    """Shrinking allow-list removes emptied fragment and updates counts."""
    v1 = routine_gate.Violation(
        "fn_item",
        "const/public/const_def.f90",
        "do_const_init",
        "crates/spyres-const/src/lib.rs::PI",
        "PI",
    )
    v2 = routine_gate.Violation(
        "fn_item",
        "star/private/rsp_def.f90",
        "init_free",
        "crates/spyres-star/src/rsp/def.rs::RspState",
        "RspState",
    )
    merge_registries.write_and_merge_allowlist(tmp_path, [v1, v2])
    allow_dir = tmp_path / "benchmarks" / "dashboard" / "routine_map_allowlist"
    assert (allow_dir / "const.toml").is_file()
    assert (allow_dir / "star__rsp.toml").is_file()

    merge_registries.write_and_merge_allowlist(tmp_path, [v2])
    assert not (allow_dir / "const.toml").exists()
    assert (allow_dir / "star__rsp.toml").is_file()
    allowlist_path = (
        tmp_path / "benchmarks" / "dashboard" / "routine_map_allowlist.toml"
    )
    assert not allowlist_path.exists()
    counts, loaded = routine_gate.load_allowlist(allowlist_path)
    assert counts == {"routine_key": 0, "fn_item": 1}
    assert loaded == [v2]
    assert (
        merge_registries.merge_registry(
            "routine_map_allowlist", tmp_path, check=False, quiet=True
        )
        == 0
    )
    merged = tomllib.loads(allowlist_path.read_text(encoding="utf-8"))
    assert merged["counts"] == {"routine_key": 0, "fn_item": 1}
    assert (
        merge_registries.merge_registry(
            "routine_map_allowlist", tmp_path, check=True, quiet=True
        )
        == 0
    )


def test_check_generated_outputs_cycle(tmp_path: pathlib.Path) -> None:
    """check_generated_outputs handles write, check, drift, and stale files."""
    target = tmp_path / "out" / "sample.txt"
    stale = tmp_path / "out" / "obsolete.txt"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("stale", encoding="utf-8")

    outputs: dict[pathlib.Path, str] = {target: "hello\n"}
    assert (
        check_generated_outputs(
            outputs,
            repo_root=tmp_path,
            check=True,
            stale_paths=(stale,),
            quiet=True,
        )
        == 1
    )
    assert (
        check_generated_outputs(
            outputs,
            repo_root=tmp_path,
            check=False,
            stale_paths=(stale,),
            quiet=True,
        )
        == 0
    )
    assert not stale.exists()
    assert (
        check_generated_outputs(
            outputs, repo_root=tmp_path, check=True, quiet=True
        )
        == 0
    )
    target.write_text("drifted\n", encoding="utf-8")
    assert (
        check_generated_outputs(
            outputs, repo_root=tmp_path, check=True, quiet=True
        )
        == 1
    )


def test_star_unit_test_and_case_gap_routing() -> None:
    """Spot-check star unit_tests overrides and case gap routing."""
    assert (
        _toml_fragments.star_path_subarea(
            "crates/spyres-star/src/unit_tests/core_hydro_evolve.rs"
        )
        == "star__solver"
    )
    assert (
        _toml_fragments.star_path_subarea(
            "crates/spyres-star/src/unit_tests/inlist_inventory.rs"
        )
        == "star"
    )
    assert (
        _toml_fragments.star_path_subarea(
            "crates/spyres-star/src/unit_tests/rsp_step_tests.rs"
        )
        == "star__rsp"
    )
    assert (
        _toml_fragments.star_path_subarea("crates/spyres-star/src/rsp/rsp2.rs")
        == "star__rsp"
    )
    gap = case_manifest.KnownGapSpec(
        suite="binary",
        case="algol",
        issue="#160",
        reason="Test case gap.",
        gap_kind="diverged",
    )
    entries: Sequence[merge_registries.KnownGapEntry] = (gap,)
    rendered = merge_registries.dump_known_gaps(entries)
    assert 'suite = "binary"' in rendered
    assert 'gap_kind = "diverged"' in rendered


def test_port_status_na_fragments_and_allowlist_shrink() -> None:
    """N/A fragments include const/plotting/star_data; allowlist clears."""
    na_dir = _REPO_ROOT / "benchmarks" / "dashboard" / "port_status_na"
    for stem in ("const", "plotting", "star_data"):
        assert (na_dir / f"{stem}.toml").is_file()
    allow_const = (
        _REPO_ROOT
        / "benchmarks"
        / "dashboard"
        / "routine_map_allowlist"
        / "const.toml"
    )
    assert not allow_const.exists()
    assert (
        merge_registries.merge_registry(
            "port_status_na", _REPO_ROOT, check=True, quiet=True
        )
        == 0
    )


def test_incomplete_fragment_dir_raises_despite_stale_monolith(
    tmp_path: pathlib.Path,
) -> None:
    """Missing `_metadata.toml` fails loudly rather than falling back."""
    pm_dir = _seed_empty_port_manifest_repo(tmp_path)
    (pm_dir / "_metadata.toml").unlink()
    pm_entry = port_manifest.PortManifestEntry(
        upstream_path="const/public/const_def.f90",
        module="const",
        upstream_lines=42,
        upstream_sha256="a" * 64,
    )
    stale_pm = tmp_path / "benchmarks" / "dashboard" / "port_manifest.toml"
    stale_pm.write_text(
        port_manifest.dump_port_manifest(
            port_manifest.PortManifest(
                schema_version=1,
                upstream_version=port_manifest.EXPECTED_UPSTREAM_VERSION,
                upstream_commit=port_manifest.EXPECTED_UPSTREAM_COMMIT,
                archive_md5=port_manifest.EXPECTED_ARCHIVE_MD5,
                entries=(pm_entry,),
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match=r"_metadata\.toml"):
        _toml_fragments.resolve_fragment_dir(
            stale_pm, "port_manifest.toml", require_metadata=True
        )
    with pytest.raises(FileNotFoundError, match=r"_metadata\.toml"):
        port_manifest.has_port_manifest(stale_pm)
    with pytest.raises(FileNotFoundError, match=r"_metadata\.toml"):
        port_manifest.load_port_manifest(stale_pm)

    tax_dir = _seed_empty_taxonomy_repo(tmp_path)
    (tax_dir / "_metadata.toml").unlink()
    stale_tax = tmp_path / "benchmarks" / "dashboard" / "test_taxonomy.toml"
    stale_tax.write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=1,
                entries=(
                    taxonomy_types.TestFileRecord(
                        path="tests/unit/test_stale_monolith.py",
                        language="python",
                        module="const",
                        kind="invariant",
                    ),
                ),
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match=r"_metadata\.toml"):
        _toml_fragments.resolve_fragment_dir(
            stale_tax, "test_taxonomy.toml", require_metadata=True
        )
    with pytest.raises(FileNotFoundError, match=r"_metadata\.toml"):
        taxonomy_types.has_test_taxonomy(stale_tax)
    with pytest.raises(FileNotFoundError, match=r"_metadata\.toml"):
        taxonomy_types.load_test_taxonomy(stale_tax)


def test_audit_scripts_output_dir_writes_staged_renders(
    tmp_path: pathlib.Path,
) -> None:
    """`--output-dir` renders all 6 audit ledgers outside `notes/audit/`."""
    out_dir = tmp_path / "audit-renders"
    for script_rel in (
        "scripts/dashboard/build_routine_table.py",
        "scripts/dashboard/build_python_inventory.py",
    ):
        script = _REPO_ROOT / script_rel
        spec = importlib.util.spec_from_file_location(script.stem, script)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        assert (
            mod.main(
                ["--repo-root", str(_REPO_ROOT), "--output-dir", str(out_dir)]
            )
            == 0
        )
        assert (
            mod.main(
                [
                    "--repo-root",
                    str(_REPO_ROOT),
                    "--output-dir",
                    str(out_dir),
                    "--check",
                ]
            )
            == 0
        )
    expected = {
        "routine_table.md",
        "routine_table.json",
        "oracle_provenance.md",
        "oracle_provenance.json",
        "python_inventory.md",
        "python_inventory.json",
    }
    assert expected <= {p.name for p in out_dir.iterdir()}


def _backdate_tree(
    frag_dir: pathlib.Path,
) -> tuple[dict[pathlib.Path, bytes], int]:
    """Snapshot bytes and set a fixed past mtime on all TOML fragments."""
    old_ns = 1_700_000_000_000_000_000
    snapshots: dict[pathlib.Path, bytes] = {}
    for path in sorted(frag_dir.glob("*.toml")):
        snapshots[path] = path.read_bytes()
        os.utime(path, ns=(old_ns, old_ns))
    return snapshots, old_ns


def _assert_untouched(
    snapshots: dict[pathlib.Path, bytes],
    old_ns: int,
    *,
    modified: set[pathlib.Path],
) -> None:
    """Assert non-modified fragments kept exact bytes and mtime."""
    for path, orig_bytes in sorted(snapshots.items()):
        if path in modified:
            continue
        assert path.read_bytes() == orig_bytes, path.name
        assert path.stat().st_mtime_ns == old_ns, path.name


def test_split_preserves_untouched_port_manifest_fragments(
    tmp_path: pathlib.Path,
) -> None:
    """--split keeps formatted port_manifest fragments untouched."""
    frag_dir = _seed_empty_port_manifest_repo(tmp_path)
    const_a = port_manifest.PortManifestEntry(
        upstream_path="const/public/const_def.f90",
        module="const",
        upstream_lines=42,
        upstream_sha256="a" * 64,
        spyres_files=("crates/spyres-const/src/lib.rs",),
        routine_map=(("a_fn", "x::a"), ("b_fn", "x::b")),
        notes="Keep me.",
    )
    const_b = port_manifest.PortManifestEntry(
        upstream_path="const/public/const_lib.f90",
        module="const",
        upstream_lines=10,
        upstream_sha256="b" * 64,
    )
    eos_old = port_manifest.PortManifestEntry(
        upstream_path="eos/public/eos_def.f90",
        module="eos",
        upstream_lines=20,
        upstream_sha256="c" * 64,
        notes="Before edit.",
    )
    eos_new = port_manifest.PortManifestEntry(
        upstream_path="eos/public/eos_def.f90",
        module="eos",
        upstream_lines=20,
        upstream_sha256="c" * 64,
        notes="After edit.",
    )
    meta_path = frag_dir / "_metadata.toml"
    meta_path.write_text(
        "# Custom metadata comment.\n" + meta_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    const_path = frag_dir / "const.toml"
    const_path.write_text(
        "\n".join(
            [
                "# Custom const header.",
                "",
                "[[files]]",
                'upstream_path = "const/public/const_lib.f90"',
                'module = "const"',
                "upstream_lines = 10",
                f'upstream_sha256 = "{"b" * 64}"',
                "routine_map_partial = []",
                "",
                "[[files]]",
                f'upstream_sha256 = "{"a" * 64}"',
                'notes = "Keep me."',
                'upstream_path = "const/public/const_def.f90"',
                'module = "const"',
                "upstream_lines = 42",
                'spyres_files = ["crates/spyres-const/src/lib.rs"]',
                "[files.routine_map]",
                'b_fn = "x::b"',
                'a_fn = "x::a"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    eos_path = frag_dir / "eos.toml"
    eos_path.write_text(
        port_manifest.dump_port_manifest_entries((eos_old,), "eos"),
        encoding="utf-8",
    )
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--write",
                "--only",
                "port_manifest",
                "--quiet",
            ]
        )
        == 0
    )
    monolith = tmp_path / "benchmarks" / "dashboard" / "port_manifest.toml"
    monolith.write_text(
        port_manifest.dump_port_manifest(
            port_manifest.PortManifest(
                schema_version=1,
                upstream_version=port_manifest.EXPECTED_UPSTREAM_VERSION,
                upstream_commit=port_manifest.EXPECTED_UPSTREAM_COMMIT,
                archive_md5=port_manifest.EXPECTED_ARCHIVE_MD5,
                entries=(const_a, const_b, eos_new),
            )
        ),
        encoding="utf-8",
    )

    snapshots, old_ns = _backdate_tree(frag_dir)
    rc = merge_registries.main(
        [
            "--repo-root",
            str(tmp_path),
            "--split",
            "--only",
            "port_manifest",
            "--quiet",
        ]
    )
    assert rc == 0
    _assert_untouched(snapshots, old_ns, modified={eos_path})
    assert "After edit." in eos_path.read_text(encoding="utf-8")

    # Strict byte check remains active when check=True.
    meta = merge_registries.ManifestMetadata(
        schema_version=1,
        upstream_version=port_manifest.EXPECTED_UPSTREAM_VERSION,
        upstream_commit=port_manifest.EXPECTED_UPSTREAM_COMMIT,
        archive_md5=port_manifest.EXPECTED_ARCHIVE_MD5,
    )
    assert (
        _toml_fragments.split_registry(
            merge_registries.PORT_MANIFEST_SPEC,
            tmp_path,
            (const_a, const_b, eos_new),
            meta,
            check=True,
            quiet=True,
        )
        == 1
    )


def test_split_preserves_untouched_test_taxonomy_and_catches_changes(
    tmp_path: pathlib.Path,
) -> None:
    """--split ignores unsorted taxonomy routines but rewrites real edits."""
    frag_dir = _seed_empty_taxonomy_repo(tmp_path)
    meta_path = frag_dir / "_metadata.toml"
    meta_path.write_text(
        "# Custom taxonomy comment.\n" + meta_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    const_path = frag_dir / "const.toml"
    const_path.write_text(
        "\n".join(
            [
                "# Keep custom comment.",
                "",
                "[[tests]]",
                'path = "tests/unit/test_const_oracle.py"',
                'language = "python"',
                'module = "const"',
                'kind = "oracle"',
                'routines = ["z_fn", "a_fn"]',
                "",
                "[[tests.oracles]]",
                'reference = "benchmarks/fortran_mesa/const/ref.tsv"',
                'precision = "exact"',
                'routines = ["const/a::z", "const/a::a"]',
                "",
            ]
        ),
        encoding="utf-8",
    )
    eos_rec = taxonomy_types.TestFileRecord(
        path="tests/unit/test_eos.py",
        language="python",
        module="eos",
        kind="invariant",
    )
    eos_path = frag_dir / "eos.toml"
    eos_path.write_text(
        taxonomy_types.dump_test_taxonomy_entries((eos_rec,), "eos"),
        encoding="utf-8",
    )
    const_rec = taxonomy_types.TestFileRecord(
        path="tests/unit/test_const_oracle.py",
        language="python",
        module="const",
        kind="oracle",
        routines=("a_fn", "z_fn"),
        oracles=(
            taxonomy_types.load_test_taxonomy_entries(const_path)[0].oracles[0],
        ),
    )
    eos_updated = taxonomy_types.TestFileRecord(
        path="tests/unit/test_eos.py",
        language="python",
        module="eos",
        kind="regression",
    )
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--write",
                "--only",
                "test_taxonomy",
                "--quiet",
            ]
        )
        == 0
    )
    monolith = tmp_path / "benchmarks" / "dashboard" / "test_taxonomy.toml"
    monolith.write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=1, entries=(const_rec, eos_updated)
            )
        ),
        encoding="utf-8",
    )

    snapshots, old_ns = _backdate_tree(frag_dir)
    rc = merge_registries.main(
        [
            "--repo-root",
            str(tmp_path),
            "--split",
            "--only",
            "test_taxonomy",
            "--quiet",
        ]
    )
    assert rc == 0
    _assert_untouched(snapshots, old_ns, modified={eos_path})
    assert 'kind = "regression"' in eos_path.read_text(encoding="utf-8")

    # Duplicate key in const.toml triggers drift refusal, then force rewrite.
    const_path.write_text(
        const_path.read_text(encoding="utf-8")
        + "\n".join(
            [
                "",
                "[[tests]]",
                'path = "tests/unit/test_const_oracle.py"',
                'language = "python"',
                'module = "const"',
                'kind = "invariant"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    monolith.write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=2, entries=(const_rec, eos_updated)
            )
        ),
        encoding="utf-8",
    )
    snapshots2, old_ns2 = _backdate_tree(frag_dir)
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--split",
                "--only",
                "test_taxonomy",
                "--quiet",
            ]
        )
        == 1
    )
    _assert_untouched(snapshots2, old_ns2, modified=set())
    rc2 = merge_registries.main(
        [
            "--repo-root",
            str(tmp_path),
            "--split",
            "--force-from-monolith",
            "--only",
            "test_taxonomy",
            "--quiet",
        ]
    )
    assert rc2 == 0
    _assert_untouched(snapshots2, old_ns2, modified={meta_path, const_path})
    assert "schema_version = 2" in meta_path.read_text(encoding="utf-8")
    assert len(taxonomy_types.load_test_taxonomy_entries(const_path)) == 1


def test_split_preserves_allowlist_known_gaps_and_na_fragments(
    tmp_path: pathlib.Path,
) -> None:
    """--split keeps untouched allowlist, known_gaps, and N/A fragments."""
    # routine_map_allowlist
    allow_dir = tmp_path / "benchmarks" / "dashboard" / "routine_map_allowlist"
    allow_dir.mkdir(parents=True)
    v_const = routine_gate.Violation(
        "fn_item", "const/public/const_def.f90", "init", "x::PI", "PI"
    )
    v_eos_old = routine_gate.Violation(
        "fn_item", "eos/public/eos_def.f90", "init", "y::OLD", "OLD"
    )
    v_eos_new = routine_gate.Violation(
        "fn_item", "eos/public/eos_def.f90", "init", "y::NEW", "NEW"
    )
    (allow_dir / "const.toml").write_text(
        "# Custom allowlist note.\n\n"
        + routine_gate.render_allowlist_fragment((v_const,), "const"),
        encoding="utf-8",
    )
    (allow_dir / "eos.toml").write_text(
        routine_gate.render_allowlist_fragment((v_eos_old,), "eos"),
        encoding="utf-8",
    )
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--write",
                "--only",
                "routine_map_allowlist",
                "--quiet",
            ]
        )
        == 0
    )
    allow_mono = tmp_path / routine_gate.ALLOWLIST_RELPATH
    allow_mono.write_text(
        routine_gate.render_allowlist([v_const, v_eos_new]), encoding="utf-8"
    )
    allow_snaps, allow_ns = _backdate_tree(allow_dir)
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--split",
                "--only",
                "routine_map_allowlist",
                "--quiet",
            ]
        )
        == 0
    )
    _assert_untouched(allow_snaps, allow_ns, modified={allow_dir / "eos.toml"})
    assert "y::NEW" in (allow_dir / "eos.toml").read_text(encoding="utf-8")

    # Invalid extra [counts] table triggers drift refusal, then force rewrite.
    (allow_dir / "const.toml").write_text(
        "[counts]\nfn_item = 1\n", encoding="utf-8"
    )
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--split",
                "--only",
                "routine_map_allowlist",
                "--quiet",
            ]
        )
        == 1
    )
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--split",
                "--force-from-monolith",
                "--only",
                "routine_map_allowlist",
                "--quiet",
            ]
        )
        == 0
    )
    assert "[counts]" not in (allow_dir / "const.toml").read_text(
        encoding="utf-8"
    )

    # known_gaps
    _seed_empty_taxonomy_repo(tmp_path)
    kg_dir = tmp_path / "benchmarks" / "history_harness" / "known_gaps"
    kg_dir.mkdir(parents=True)
    gap_star_a = case_manifest.KnownGapSpec(
        suite="star", case="alpha", issue="#160", reason="Alpha."
    )
    gap_star_b = case_manifest.KnownGapSpec(
        suite="star", case="beta", issue="#160", reason="Beta."
    )
    gap_bin_old = case_manifest.KnownGapSpec(
        suite="binary", case="algol", issue="#160", reason="Old."
    )
    gap_bin_new = case_manifest.KnownGapSpec(
        suite="binary", case="algol", issue="#160", reason="New."
    )
    # Write star.toml explicitly in reverse entry order.
    star_lines = [
        "# Custom gap comment.",
        "",
        *merge_registries.render_known_gap_lines(gap_star_b),
        *merge_registries.render_known_gap_lines(gap_star_a),
    ]
    (kg_dir / "star.toml").write_text("\n".join(star_lines), encoding="utf-8")
    (kg_dir / "binary.toml").write_text(
        merge_registries.dump_known_gaps((gap_bin_old,)), encoding="utf-8"
    )
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--write",
                "--only",
                "known_gaps",
                "--quiet",
            ]
        )
        == 0
    )
    kg_mono = tmp_path / "benchmarks" / "history_harness" / "known_gaps.toml"
    kg_mono.write_text(
        merge_registries.dump_known_gaps((gap_star_a, gap_star_b, gap_bin_new)),
        encoding="utf-8",
    )
    kg_snaps, kg_ns = _backdate_tree(kg_dir)
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--split",
                "--only",
                "known_gaps",
                "--quiet",
            ]
        )
        == 0
    )
    _assert_untouched(kg_snaps, kg_ns, modified={kg_dir / "binary.toml"})
    assert "New." in (kg_dir / "binary.toml").read_text(encoding="utf-8")

    # port_status_na
    na_dir = tmp_path / "benchmarks" / "dashboard" / "port_status_na"
    na_dir.mkdir(parents=True)
    na_const_a = routine_na.NotApplicable(
        upstream_path="const/public/const_def.f90",
        routine="a_sub",
        category="stub",
        reason="Stub A.",
    )
    na_const_b = routine_na.NotApplicable(
        upstream_path="const/public/const_def.f90",
        routine="b_sub",
        category="stub",
        reason="Stub B.",
    )
    na_eos_old = routine_na.NotApplicable(
        upstream_path="eos/public/eos_def.f90",
        routine="old_sub",
        category="stub",
        reason="Old.",
    )
    na_eos_new = routine_na.NotApplicable(
        upstream_path="eos/public/eos_def.f90",
        routine="old_sub",
        category="stub",
        reason="Updated.",
    )
    na_const_lines = [
        "# Custom N/A note.",
        "",
        *routine_na.render_na_lines(na_const_b),
        *routine_na.render_na_lines(na_const_a),
    ]
    (na_dir / "const.toml").write_text(
        "\n".join(na_const_lines), encoding="utf-8"
    )
    (na_dir / "eos.toml").write_text(
        routine_na.dump_na((na_eos_old,)), encoding="utf-8"
    )
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--write",
                "--only",
                "port_status_na",
                "--quiet",
            ]
        )
        == 0
    )
    na_mono = tmp_path / routine_na.NA_RELPATH
    na_mono.write_text(
        routine_na.dump_na((na_const_a, na_const_b, na_eos_new)),
        encoding="utf-8",
    )
    na_snaps, na_ns = _backdate_tree(na_dir)
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--split",
                "--only",
                "port_status_na",
                "--quiet",
            ]
        )
        == 0
    )
    _assert_untouched(na_snaps, na_ns, modified={na_dir / "eos.toml"})
    assert "Updated." in (na_dir / "eos.toml").read_text(encoding="utf-8")

    # Corrupt TOML syntax triggers drift refusal, then force rewrite cleanly.
    (na_dir / "const.toml").write_text("[[na]\nbroken", encoding="utf-8")
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--split",
                "--only",
                "port_status_na",
                "--quiet",
            ]
        )
        == 1
    )
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--split",
                "--force-from-monolith",
                "--only",
                "port_status_na",
                "--quiet",
            ]
        )
        == 0
    )
    assert len(routine_na.load_na(na_dir / "const.toml")) == 2


def test_split_live_write_then_split_leaves_all_fragments_untouched(
    tmp_path: pathlib.Path,
) -> None:
    """--write followed by --split leaves all live fragments untouched."""
    all_snapshots: dict[pathlib.Path, bytes] = {}
    old_ns = 1_700_000_000_000_000_000
    for name in merge_registries.REGISTRY_ORDER:
        spec = merge_registries.REGISTRY_SPECS[name]
        src_dir = _REPO_ROOT / spec.fragment_dir
        dst_dir = tmp_path / spec.fragment_dir
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_dir, dst_dir)
    assert (
        merge_registries.main(
            ["--repo-root", str(tmp_path), "--write", "--quiet"]
        )
        == 0
    )
    for name in merge_registries.REGISTRY_ORDER:
        spec = merge_registries.REGISTRY_SPECS[name]
        snaps, old_ns = _backdate_tree(tmp_path / spec.fragment_dir)
        all_snapshots.update(snaps)
    assert (
        merge_registries.main(
            ["--repo-root", str(tmp_path), "--split", "--quiet"]
        )
        == 0
    )
    _assert_untouched(all_snapshots, old_ns, modified=set())
    for name in merge_registries.REGISTRY_ORDER:
        spec = merge_registries.REGISTRY_SPECS[name]
        assert sorted((tmp_path / spec.fragment_dir).glob("*.toml")) == sorted(
            p for p in all_snapshots if p.parent == tmp_path / spec.fragment_dir
        )


def test_split_refuses_stale_monolith_after_fragment_edit(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--split refuses to revert gyre.toml edited after --write."""
    frag_dir = _seed_empty_port_manifest_repo(tmp_path)
    gyre_old = port_manifest.PortManifestEntry(
        upstream_path="gyre/src/gyre_core.f90",
        module="gyre",
        upstream_lines=10,
        upstream_sha256="d" * 64,
        notes="Before fragment edit.",
    )
    gyre_new = port_manifest.PortManifestEntry(
        upstream_path="gyre/src/gyre_core.f90",
        module="gyre",
        upstream_lines=10,
        upstream_sha256="d" * 64,
        notes="From fragment edit.",
    )
    gyre_path = frag_dir / "gyre.toml"
    gyre_path.write_text(
        port_manifest.dump_port_manifest_entries((gyre_old,), "gyre"),
        encoding="utf-8",
    )
    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--write",
                "--only",
                "port_manifest",
                "--quiet",
            ]
        )
        == 0
    )
    gyre_path.write_text(
        port_manifest.dump_port_manifest_entries((gyre_new,), "gyre"),
        encoding="utf-8",
    )
    snapshots, old_ns = _backdate_tree(frag_dir)
    rc = merge_registries.main(
        [
            "--repo-root",
            str(tmp_path),
            "--split",
            "--only",
            "port_manifest",
            "--quiet",
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "gyre.toml" in err
    assert "--force-from-monolith" in err
    _assert_untouched(snapshots, old_ns, modified=set())
    assert "From fragment edit." in gyre_path.read_text(encoding="utf-8")

    rc_force = merge_registries.main(
        [
            "--repo-root",
            str(tmp_path),
            "--split",
            "--force-from-monolith",
            "--only",
            "port_manifest",
            "--quiet",
        ]
    )
    assert rc_force == 0
    assert "Before fragment edit." in gyre_path.read_text(encoding="utf-8")


def test_split_missing_monolith_and_unstamped_drift(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing monolith exits cleanly; unstamped drift refuses to revert."""
    frag_dir = _seed_empty_port_manifest_repo(tmp_path)
    rc_missing = merge_registries.main(
        [
            "--repo-root",
            str(tmp_path),
            "--split",
            "--only",
            "port_manifest",
            "--quiet",
        ]
    )
    assert rc_missing == 1
    assert "run --write first" in capsys.readouterr().err

    assert (
        merge_registries.main(
            [
                "--repo-root",
                str(tmp_path),
                "--check",
                "--force-from-monolith",
                "--only",
                "port_manifest",
                "--quiet",
            ]
        )
        == 1
    )
    assert "--force-from-monolith" in capsys.readouterr().err

    # Unstamped monolith differing from current fragments refuses to overwrite.
    gyre_frag = port_manifest.PortManifestEntry(
        upstream_path="gyre/src/gyre_core.f90",
        module="gyre",
        upstream_lines=10,
        upstream_sha256="e" * 64,
        notes="Fragment wins.",
    )
    gyre_mono = port_manifest.PortManifestEntry(
        upstream_path="gyre/src/gyre_core.f90",
        module="gyre",
        upstream_lines=10,
        upstream_sha256="e" * 64,
        notes="Stale monolith.",
    )
    (frag_dir / "gyre.toml").write_text(
        port_manifest.dump_port_manifest_entries((gyre_frag,), "gyre"),
        encoding="utf-8",
    )
    mono = tmp_path / "benchmarks" / "dashboard" / "port_manifest.toml"
    mono.write_text(
        port_manifest.dump_port_manifest(
            port_manifest.PortManifest(
                schema_version=1,
                upstream_version=port_manifest.EXPECTED_UPSTREAM_VERSION,
                upstream_commit=port_manifest.EXPECTED_UPSTREAM_COMMIT,
                archive_md5=port_manifest.EXPECTED_ARCHIVE_MD5,
                entries=(gyre_mono,),
            )
        ),
        encoding="utf-8",
    )
    snapshots, old_ns = _backdate_tree(frag_dir)
    rc_unstamped = merge_registries.main(
        [
            "--repo-root",
            str(tmp_path),
            "--split",
            "--only",
            "port_manifest",
            "--quiet",
        ]
    )
    assert rc_unstamped == 1
    assert "no write stamp found" in capsys.readouterr().err
    _assert_untouched(snapshots, old_ns, modified=set())

    # Unstamped matching monolith (tracked known_gaps.toml) stays untouched.
    tax_spec = merge_registries.TEST_TAXONOMY_SPEC
    shutil.copytree(
        _REPO_ROOT / tax_spec.fragment_dir, tmp_path / tax_spec.fragment_dir
    )
    kg_spec = merge_registries.KNOWN_GAPS_SPEC
    kg_dst = tmp_path / kg_spec.fragment_dir
    shutil.copytree(_REPO_ROOT / kg_spec.fragment_dir, kg_dst)
    kg_mono = tmp_path / kg_spec.target_path
    shutil.copy2(_REPO_ROOT / kg_spec.target_path, kg_mono)
    kg_snaps, kg_ns = _backdate_tree(kg_dst)
    rc_kg = merge_registries.main(
        [
            "--repo-root",
            str(tmp_path),
            "--split",
            "--only",
            "known_gaps",
            "--quiet",
        ]
    )
    assert rc_kg == 0
    _assert_untouched(kg_snaps, kg_ns, modified=set())
