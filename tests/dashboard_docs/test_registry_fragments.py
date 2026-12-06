# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for split TOML registry fragments, partition rules, and merger CLI."""

from __future__ import annotations

import importlib.util
import pathlib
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
    """Live fragment directories for all 5 registries match monoliths."""
    rc = merge_registries.main(
        ["--repo-root", str(_REPO_ROOT), "--check", "--quiet"]
    )
    assert rc == 0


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
        status=port_manifest.PortStatus.ABSENT,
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
        status=port_manifest.PortStatus.ABSENT,
    )
    (frag_dir / "star__solver.toml").write_text(
        port_manifest.dump_port_manifest_entries((entry,), "star__solver"),
        encoding="utf-8",
    )
    merge_registries.merge_registry(
        "port_manifest", tmp_path, check=False, quiet=True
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
    assert frag_entries[0].status == port_manifest.PortStatus.PARTIAL
    assert '  "star/private/star_solver.f90",' in rec_path.read_text(
        encoding="utf-8"
    )
    assert (
        merge_registries.merge_registry(
            "port_manifest", tmp_path, check=True, quiet=True
        )
        == 0
    )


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
    merged = tomllib.loads(
        (
            tmp_path / "benchmarks" / "dashboard" / "routine_map_allowlist.toml"
        ).read_text(encoding="utf-8")
    )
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
        _toml_fragments.star_path_subarea(
            "crates/spyres-star/src/rsp/rsp2.rs"
        )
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
