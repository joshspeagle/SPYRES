# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and live-manifest tests for W4 test-suite taxonomy (`#563`)."""

from __future__ import annotations

import pathlib

import pytest

from spyres.data import fetch
from spyres.testing.dashboard import _render, dashboard
from spyres.testing.inventory import (
    _oracle_provenance,
    port_manifest,
    taxonomy_scan,
    taxonomy_types,
    test_taxonomy,
)

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _claim(*routines: str) -> _oracle_provenance.OracleEntry:
    """Return an exact oracle entry claiming ``routines`` (fixture helper)."""
    return _oracle_provenance.OracleEntry(
        reference="benchmarks/fortran_mesa/turb_oracles/mlt.tsv",
        precision="exact",
        routines=routines,
    )


def _write_mini_manifest(repo: pathlib.Path) -> pathlib.Path:
    man_path = repo / "benchmarks" / "dashboard" / "port_manifest.toml"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(
        "\n".join(
            [
                "[metadata]",
                "schema_version = 1",
                'upstream_version = "r26.4.1"',
                'upstream_commit = "c8c2026"',
                f'archive_md5 = "{"0" * 32}"',
                "",
                "[[files]]",
                'upstream_path = "turb/private/mlt.f90"',
                'module = "turb"',
                "upstream_lines = 100",
                'upstream_sha256 = "' + "0" * 64 + '"',
                'status = "ported_unverified"',
                'notes = "fixture"',
                'rust_targets = ["crates/spyres-turb/src/mlt.rs"]',
                "",
                "[files.routine_map]",
                'calc_MLT = "calc_mlt"',
                'set_MLT = "set_mlt"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    return man_path


def _write_mini_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    repo = tmp_path / "repo"
    (repo / "crates" / "spyres-turb" / "tests").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    _write_mini_manifest(repo)
    (
        repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    ).write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "use spyres_turb::calc_mlt;\n"
        "#[test]\n"
        "fn matches_mesa_hex() {\n"
        "    let got = f64::from_bits(0x3ff0_0000_0000_0000);\n"
        "    let _ = calc_mlt(got);\n"
        "    assert_eq!(got, 1.0);\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_turb_invariants.py").write_text(
        "import pytest\n"
        "pytestmark = pytest.mark.invariant\n"
        "def test_positive() -> None:\n"
        "    assert 1 == 1\n",
        encoding="utf-8",
    )
    return repo


def test_live_repository_test_taxonomy_is_valid_and_bijective() -> None:
    """Live `test_taxonomy.toml` validates cleanly across all test files."""
    errors = test_taxonomy.verify_test_taxonomy(REPO_ROOT)
    assert errors == []

    tax_path = REPO_ROOT / taxonomy_types.DEFAULT_TAXONOMY_REL
    tax = taxonomy_types.load_test_taxonomy(tax_path)
    discovered = set(taxonomy_scan.discover_test_files(REPO_ROOT))
    by_path = tax.by_path()
    assert set(by_path) == discovered
    assert (
        by_path["tests/dashboard_docs/test_test_taxonomy.py"].kind
        == "invariant"
    )
    assert (
        by_path["tests/dashboard_docs/test_test_taxonomy.py"].module
        == "tooling"
    )

    man = port_manifest.load_port_manifest(
        REPO_ROOT / "benchmarks" / "dashboard" / "port_manifest.toml"
    )
    summary = test_taxonomy.summarize_test_taxonomy(REPO_ROOT, tax, man)
    assert summary["total_files"] == len(discovered)
    assert summary["total_tests"] > 0
    assert summary["mislabeled_count"] > 0
    assert summary["mapped_routines_total"] > 0
    assert summary["listed_oracle_routines_total"] > 0
    assert summary["listed_oracle_routines_pct"] > 0.0
    assert (
        len(summary["listed_oracle_routine_ids"])
        == (summary["listed_oracle_routines_total"])
    )
    by_kind = summary["by_kind"]
    for kind in taxonomy_types.VALID_KINDS:
        assert list(by_kind[kind].keys()) == ["files"]
    assert (
        sum(by_kind[k]["files"] for k in taxonomy_types.VALID_KINDS)
        == summary["total_files"]
    )


def test_taxonomy_detects_bijection_and_duplicate_errors(
    tmp_path: pathlib.Path,
) -> None:
    """Missing, stale, and duplicate entries fail with DECISIONS #72 hint."""
    repo = _write_mini_repo(tmp_path)
    tax_path = repo / taxonomy_types.DEFAULT_TAXONOMY_REL
    valid = [
        taxonomy_types.TestFileRecord(
            path="crates/spyres-turb/tests/mlt_oracle_test.rs",
            language="rust",
            module="turb",
            kind="oracle",
            provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex oracle",
            oracles=(_claim("turb/private/mlt.f90::calc_MLT"),),
        ),
        taxonomy_types.TestFileRecord(
            path="tests/test_turb_invariants.py",
            language="python",
            module="turb",
            kind="invariant",
        ),
    ]

    # Duplicate + missing
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=1, entries=(valid[0], valid[0])
            )
        ),
        encoding="utf-8",
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("duplicate entry" in e for e in errs)
    assert any("missing from" in e and "DECISIONS #72" in e for e in errs)

    # Stale
    stale = taxonomy_types.TestFileRecord(
        path="tests/test_deleted.py",
        language="python",
        module="turb",
        kind="invariant",
    )
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=1, entries=(*valid, stale)
            )
        ),
        encoding="utf-8",
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("missing on disk" in e and "DECISIONS #72" in e for e in errs)


def test_taxonomy_enforces_oracle_provenance_and_evidence_in_code(
    tmp_path: pathlib.Path,
) -> None:
    """Oracle claims require existing MESA artifacts and code references."""
    repo = _write_mini_repo(tmp_path)
    # 1. Self-generated synthetic float snapshot without MESA provenance/code.
    (repo / "tests" / "test_turb_invariants.py").write_text(
        '"""Fake docstring mentioning MESA 26.4.1 test_output and golden."""\n'
        "def test_fake() -> None:\n"
        "    # benchmarks/fortran_mesa/fake.tsv in comment only\n"
        "    snapshot_val = 1.23456789012345\n"
        "    assert abs(snapshot_val - 1.23456789012345) < 1e-14\n",
        encoding="utf-8",
    )
    tax = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                language="rust",
                module="turb",
                kind="oracle",
                provenance="",
            ),
            taxonomy_types.TestFileRecord(
                path="tests/test_turb_invariants.py",
                language="python",
                module="turb",
                kind="oracle",
                provenance="Self-generated snapshot 26.4.1 synthetic values",
            ),
        ),
    )
    (repo / taxonomy_types.DEFAULT_TAXONOMY_REL).write_text(
        taxonomy_types.dump_test_taxonomy(tax), encoding="utf-8"
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("requires non-empty provenance" in e for e in errs)
    assert any("must cite a concrete MESA 26.4.1 artifact" in e for e in errs)
    assert any("lacks code-level MESA oracle evidence" in e for e in errs)

    # 2. Synthetic snapshot remains rejected even with valid-looking anchor.
    tax_fake_anchor = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                language="rust",
                module="turb",
                kind="oracle",
                provenance=(
                    "Upstream MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex"
                ),
            ),
            taxonomy_types.TestFileRecord(
                path="tests/test_turb_invariants.py",
                language="python",
                module="turb",
                kind="oracle",
                provenance="Upstream MESA 26.4.1 turb/test/test_output",
            ),
        ),
    )
    (repo / taxonomy_types.DEFAULT_TAXONOMY_REL).write_text(
        taxonomy_types.dump_test_taxonomy(tax_fake_anchor), encoding="utf-8"
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert errs == [
        "tests/test_turb_invariants.py: kind='oracle' lacks code-level MESA "
        "oracle evidence"
    ]

    # 3. Nonexistent benchmark path & unreferenced existing benchmark artifact.
    existing_tsv = (
        repo / "benchmarks" / "fortran_mesa" / "turb_oracles" / "mlt.tsv"
    )
    existing_tsv.parent.mkdir(parents=True)
    existing_tsv.write_text("# mesa_version: r26.4.1\n", encoding="utf-8")
    (repo / "tests" / "test_turb_invariants.py").write_text(
        "def test_other_golden_table() -> None:\n"
        "    golden_output = 1.0\n"
        "    assert golden_output == 1.0\n",
        encoding="utf-8",
    )
    tax_bad_paths = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                language="rust",
                module="turb",
                kind="oracle",
                provenance="benchmarks/fortran_mesa/does_not_exist.tsv",
            ),
            taxonomy_types.TestFileRecord(
                path="tests/test_turb_invariants.py",
                language="python",
                module="turb",
                kind="oracle",
                provenance="benchmarks/fortran_mesa/turb_oracles/mlt.tsv",
            ),
        ),
    )
    (repo / taxonomy_types.DEFAULT_TAXONOMY_REL).write_text(
        taxonomy_types.dump_test_taxonomy(tax_bad_paths), encoding="utf-8"
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("does not exist on disk" in e for e in errs)
    assert any(
        "does not reference cited provenance artifact" in e for e in errs
    )

    # 4. Golden fixture missing MESA origin metadata fails verification.
    bad_golden = repo / "tests" / "fixtures" / "golden" / "turb" / "out.mod"
    bad_golden.parent.mkdir(parents=True)
    bad_golden.write_text("version_number   'spyres-local'\n", encoding="utf-8")
    (repo / "tests" / "test_turb_invariants.py").write_text(
        "import pathlib\n"
        "def test_loads_fixture() -> None:\n"
        "    p = pathlib.Path('tests/fixtures/golden/turb/out.mod')\n"
        "    assert p.name == 'out.mod'\n",
        encoding="utf-8",
    )
    (repo / taxonomy_types.DEFAULT_TAXONOMY_REL).write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=1,
                entries=(
                    taxonomy_types.TestFileRecord(
                        path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                        language="rust",
                        module="turb",
                        kind="oracle",
                        provenance="MESA 26.4.1 turb/private/mlt.f90 hex",
                    ),
                    taxonomy_types.TestFileRecord(
                        path="tests/test_turb_invariants.py",
                        language="python",
                        module="turb",
                        kind="oracle",
                        provenance="tests/fixtures/golden/turb/out.mod",
                    ),
                ),
            )
        ),
        encoding="utf-8",
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("without MESA 26.4.1 origin" in e for e in errs)

    # 5. Replay fixtures require MESA 26.4.1 origin headers.
    replay_dir = repo / "crates" / "spyres-replay" / "tests" / "data"
    replay_dir.mkdir(parents=True)
    replay_sample = replay_dir / "sample.replay"
    replay_sample.write_text("# compiler: local\nRUN\n", encoding="utf-8")
    replay_test = (
        repo / "crates" / "spyres-replay" / "tests" / "mesa_sample_test.rs"
    )
    replay_test.write_text(
        'const SAMPLE: &str = include_str!("data/sample.replay");\n'
        "#[test]\n"
        "fn replays_sample() {\n"
        "    assert!(!SAMPLE.is_empty());\n"
        "}\n",
        encoding="utf-8",
    )
    replay_entries = (
        taxonomy_types.TestFileRecord(
            path="crates/spyres-turb/tests/mlt_oracle_test.rs",
            language="rust",
            module="turb",
            kind="oracle",
            provenance="MESA 26.4.1 turb/private/mlt.f90 hex",
        ),
        taxonomy_types.TestFileRecord(
            path="tests/test_turb_invariants.py",
            language="python",
            module="turb",
            kind="invariant",
        ),
        taxonomy_types.TestFileRecord(
            path="crates/spyres-replay/tests/mesa_sample_test.rs",
            language="rust",
            module="tooling",
            kind="oracle",
            provenance=(
                "crates/spyres-replay/tests/data/sample.replay "
                "(MESA r26.4.1; #552)"
            ),
        ),
    )
    (repo / taxonomy_types.DEFAULT_TAXONOMY_REL).write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=1, entries=replay_entries
            )
        ),
        encoding="utf-8",
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("cited replay fixture" in e for e in errs)
    replay_sample.write_text(
        "# mesa_version: r26.4.1\n# compiler: gfortran 15.2.0\nRUN\n",
        encoding="utf-8",
    )
    assert test_taxonomy.verify_test_taxonomy(repo) == []


def test_taxonomy_enforces_restricted_vocabulary_mislabel_gate(
    tmp_path: pathlib.Path,
) -> None:
    """Non-oracle filenames with restricted tokens need `#<issue>` reason."""
    repo = _write_mini_repo(tmp_path)
    misnamed = repo / "crates" / "spyres-turb" / "tests" / "fake_parity_test.rs"
    misnamed.write_text(
        "#[test]\nfn check_invariant() {\n    assert!(1 + 1 == 2);\n}\n",
        encoding="utf-8",
    )
    allowlisted = repo / "tests" / "unit" / "test_golden.py"
    allowlisted.parent.mkdir(parents=True, exist_ok=True)
    allowlisted.write_text(
        "def test_parser() -> None:\n    assert True\n", encoding="utf-8"
    )

    base_entries = [
        taxonomy_types.TestFileRecord(
            path="crates/spyres-turb/tests/mlt_oracle_test.rs",
            language="rust",
            module="turb",
            kind="oracle",
            provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex oracle",
        ),
        taxonomy_types.TestFileRecord(
            path="tests/test_turb_invariants.py",
            language="python",
            module="turb",
            kind="invariant",
        ),
        taxonomy_types.TestFileRecord(
            path="tests/unit/test_golden.py",
            language="python",
            module="tooling",
            kind="invariant",
        ),
    ]

    # Without mislabel_reason -> rejected
    bad_rec = taxonomy_types.TestFileRecord(
        path="crates/spyres-turb/tests/fake_parity_test.rs",
        language="rust",
        module="turb",
        kind="invariant",
        mislabel_reason="missing issue id",
    )
    tax_path = repo / taxonomy_types.DEFAULT_TAXONOMY_REL
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=1, entries=(*base_entries, bad_rec)
            )
        ),
        encoding="utf-8",
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("requires mislabel_reason citing #<issue>" in e for e in errs)

    # With #<issue> -> accepted
    good_rec = taxonomy_types.TestFileRecord(
        path="crates/spyres-turb/tests/fake_parity_test.rs",
        language="rust",
        module="turb",
        kind="invariant",
        mislabel_reason="#563: unit invariant test pending rename",
    )
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=1, entries=(*base_entries, good_rec)
            )
        ),
        encoding="utf-8",
    )
    assert test_taxonomy.verify_test_taxonomy(repo) == []


def test_taxonomy_detects_inline_markers_and_invalid_routines(
    tmp_path: pathlib.Path,
) -> None:
    """Check inline markers, manifest mapping, and code symbol presence."""
    repo = _write_mini_repo(tmp_path)
    tax_path = repo / taxonomy_types.DEFAULT_TAXONOMY_REL
    entries = (
        taxonomy_types.TestFileRecord(
            path="crates/spyres-turb/tests/mlt_oracle_test.rs",
            language="rust",
            module="turb",
            kind="invariant",
            oracles=(_claim("turb/private/mlt.f90::nonexistent_routine"),),
        ),
        taxonomy_types.TestFileRecord(
            path="tests/test_turb_invariants.py",
            language="python",
            module="turb",
            kind="regression",
        ),
    )
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(schema_version=1, entries=entries)
        ),
        encoding="utf-8",
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any(
        "inline marker 'oracle' disagrees with taxonomy kind 'invariant'" in e
        for e in errs
    )
    assert any(
        "inline marker 'invariant' disagrees with taxonomy kind 'regression'"
        in e
        for e in errs
    )
    assert any("cannot claim oracle routines" in e for e in errs)
    assert any("not in port_manifest.toml routine_map" in e for e in errs)

    # Mapped routine present only in comments/strings/test name fails.
    (
        repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    ).write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "// Comment mentions set_MLT and set_mlt\n"
        "use spyres_turb::set_mlt;\n"
        "#[test]\n"
        "fn test_set_mlt_and_set_MLT_in_name_only() {\n"
        '    let _tag = "set_MLT";\n'
        "    let z_dummy = (0.0_f64,);\n"
        "    let got = f64::from_bits(0x3ff0_0000_0000_0000) + z_dummy.0;\n"
        "    assert_eq!(got, 1.0);\n"
        "}\n",
        encoding="utf-8",
    )
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(
            taxonomy_types.TestTaxonomy(
                schema_version=1,
                entries=(
                    taxonomy_types.TestFileRecord(
                        path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                        language="rust",
                        module="turb",
                        kind="oracle",
                        provenance=(
                            "MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex"
                        ),
                        oracles=(_claim("turb/private/mlt.f90::set_MLT"),),
                    ),
                    taxonomy_types.TestFileRecord(
                        path="tests/test_turb_invariants.py",
                        language="python",
                        module="turb",
                        kind="invariant",
                    ),
                ),
            )
        ),
        encoding="utf-8",
    )
    sym_errs = test_taxonomy.verify_test_taxonomy(repo)
    assert len(sym_errs) == 1
    assert "not called in non-comment test code" in sym_errs[0]


def test_taxonomy_enforces_call_sites_and_rust_imports(
    tmp_path: pathlib.Path,
) -> None:
    """Reject field reads, missing crate refs, and JAX-only Python."""
    repo = _write_mini_repo(tmp_path)
    man_path = repo / "benchmarks" / "dashboard" / "port_manifest.toml"
    man_text = man_path.read_text(encoding="utf-8") + (
        "\n"
        "[[files]]\n"
        'upstream_path = "turb/private/mlt_meth.f90"\n'
        'module = "turb"\n'
        "upstream_lines = 10\n"
        f'upstream_sha256 = "{"2" * 64}"\n'
        'status = "ported_unverified"\n'
        'notes = "method fixture"\n'
        "[files.routine_map]\n"
        'run_MLT = "crates/spyres-turb/src/mlt.rs::run_mlt"\n'
        'mod_MLT = "crates/spyres-turb/src/mlt.rs::mod_mlt"\n'
        "\n"
        "[[files]]\n"
        'upstream_path = "auto_diff/private/o1.f90"\n'
        'module = "auto_diff"\n'
        "upstream_lines = 10\n"
        f'upstream_sha256 = "{"1" * 64}"\n'
        'status = "ported_unverified"\n'
        'notes = "fixture"\n'
        "[files.routine_map]\n"
        'diff1 = "crates/spyres-autodiff/src/order1.rs::d1val1"\n'
        'fn_ref_op = "crates/spyres-turb/src/mlt.rs::eval_mlt_ref"\n'
    )
    man_path.write_text(man_text, encoding="utf-8")
    turb_src = repo / "crates" / "spyres-turb" / "src"
    turb_src.mkdir(parents=True)
    (turb_src / "mlt.rs").write_text(
        "pub struct MltSolver;\n"
        "impl MltSolver {\n"
        "    pub fn new() -> Self { Self }\n"
        "    pub fn run_mlt(&self) {}\n"
        "}\n"
        "pub fn mod_mlt(x: f64) -> f64 { x }\n"
        "pub fn eval_mlt_ref(x: f64) -> f64 { x }\n",
        encoding="utf-8",
    )

    # 1. Rust field read & missing crate fail; fn-item passes.
    (
        repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    ).write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "use spyres_turb::{calc_mlt, eval_mlt_ref};\n"
        "#[test]\n"
        "fn field_and_fn_item() {\n"
        "    let got = eval3(eval_mlt_ref) + z.d1val1;\n"
        "    let _ = calc_mlt(got);\n"
        "    let _ = 0x3ff0_0000_0000_0000_u64;\n"
        "}\n",
        encoding="utf-8",
    )
    # 2. Python without `spyres._rust` import + attr read fails.
    (repo / "tests" / "test_turb_invariants.py").write_text(
        "def test_jax_only(obj: object) -> None:\n"
        "    _ = obj.set_mlt\n"
        "    golden_output = 0x3ff0_0000_0000_0000\n"
        "    assert golden_output > 0\n",
        encoding="utf-8",
    )
    tax_path = repo / taxonomy_types.DEFAULT_TAXONOMY_REL
    tax = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                language="rust",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(
                    _claim(
                        "turb/private/mlt.f90::calc_MLT",
                        "auto_diff/private/o1.f90::fn_ref_op",
                        "auto_diff/private/o1.f90::diff1",
                    ),
                ),
            ),
            taxonomy_types.TestFileRecord(
                path="tests/test_turb_invariants.py",
                language="python",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(_claim("turb/private/mlt.f90::set_MLT"),),
            ),
        ),
    )
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(tax), encoding="utf-8"
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("targets crate 'spyres_autodiff'" in e for e in errs)
    assert any("diff1" in e and "not called" in e for e in errs)
    assert not any("fn_ref_op" in e for e in errs)
    assert any("must import `spyres._rust`" in e for e in errs)
    assert any("set_MLT" in e and "not called" in e for e in errs)

    # 3. Importing `spyres._rust` + calling `_rust.set_mlt` passes.
    (repo / "tests" / "test_turb_invariants.py").write_text(
        "from spyres import _rust\n"
        "def test_pyo3_call() -> None:\n"
        "    _ = _rust.set_mlt(1.0)\n"
        "    golden_output = 0x3ff0_0000_0000_0000\n"
        "    assert golden_output > 0\n",
        encoding="utf-8",
    )
    tax_ok = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                language="rust",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(
                    _claim(
                        "turb/private/mlt.f90::calc_MLT",
                        "auto_diff/private/o1.f90::fn_ref_op",
                    ),
                ),
            ),
            taxonomy_types.TestFileRecord(
                path="tests/test_turb_invariants.py",
                language="python",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(_claim("turb/private/mlt.f90::set_MLT"),),
            ),
        ),
    )
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(tax_ok), encoding="utf-8"
    )
    assert test_taxonomy.verify_test_taxonomy(repo) == []

    # 4. Crate `use ... as alias` + qualified `alias::sym` passes.
    (
        repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    ).write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "use spyres_turb as t;\n"
        "#[test]\n"
        "fn alias_qualified_call_and_fn_item() {\n"
        "    let got = eval3(t::eval_mlt_ref);\n"
        "    let _ = t::calc_mlt(got);\n"
        "    let _ = 0x3ff0_0000_0000_0000_u64;\n"
        "}\n",
        encoding="utf-8",
    )
    assert test_taxonomy.verify_test_taxonomy(repo) == []

    # 5. Reject unrelated `.sym()`, local `fn sym`, cross-crate calls, and
    #    method calls without target type/constructor (#605 review).
    (
        repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    ).write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "use spyres_math::calc_mlt;\n"
        "use spyres_turb::eval_mlt_ref;\n"
        "fn mod_mlt(x: f64) -> f64 { x }\n"
        "#[test]\n"
        "fn false_accept_patterns() {\n"
        "    let _ = calc_mlt(1.0);\n"
        "    let _ = mod_mlt(1.0);\n"
        "    let _ = eval3(eval_mlt_ref);\n"
        "    let _ = other_obj.set_mlt();\n"
        "    let _ = bogus_obj.run_mlt();\n"
        "    let _ = 0x3ff0_0000_0000_0000_u64;\n"
        "}\n",
        encoding="utf-8",
    )
    # Reject Python `jax_twin.set_mlt()` even when `_rust` is imported.
    (repo / "tests" / "test_turb_invariants.py").write_text(
        "from spyres import _rust\n"
        "class JaxMock:\n"
        "    def set_mlt(self, x: float) -> float:\n"
        "        return x\n"
        "def test_jax_alongside_rust() -> None:\n"
        "    _ = _rust.other_helper(1.0)\n"
        "    jax_twin = JaxMock()\n"
        "    _ = jax_twin.set_mlt(1.0)\n"
        "    golden_output = 0x3ff0_0000_0000_0000\n"
        "    assert golden_output > 0\n",
        encoding="utf-8",
    )
    tax_strict = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                language="rust",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(
                    _claim(
                        "turb/private/mlt.f90::calc_MLT",
                        "turb/private/mlt.f90::set_MLT",
                        "turb/private/mlt_meth.f90::run_MLT",
                        "turb/private/mlt_meth.f90::mod_MLT",
                        "auto_diff/private/o1.f90::fn_ref_op",
                    ),
                ),
            ),
            taxonomy_types.TestFileRecord(
                path="tests/test_turb_invariants.py",
                language="python",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(_claim("turb/private/mlt.f90::set_MLT"),),
            ),
        ),
    )
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(tax_strict), encoding="utf-8"
    )
    strict_errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("calc_MLT" in e and "not called" in e for e in strict_errs)
    assert any("set_MLT" in e and "not called" in e for e in strict_errs)
    assert any("run_MLT" in e and "not called" in e for e in strict_errs)
    assert any("mod_MLT" in e and "not called" in e for e in strict_errs)
    assert not any("fn_ref_op" in e for e in strict_errs)
    assert any(
        e.startswith("tests/test_turb_invariants.py:") and "set_MLT" in e
        for e in strict_errs
    )
    assert not any("must import `spyres._rust`" in e for e in strict_errs)

    # 6. Accept symbol alias, module glob + target-type method call, and
    #    direct `from spyres._rust import sym as alias` in Python.
    (
        repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    ).write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "use spyres_turb::mlt::calc_mlt as run_c;\n"
        "use spyres_turb::mlt::*;\n"
        "use spyres_turb::MltSolver;\n"
        "use spyres_turb::set_mlt;\n"
        "#[test]\n"
        "fn valid_aliases_globs_and_methods() {\n"
        "    let got = eval3(eval_mlt_ref);\n"
        "    let _ = run_c(got);\n"
        "    let _ = mod_mlt(got);\n"
        "    let _ = set_mlt(got);\n"
        "    let solver = MltSolver::new();\n"
        "    solver.run_mlt();\n"
        "    let _ = 0x3ff0_0000_0000_0000_u64;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_turb_invariants.py").write_text(
        "from spyres._rust import set_mlt as rust_set_mlt\n"
        "def test_direct_pyo3_alias_call() -> None:\n"
        "    _ = rust_set_mlt(1.0)\n"
        "    golden_output = 0x3ff0_0000_0000_0000\n"
        "    assert golden_output > 0\n",
        encoding="utf-8",
    )
    assert test_taxonomy.verify_test_taxonomy(repo) == []

    # Reject local `fn` shadowing even under valid glob, and wrong glob module.
    (
        repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    ).write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "use spyres_turb::mlt::*;\n"
        "use spyres_turb::other::*;\n"
        "fn mod_mlt(x: f64) -> f64 { x }\n"
        "#[test]\n"
        "fn local_shadow_and_wrong_glob() {\n"
        "    let _ = mod_mlt(1.0);\n"
        "    let _ = eval3(set_mlt);\n"
        "    let _ = 0x3ff0_0000_0000_0000_u64;\n"
        "}\n",
        encoding="utf-8",
    )
    tax_glob = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                language="rust",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(
                    _claim(
                        "turb/private/mlt_meth.f90::mod_MLT",
                        "turb/private/mlt.f90::set_MLT",
                    ),
                ),
            ),
            taxonomy_types.TestFileRecord(
                path="tests/test_turb_invariants.py",
                language="python",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(_claim("turb/private/mlt.f90::set_MLT"),),
            ),
        ),
    )
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(tax_glob), encoding="utf-8"
    )
    glob_errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("mod_MLT" in e and "not called" in e for e in glob_errs)
    assert any("set_MLT" in e and "not called" in e for e in glob_errs)


def test_call_site_gate_followup_skips_let_shadows_and_spyres_rust(
    tmp_path: pathlib.Path,
) -> None:
    """Reject let-bound shadows and skipped tests; accept spyres._rust."""
    repo = _write_mini_repo(tmp_path)
    man_path = repo / "benchmarks" / "dashboard" / "port_manifest.toml"
    man_path.write_text(
        man_path.read_text(encoding="utf-8")
        + 'eval3 = "crates/spyres-turb/src/mlt.rs::eval3"\n'
        + 'eval_mlt_ref = "crates/spyres-turb/src/mlt.rs::eval_mlt_ref"\n'
        + 'fn_disabled = "crates/spyres-turb/src/mlt.rs::fn_disabled"\n',
        encoding="utf-8",
    )
    turb_src = repo / "crates" / "spyres-turb" / "src"
    turb_src.mkdir(parents=True)
    (turb_src / "mlt.rs").write_text(
        "pub fn eval3(f: fn(f64) -> f64) -> f64 { f(1.0) }\n"
        "pub fn eval_mlt_ref(x: f64) -> f64 { x }\n"
        "pub fn fn_disabled(x: f64) -> f64 { x }\n"
        "pub fn calc_mlt(x: f64) -> f64 { x }\n"
        "pub fn set_mlt(x: f64) -> f64 { x }\n",
        encoding="utf-8",
    )
    tax_path = repo / "benchmarks" / "dashboard" / "test_taxonomy.toml"

    # 1. `let sym = |x| x; sym(1.0)` must not satisfy `set_mlt`.
    # 2. `#[ignore]` and `#[cfg(any())]` calls must not satisfy `calc_mlt`
    #    or `fn_disabled`.
    # 3. Active test calling `eval3(eval_mlt_ref)` still satisfies `eval3`
    #    and `eval_mlt_ref`.
    (
        repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    ).write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "use spyres_turb::mlt::{\n"
        "    calc_mlt, eval3, eval_mlt_ref, fn_disabled, set_mlt,\n"
        "};\n"
        "#[test]\n"
        "fn let_shadow_and_active_call() {\n"
        "    let set_mlt = |x: f64| x;\n"
        "    let _ = set_mlt(1.0);\n"
        "    let _ = eval3(eval_mlt_ref);\n"
        "    let _ = 0x3ff0_0000_0000_0000_u64;\n"
        "}\n"
        "#[test]\n"
        '#[ignore = "not ready"]\n'
        "fn ignored_test() {\n"
        "    let _ = calc_mlt(1.0);\n"
        "}\n"
        "#[cfg(any())]\n"
        "mod disabled_mod {\n"
        "    pub fn run() {\n"
        "        let _ = fn_disabled(2.0);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    # 4. Python `@pytest.mark.skip` calls must not satisfy; `import spyres;
    #    spyres._rust.sym()` in an active test must pass!
    (repo / "tests" / "test_turb_invariants.py").write_text(
        "import spyres\n"
        "import pytest\n"
        "@pytest.mark.skip(reason='disabled')\n"
        "def test_skipped_rust_call() -> None:\n"
        "    _ = spyres._rust.calc_mlt(1.0)\n"
        "@pytest.mark.skip\n"
        "class TestSkippedClass:\n"
        "    def test_in_skipped_cls(self) -> None:\n"
        "        _ = spyres._rust.calc_mlt(2.0)\n"
        "def test_active_attr_call() -> None:\n"
        "    _ = spyres._rust.set_mlt(1.0)\n"
        "    golden_output = 0x3ff0_0000_0000_0000\n"
        "    assert golden_output > 0\n",
        encoding="utf-8",
    )
    tax = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                language="rust",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(
                    _claim(
                        "turb/private/mlt.f90::eval3",
                        "turb/private/mlt.f90::eval_mlt_ref",
                        "turb/private/mlt.f90::set_MLT",
                        "turb/private/mlt.f90::calc_MLT",
                        "turb/private/mlt.f90::fn_disabled",
                    ),
                ),
            ),
            taxonomy_types.TestFileRecord(
                path="tests/test_turb_invariants.py",
                language="python",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(
                    _claim(
                        "turb/private/mlt.f90::set_MLT",
                        "turb/private/mlt.f90::calc_MLT",
                    ),
                ),
            ),
        ),
    )
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(tax), encoding="utf-8"
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any(
        "mlt_oracle_test.rs" in e and "set_MLT" in e and "not called" in e
        for e in errs
    )
    assert any(
        "mlt_oracle_test.rs" in e and "calc_MLT" in e and "not called" in e
        for e in errs
    )
    assert any(
        "mlt_oracle_test.rs" in e and "fn_disabled" in e and "not called" in e
        for e in errs
    )
    assert not any("eval3" in e for e in errs)
    assert not any("eval_mlt_ref" in e for e in errs)
    assert any(
        "test_turb_invariants.py" in e and "calc_MLT" in e and "not called" in e
        for e in errs
    )
    assert not any(
        "test_turb_invariants.py" in e and "set_MLT" in e for e in errs
    )
    assert not any("must import `spyres._rust`" in e for e in errs)

    # `import spyres` with only `spyres.other()` must fail `_rust` import.
    (repo / "tests" / "test_turb_invariants.py").write_text(
        "import spyres\n"
        "def test_non_rust_spyres_attr() -> None:\n"
        "    _ = spyres.other()\n"
        "    golden_output = 0x3ff0_0000_0000_0000\n"
        "    assert golden_output > 0\n",
        encoding="utf-8",
    )
    tax_other = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path="tests/test_turb_invariants.py",
                language="python",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt.f90 IEEE-754 hex",
                oracles=(_claim("turb/private/mlt.f90::set_MLT"),),
            ),
        ),
    )
    tax_path.write_text(
        taxonomy_types.dump_test_taxonomy(tax_other), encoding="utf-8"
    )
    other_errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("must import `spyres._rust`" in e for e in other_errs)


def test_dashboard_and_cli_report_file_only_taxonomy_labels(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dashboard docs and CLI `--summary` report file-only counts."""
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    data = dashboard.build_dashboard_data(REPO_ROOT, mesa_dir)
    assert "test_taxonomy" in data
    tax_data = data["test_taxonomy"]
    assert tax_data["total_files"] > 0
    assert tax_data["mapped_routines_total"] > 0
    assert tax_data["listed_oracle_routines_total"] > 0

    docs_md = _render.render_docs_page(data)
    assert "Test classification & listed routine oracles (`W4`, `#563`)" in (
        docs_md
    )
    assert (
        "#### Test Classification & Routines with a Listed Oracle Test (W4)"
        in docs_md
    )
    assert "Routines with Listed Oracle Test" in docs_md
    assert "oracle files" in docs_md
    assert "invariant files" in docs_md
    assert "regression files" in docs_md
    assert "test functions" in docs_md
    assert "oracle tests" not in docs_md
    assert "Per-Routine Oracle Coverage (W4)" not in docs_md

    rc = test_taxonomy.main(["--repo-root", str(REPO_ROOT), "--summary"])
    assert rc == 0
    cli_out = capsys.readouterr().out
    assert "oracle files" in cli_out
    assert "test functions" in cli_out
    assert "routines with a listed oracle test=" in cli_out
    assert "oracle tests" not in cli_out


def _write_alias_ctor_fixture(tmp_path: pathlib.Path) -> pathlib.Path:
    """Create a mini repo with aliased `Type::method` and cross-file ctors."""
    repo = _write_mini_repo(tmp_path)
    man_path = repo / "benchmarks" / "dashboard" / "port_manifest.toml"
    alias_target = "crates/spyres-turb/src/mlt_ops.rs::BaseSolver::step"
    cube_target = "crates/spyres-turb/src/photometry.rs::SedCube::eval_colors"
    man_path.write_text(
        man_path.read_text(encoding="utf-8")
        + "\n"
        + "[[files]]\n"
        + 'upstream_path = "turb/private/mlt_ext.f90"\n'
        + 'module = "turb"\n'
        + "upstream_lines = 20\n"
        + f'upstream_sha256 = "{"3" * 64}"\n'
        + 'status = "ported_unverified"\n'
        + 'notes = "alias and cross-file ctor fixture"\n'
        + "[files.routine_map]\n"
        + f'run_alias = "{alias_target}"\n'
        + f'run_cube = "{cube_target}"\n',
        encoding="utf-8",
    )
    turb_src = repo / "crates" / "spyres-turb" / "src"
    turb_src.mkdir(parents=True)
    (turb_src / "lib.rs").write_text(
        "pub type SolverAlias = BaseSolver;\n"
        "pub type SolverSecondAlias = SolverAlias;\n",
        encoding="utf-8",
    )
    (turb_src / "mlt_ops.rs").write_text(
        "pub struct BaseSolver;\n"
        "impl BaseSolver {\n"
        "    pub fn new() -> Self { Self }\n"
        "    pub fn step(&self) {}\n"
        "}\n",
        encoding="utf-8",
    )
    (turb_src / "sed_cube.rs").write_text(
        "pub struct SedCube;\n"
        "pub struct OtherCube;\n"
        "pub fn builtin_sed_cube() -> &'static SedCube { todo!() }\n"
        "pub fn builtin_other_cube() -> &'static OtherCube { todo!() }\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use super::SedCube;\n"
        "    pub fn test_only_cube() -> &'static SedCube { todo!() }\n"
        "}\n",
        encoding="utf-8",
    )
    (turb_src / "photometry.rs").write_text(
        "use crate::sed_cube::SedCube;\n"
        "impl SedCube {\n"
        "    pub fn eval_colors(&self) {}\n"
        "}\n"
        "pub struct Unrelated;\n"
        "impl Unrelated {\n"
        "    pub fn eval_colors(&self) {}\n"
        "}\n",
        encoding="utf-8",
    )
    tax = taxonomy_types.TestTaxonomy(
        schema_version=1,
        entries=(
            taxonomy_types.TestFileRecord(
                path="crates/spyres-turb/tests/mlt_oracle_test.rs",
                language="rust",
                module="turb",
                kind="oracle",
                provenance="MESA 26.4.1 turb/private/mlt_ext.f90",
                oracles=(
                    _claim(
                        "turb/private/mlt_ext.f90::run_alias",
                        "turb/private/mlt_ext.f90::run_cube",
                    ),
                ),
            ),
            taxonomy_types.TestFileRecord(
                path="tests/test_turb_invariants.py",
                language="python",
                module="turb",
                kind="invariant",
            ),
        ),
    )
    (repo / taxonomy_types.DEFAULT_TAXONOMY_REL).write_text(
        taxonomy_types.dump_test_taxonomy(tax), encoding="utf-8"
    )
    return repo


def test_call_gate_resolves_aliased_qualified_method(
    tmp_path: pathlib.Path,
) -> None:
    """Accept qualified `Type::method` when receiver uses a crate alias."""
    repo = _write_alias_ctor_fixture(tmp_path)
    test_rs = repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    test_rs.write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "use spyres_turb::{SedCube, SolverSecondAlias};\n"
        "#[test]\n"
        "fn alias_qualified_method_passes() {\n"
        "    let s = SolverSecondAlias::new();\n"
        "    s.step();\n"
        "    let c = SedCube;\n"
        "    c.eval_colors();\n"
        "    let _ = 0x3ff0_0000_0000_0000_u64;\n"
        "}\n",
        encoding="utf-8",
    )
    assert test_taxonomy.verify_test_taxonomy(repo) == []


def test_call_gate_resolves_cross_file_static_ref_ctor(
    tmp_path: pathlib.Path,
) -> None:
    """Accept `&'static Type` constructor defined in a sibling `src/` file."""
    repo = _write_alias_ctor_fixture(tmp_path)
    test_rs = repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    test_rs.write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "use spyres_turb::{builtin_sed_cube, BaseSolver};\n"
        "#[test]\n"
        "fn cross_file_static_ref_ctor_passes() {\n"
        "    let s = BaseSolver::new();\n"
        "    s.step();\n"
        "    let cube = builtin_sed_cube();\n"
        "    cube.eval_colors();\n"
        "    let _ = 0x3ff0_0000_0000_0000_u64;\n"
        "}\n",
        encoding="utf-8",
    )
    assert test_taxonomy.verify_test_taxonomy(repo) == []


def test_call_gate_rejects_unrelated_and_cfg_test_ctors(
    tmp_path: pathlib.Path,
) -> None:
    """Reject wrong-type ctors, unrelated methods, and `#[cfg(test)]` ctors."""
    repo = _write_alias_ctor_fixture(tmp_path)
    test_rs = repo / "crates" / "spyres-turb" / "tests" / "mlt_oracle_test.rs"
    test_rs.write_text(
        "// SPDX-License-Identifier: GPL-3.0-or-later\n"
        "//! @test-kind: oracle\n"
        "use spyres_turb::{builtin_other_cube, test_only_cube, Unrelated};\n"
        "#[test]\n"
        "fn wrong_ctor_and_cfg_test_ctor_fail() {\n"
        "    let c = builtin_other_cube();\n"
        "    c.eval_colors();\n"
        "    let tc = test_only_cube();\n"
        "    tc.eval_colors();\n"
        "    let u = Unrelated;\n"
        "    u.eval_colors();\n"
        "    let _ = 0x3ff0_0000_0000_0000_u64;\n"
        "}\n",
        encoding="utf-8",
    )
    errs = test_taxonomy.verify_test_taxonomy(repo)
    assert any("run_alias" in e and "not called" in e for e in errs)
    assert any("run_cube" in e and "not called" in e for e in errs)
