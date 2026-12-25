# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks that the CI Python shards together run every test file once."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_shard_module() -> types.ModuleType:
    path = REPO_ROOT / "scripts" / "ci" / "pytest_shard.py"
    spec = importlib.util.spec_from_file_location("pytest_shard", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ci_python_shards_partition_every_collected_test_file() -> None:
    """Every test file lands in exactly one shard for any shard count."""
    shard = _load_shard_module()
    files = shard.discover_test_files(REPO_ROOT)
    assert "tests/unit/test_ci_shards.py" in files
    assert "tests/harness/test_history_harness.py" not in files
    assert "tests/wheel/test_user_mesa_wheel.py" not in files
    assert "tests/harness/test_e2e_0_runner.py" in files
    on_disk = {
        p.relative_to(REPO_ROOT).as_posix()
        for pattern in ("test_*.py", "*_test.py")
        for p in (REPO_ROOT / "tests").rglob(pattern)
    }
    ignored = {
        f
        for f in on_disk
        if f
        in {
            "tests/dashboard_docs/test_docs_snippets.py",
            "tests/dashboard_docs/test_mesa_paper_figures.py",
            "tests/harness/test_history_harness.py",
        }
        or f.startswith("tests/wheel/")
    }
    assert set(files) == on_disk - ignored

    for total in (1, 2, 3, 4, 7):
        seen: list[str] = []
        for index in range(1, total + 1):
            targets = shard.shard_targets(index, total)
            assert ("src" in targets) == (index == 1)
            seen.extend(t for t in targets if t != "src")
        assert sorted(seen) == files
        assert len(seen) == len(set(seen))


def test_ci_python_shards_place_unknown_files_and_balance_known_ones() -> None:
    """A file absent from the durations table is still assigned."""
    shard = _load_shard_module()
    durations = {"tests/test_a.py": 300.0, "tests/test_b.py": 100.0}
    files = [
        "tests/test_a.py",
        "tests/test_b.py",
        "tests/test_new.py",
        "tests/test_other.py",
    ]
    parts = shard.assign_shards(files, durations, 2)
    assert sorted(parts[0] + parts[1]) == files
    assert parts[0] == ["tests/test_a.py"]


def _load_select_module() -> types.ModuleType:
    path = REPO_ROOT / "scripts" / "ci" / "select_jobs.py"
    spec = importlib.util.spec_from_file_location("select_jobs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ci_job_selection_runs_everything_unless_change_is_narrow() -> None:
    """Only documentation and test-only pull requests skip job groups."""
    sel = _load_select_module()
    all_groups = {
        "rust": True,
        "python": True,
        "engine_runs": True,
        "frozen_gates": False,
    }
    all_with_frozen = {
        "rust": True,
        "python": True,
        "engine_runs": True,
        "frozen_gates": True,
    }
    nothing = {
        "rust": False,
        "python": False,
        "engine_runs": False,
        "frozen_gates": False,
    }

    # A push to main or a manual t0 run runs rust/python/engine_runs;
    # t1 adds frozen_gates.
    assert sel.select(["docs/index.md"], "push") == all_groups
    assert sel.select(["docs/index.md"], "workflow_dispatch") == all_groups
    assert (
        sel.select(["docs/index.md"], "workflow_dispatch", tier="t1")
        == all_with_frozen
    )
    # An empty PR diff is treated as unknown and enables frozen_gates.
    assert sel.select([], "pull_request") == all_with_frozen

    # Workspace, build, frozen-crate, and shared-crate changes enable
    # frozen_gates.
    for path in (
        "crates/spyres-py/src/lib.rs",
        "crates/spyres-star/Cargo.toml",
        "crates/spyres-star/src/hydro/vars.rs",
        "crates/spyres-runner/src/lib.rs",
        "crates/spyres-next-engine/Cargo.toml",
        "crates/spyres-next-engine/build.rs",
        "crates/spyres-math/tests/math/routing_governance.rs",
        ".claude/rules/verification-and-governance.md",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "clippy.toml",
        ".clippy.toml",
        ".cargo/config.toml",
        "pyproject.toml",
        "build.rs",
        ".github/workflows/ci.yml",
        "scripts/ci/select_jobs.py",
        "scripts/ci/check_freeze.py",
    ):
        assert sel.select([path, "docs/index.md"], "pull_request") == (
            all_with_frozen
        ), path

    # Other non-narrow paths run rust/python/engine_runs without frozen_gates.
    for path in (
        "src/spyres/cli.py",
        "benchmarks/history_harness/known_gaps.toml",
        "benchmarks/fortran_mesa/oracle_suites.toml",
        "benchmarks/fortran_mesa/new_oracle/Makefile",
        "scripts/mesa_reference/run_all_oracles.py",
        "benchmarks/migration_map/controls.toml",
        "benchmarks/migration_map_evidence_allowlist.toml",
        "tests/fixtures/zams.mod",
        "tests/conftest.txt",
        "crates/spyres-math/tests/data/binary128_vectors.tsv",
    ):
        assert sel.select([path, "docs/index.md"], "pull_request") == (
            all_groups
        ), path

    assert (
        sel.select(
            ["docs/index.md", "notes/SCOPE.md", "README.md", "mkdocs.yml"],
            "pull_request",
        )
        == nothing
    )
    assert sel.select(["tests/physics/test_bench.py"], "pull_request") == {
        "rust": False,
        "python": True,
        "engine_runs": False,
        "frozen_gates": False,
    }
    assert sel.select(
        ["tests/wheel/test_user_mesa_wheel.py"], "pull_request"
    ) == {
        "rust": False,
        "python": True,
        "engine_runs": False,
        "frozen_gates": False,
    }
    assert sel.select(
        ["crates/spyres-star/tests/rsp/rsp2.rs", "README.md"],
        "pull_request",
    ) == {
        "rust": True,
        "python": False,
        "engine_runs": False,
        "frozen_gates": False,
    }
    assert sel.select(
        ["crates/spyres-star/tests/rsp/rsp2.rs", "tests/unit/test_x.py"],
        "pull_request",
    ) == {
        "rust": True,
        "python": True,
        "engine_runs": False,
        "frozen_gates": False,
    }


def test_ci_job_selection_skips_python_for_rust_source_except_on_trains() -> (
    None
):
    """Non-frozen Rust source skips Python, except on train PRs (#81)."""
    sel = _load_select_module()
    all_groups = {
        "rust": True,
        "python": True,
        "engine_runs": True,
        "frozen_gates": False,
    }
    all_with_frozen = {
        "rust": True,
        "python": True,
        "engine_runs": True,
        "frozen_gates": True,
    }
    next_rust_only = ["crates/spyres-next-engine/src/lib.rs", "README.md"]
    assert sel.select(next_rust_only, "pull_request") == {
        "rust": True,
        "python": False,
        "engine_runs": True,
        "frozen_gates": False,
    }
    assert (
        sel.select(next_rust_only, "pull_request", train=True)
        == all_with_frozen
    )
    assert sel.select(next_rust_only, "push") == all_groups
    with_py = [*next_rust_only, "src/spyres/cli.py"]
    assert sel.select(with_py, "pull_request") == all_groups

    frozen_rust_only = ["crates/spyres-star/src/hydro/vars.rs", "README.md"]
    assert sel.select(frozen_rust_only, "pull_request") == all_with_frozen


def _load_cargo_shard_module() -> types.ModuleType:
    path = REPO_ROOT / "scripts" / "ci" / "cargo_test_shard.py"
    spec = importlib.util.spec_from_file_location("cargo_test_shard", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ci_cargo_shards_partition_every_test_target() -> None:
    """Each Rust test target, or test of a split binary, is in one shard."""
    shard = _load_cargo_shard_module()
    for package in (
        "spyres-star",
        "spyres-binary",
        "spyres-astero",
        "spyres-gyre",
        "spyres-runner",
    ):
        targets = shard.discover_targets(package, REPO_ROOT)
        tests_dir = REPO_ROOT / "crates" / package / "tests"
        on_disk = {p.stem for p in tests_dir.glob("*.rs")} | {
            p.parent.name for p in tests_dir.glob("*/main.rs")
        }
        assert set(targets) == on_disk | {shard.LIB, shard.DOC}
        split = {
            t: [f"mod_a::case_{i}" for i in range(7)]
            for t in targets
            if (package, t) in shard.SPLIT_BY_TEST
        }
        expected = {t for t in targets if t not in split} | {
            f"{t}::{name}" for t, names in split.items() for name in names
        }
        for total in (1, 2, 3, 5):
            shards = shard.plan(package, targets, split, {}, total)
            assert len(shards) == total
            flat = [u for s in shards for u in s]
            assert len(flat) == len(set(flat))
            assert set(flat) == expected
    # Filtering all tests out of a split binary via `--skip` produces no units.
    empty_split: dict[str, list[str]] = {
        t: []
        for t in shard.discover_targets("spyres-gyre", REPO_ROOT)
        if ("spyres-gyre", t) in shard.SPLIT_BY_TEST
    }
    gyre_shards = shard.plan(
        "spyres-gyre",
        shard.discover_targets("spyres-gyre", REPO_ROOT),
        empty_split,
        {},
        2,
    )
    assert len(gyre_shards) == 2
    assert {u for s in gyre_shards for u in s} == (
        set(shard.discover_targets("spyres-gyre", REPO_ROOT)) - {"gyre"}
    )
    # Every split binary named in the script exists.
    for package, target in shard.SPLIT_BY_TEST:
        tests_dir = REPO_ROOT / "crates" / package / "tests"
        assert (tests_dir / f"{target}.rs").is_file() or (
            tests_dir / target / "main.rs"
        ).is_file()
    # The assignment does not depend on dictionary order.
    weights = {"a": 3.0, "b": 3.0, "c": 1.0, "d": 1.0}
    assert shard.assign(weights, 2) == shard.assign(
        dict(reversed(list(weights.items()))), 2
    )


def test_ci_python_coverage_shards_include_history_harness() -> None:
    """Coverage mode partitions ``test_history_harness.py`` with no dupes."""
    shard = _load_shard_module()
    cov_files = shard.discover_test_files(
        REPO_ROOT, include_history_harness=True
    )
    assert "tests/harness/test_history_harness.py" in cov_files
    assert "tests/wheel/test_user_mesa_wheel.py" not in cov_files

    seen: list[str] = []
    for index in range(1, 5):
        targets = shard.shard_targets(index, 4, include_history_harness=True)
        assert ("src" in targets) == (index == 1)
        seen.extend(t for t in targets if t != "src")
    assert sorted(seen) == cov_files
    assert len(seen) == len(set(seen))


def test_merge_lcov_writes_json_summary_and_merged_lcov(
    tmp_path: pathlib.Path,
) -> None:
    """`merge_lcov` unions DA counts and optionally emits a merged LCOV file."""
    path = REPO_ROOT / "scripts" / "dashboard" / "merge_lcov.py"
    spec = importlib.util.spec_from_file_location("merge_lcov", path)
    assert spec is not None and spec.loader is not None
    merge_lcov = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(merge_lcov)

    lcov_a = tmp_path / "a.lcov"
    lcov_b = tmp_path / "b.lcov"
    lcov_a.write_text(
        "TN:\nSF:/repo/crates/spyres-math/src/lib.rs\n"
        "DA:10,0\nDA:11,3\nend_of_record\n",
        encoding="utf-8",
    )
    lcov_b.write_text(
        "TN:\nSF:/repo/crates/spyres-math/src/lib.rs\n"
        "DA:10,2\nDA:12,0\nend_of_record\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "out" / "rust_cov.json"
    out_lcov = tmp_path / "out" / "rust_merged.lcov"
    rc = merge_lcov.main(
        [
            "--out",
            str(out_json),
            "--lcov-out",
            str(out_lcov),
            str(lcov_a),
            str(lcov_b),
        ]
    )
    assert rc == 0
    lcov_text = out_lcov.read_text(encoding="utf-8")
    assert "SF:/repo/crates/spyres-math/src/lib.rs" in lcov_text
    assert "DA:10,2\nDA:11,3\nDA:12,0\nLF:3\nLH:2\nend_of_record" in lcov_text


def test_merge_lcov_excludes_rust_test_only_files_by_default(
    tmp_path: pathlib.Path,
) -> None:
    """`merge_lcov` drops test-only Rust modules by default (#345)."""
    import json

    path = REPO_ROOT / "scripts" / "dashboard" / "merge_lcov.py"
    spec = importlib.util.spec_from_file_location("merge_lcov", path)
    assert spec is not None and spec.loader is not None
    merge_lcov = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(merge_lcov)

    lcov = tmp_path / "mixed.lcov"
    lcov.write_text(
        "".join(
            [
                "TN:\nSF:/repo/crates/spyres-star/src/solver/test_partials.rs\nDA:1,1\nend_of_record\n",
                "TN:\nSF:/repo/crates/spyres-binary/src/work/binary_test_suite_extras.rs\nDA:1,1\nend_of_record\n",
                "TN:\nSF:/repo/crates/spyres-star/src/unit_tests/micro_net.rs\nDA:1,1\nend_of_record\n",
                "TN:\nSF:/repo/crates/spyres-star/src/unit_tests/inline/evolve.rs\nDA:1,1\nend_of_record\n",
                "TN:\nSF:/repo/crates/spyres-astero/src/search/driver/tests.rs\nDA:1,1\nend_of_record\n",
                "TN:\nSF:/repo/crates/spyres-py/src/star/extras_tests.rs\nDA:1,1\nend_of_record\n",
            ]
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "rust_cov.json"
    out_lcov = tmp_path / "rust_merged.lcov"
    rc = merge_lcov.main(
        ["--out", str(out_json), "--lcov-out", str(out_lcov), str(lcov)]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    kept = [f["filename"] for f in payload["data"][0]["files"]]
    assert kept == [
        "/repo/crates/spyres-binary/src/work/binary_test_suite_extras.rs",
        "/repo/crates/spyres-star/src/solver/test_partials.rs",
    ]
    merged_text = out_lcov.read_text(encoding="utf-8")
    assert "unit_tests" not in merged_text
    assert "driver/tests.rs" not in merged_text
    assert "extras_tests.rs" not in merged_text
    assert "solver/test_partials.rs" in merged_text
    assert "binary_test_suite_extras.rs" in merged_text

    out_all_json = tmp_path / "rust_all.json"
    rc_all = merge_lcov.main(
        ["--include-tests", "--out", str(out_all_json), str(lcov)]
    )
    assert rc_all == 0
    all_files = json.loads(out_all_json.read_text(encoding="utf-8"))["data"][0][
        "files"
    ]
    assert len(all_files) == 6


def test_dashboard_workflow_shards_and_main_branch_guards() -> None:
    """Coverage workflow keeps >= 120m shard timeouts and guards main pushes."""
    wf = (REPO_ROOT / ".github" / "workflows" / "dashboard.yml").read_text(
        encoding="utf-8"
    )
    assert "timeout-minutes: 150" in wf
    assert "timeout-minutes: 120" in wf
    assert "star 6/6" in wf
    assert "binary 4/4" in wf
    assert "gyre 6/6" in wf
    assert "coverage-python-shard:" in wf
    assert "shard: [1, 2, 3, 4]" in wf
    assert "--lcov-out" in wf
    assert "--repo-root" in wf
    assert "--exclude-crate spyres-py" in wf
    assert "case_coverage_mode:" in wf
    assert "coverage-case-plan:" in wf
    assert "coverage-case-build:" in wf
    assert "coverage-case-shard:" in wf
    assert "coverage-rust-with-cases:" in wf
    assert wf.count("refs/heads/main") >= 4


def test_merge_lcov_strips_cfg_test_ranges_and_normalizes_repo_root(
    tmp_path: pathlib.Path,
) -> None:
    """Strip inline ``#[cfg(test)]`` items while retaining production lines."""
    import json

    path = REPO_ROOT / "scripts" / "dashboard" / "merge_lcov.py"
    spec = importlib.util.spec_from_file_location("merge_lcov", path)
    assert spec is not None and spec.loader is not None
    merge_lcov = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(merge_lcov)

    repo = tmp_path / "repo"
    rs_rel = pathlib.Path("crates/spyres-demo/src/engine.rs")
    rs_file = repo / rs_rel
    rs_file.parent.mkdir(parents=True)
    # Mix production code with raw identifiers, lifetimes, comments with
    # braces, #[cfg(test)] statements, inline #[cfg(test)] helper + mod tests,
    # and #[cfg(not(test))].
    rs_src = "\n".join(
        [
            "pub fn live<'a>(r#type: &'a str) -> usize {",  # 1
            "    // Comment with } and #[cfg(test)] mod fake {",  # 2
            "    /* nested /* } */ #[cfg(test)] block */",  # 3
            '    let s = r#"#[cfg(test)] { } "#;',  # 4
            "    let c = '}';",  # 5
            "    #[cfg(test)]",  # 6
            "    mark_hit();",  # 7
            "    r#type.len() + s.len() + c.len_utf8()",  # 8
            "}",  # 9
            "#[cfg(not(test))]",  # 10
            "pub fn prod_only() -> i32 { 7 }",  # 11
            "#[cfg(test)]",  # 12
            "#[allow(clippy::all)]",  # 13
            "mod tests {",  # 14
            "    #[test]",  # 15
            "    fn checks_braces() {",  # 16
            '        let x = "}";',  # 17
            "        assert!(!x.is_empty());",  # 18
            "    }",  # 19
            "}",  # 20
            "pub fn trailing_prod() -> i32 { 9 }",  # 21
        ]
    )
    rs_file.write_text(rs_src + "\n", encoding="utf-8")

    excluded = merge_lcov.cfg_test_line_ranges(rs_src)
    assert excluded == frozenset({6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 20})

    lcov_unit = tmp_path / "unit.lcov"
    lcov_unit.write_text(
        "\n".join(
            [
                "TN:",
                "SF:/runner/a/crates/spyres-demo/src/engine.rs",
                "DA:1,1",
                "DA:4,1",
                "DA:7,5",
                "DA:8,0",
                "DA:11,1",
                "DA:18,9",
                "DA:21,0",
                "end_of_record",
                "TN:",
                "SF:/runner/a/crates/spyres-py/src/lib.rs",
                "DA:10,0",
                "end_of_record",
                "",
            ]
        ),
        encoding="utf-8",
    )
    lcov_cases = tmp_path / "cases.lcov"
    lcov_cases.write_text(
        "\n".join(
            [
                "TN:",
                "SF:/runner/b/crates/spyres-demo/src/engine.rs",
                "DA:8,3",
                "DA:21,2",
                "end_of_record",
                "",
            ]
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "merged.json"
    out_lcov = tmp_path / "merged.lcov"
    rc = merge_lcov.main(
        [
            "--repo-root",
            str(repo),
            "--exclude-crate",
            "spyres-py",
            "--out",
            str(out_json),
            "--lcov-out",
            str(out_lcov),
            str(lcov_unit),
            str(lcov_cases),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    files = payload["data"][0]["files"]
    assert len(files) == 1
    assert files[0]["filename"] == f"{repo.resolve().as_posix()}/{rs_rel}"
    # Production lines kept: 1, 4, 8, 11, 21 (line 8 + 21 covered by case LCOV).
    assert files[0]["summary"]["lines"] == {"count": 5, "covered": 5}


def _load_merge_lcov_module() -> object:
    """Load ``scripts/dashboard/merge_lcov.py`` directly for unit tests."""
    path = REPO_ROOT / "scripts" / "dashboard" / "merge_lcov.py"
    spec = importlib.util.spec_from_file_location("merge_lcov", path)
    assert spec is not None and spec.loader is not None
    merge_lcov = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(merge_lcov)
    return merge_lcov


def test_cfg_test_line_ranges_ignores_raw_strings_and_nested_comments() -> None:
    """Lexer ignores ``#[cfg(test)]`` inside raw strings and nested comments."""
    merge_lcov = _load_merge_lcov_module()
    src = "\n".join(
        [
            "pub fn keep_me<'a, 'b>(x: &'a str, _y: &'b str) -> usize {",
            "    let q = '\"';",
            "    let esc = '\\'';",
            '    let r0 = r#"#[cfg(test)] fn fake_raw() {}"#;',
            '    let r2 = r##"still "# #[cfg(test)] { }"##;',
            '    let br = br#"#[cfg(test)] mod raw_bytes;"#;',
            '    let cr = cr#"#[cfg(test)] mod raw_c;"#;',
            "    /* outer /* #[cfg(test)] fn nested() {} */ comment */",
            "    x.len() + usize::from(q == esc) + r0.len() + r2.len()"
            " + br.len() + cr.len()",
            "}",
        ]
    )
    assert merge_lcov.cfg_test_line_ranges(src) == frozenset()  # type: ignore[attr-defined]


def test_cfg_test_line_ranges_keeps_non_test_only_cfg_attributes() -> None:
    """``cfg_attr``, ``any(test, feat)``, and ``not(test)`` stay in prod."""
    merge_lcov = _load_merge_lcov_module()
    src = "\n".join(
        [
            "#[cfg_attr(test, derive(Debug))]",
            "pub struct ProdAttrKept { pub v: i32 }",
            '#[cfg(any(test, feature = "extra"))]',
            "pub fn kept_feature_or_test() -> i32 { 1 }",
            "#[cfg(all(not(test), unix))]",
            "pub fn kept_not_test() -> i32 { 2 }",
        ]
    )
    assert merge_lcov.cfg_test_line_ranges(src) == frozenset()  # type: ignore[attr-defined]


def test_cfg_test_line_ranges_strips_multiline_all_any_and_impl_blocks() -> (
    None
):
    """Balanced attribute parser strips ``all(test,..)`` and ``any(test)``."""
    merge_lcov = _load_merge_lcov_module()
    src = "\n".join(
        [
            "#[cfg(all(test, unix))]",  # 1
            "impl ProdStruct {",  # 2
            "    fn check_impl(&self) -> bool { true }",  # 3
            "}",  # 4
            "#[cfg(",  # 5
            "    all(",  # 6
            "        unix,",  # 7
            "        test",  # 8
            "    )",  # 9
            ")]",  # 10
            "fn helper_only_in_test() -> i32 { 3 }",  # 11
            "#[cfg(any(test))]",  # 12
            "pub(crate) mod test_helpers;",  # 13
            "#[cfg(test)]",  # 14
            "pub fn trailing_test_fn() -> i32 { 4 }",  # 15
        ]
    )
    assert merge_lcov.cfg_test_line_ranges(src) == frozenset(range(1, 16))  # type: ignore[attr-defined]


def _setup_external_test_mod_fixture(
    tmp_path: pathlib.Path,
) -> tuple[
    object, pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path
]:
    """Create minimal fake crate + LCOV with one external #[cfg(test)] mod."""
    merge_lcov = _load_merge_lcov_module()
    repo = tmp_path / "repo"
    src_dir = repo / "crates" / "spyres-demo" / "src"
    src_dir.mkdir(parents=True)
    lib_rs = src_dir / "lib.rs"
    helper_rs = src_dir / "test_helpers.rs"
    prod_rs = src_dir / "prod.rs"

    lib_src = "\n".join(
        [
            "pub fn prod_fn() -> i32 { 1 }",
            "#[cfg(any(test))]",
            "pub(crate) mod test_helpers;",
        ]
    )
    lib_rs.write_text(lib_src + "\n", encoding="utf-8")
    helper_rs.write_text("pub fn helper() -> i32 { 7 }\n", encoding="utf-8")
    prod_rs.write_text("pub fn prod() -> i32 { 8 }\n", encoding="utf-8")

    lcov = tmp_path / "cov.lcov"
    lcov.write_text(
        "\n".join(
            [
                f"TN:\nSF:{lib_rs}\nDA:1,1\nDA:3,0\nend_of_record",
                f"TN:\nSF:{helper_rs}\nDA:1,0\nend_of_record",
                f"TN:\nSF:{prod_rs}\nDA:1,1\nend_of_record",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return merge_lcov, repo, lib_rs, helper_rs, prod_rs, lcov


def test_cfg_test_external_modules_detects_test_helper_and_skips_prod(
    tmp_path: pathlib.Path,
) -> None:
    """``cfg_test_external_modules`` resolves test helper mod but not prod."""
    merge_lcov, _, lib_rs, helper_rs, prod_rs, _ = (
        _setup_external_test_mod_fixture(tmp_path)
    )
    ext_files, _ = merge_lcov.cfg_test_external_modules(  # type: ignore[attr-defined]
        lib_rs.read_text(encoding="utf-8"), lib_rs
    )
    assert helper_rs.resolve() in ext_files
    assert prod_rs.resolve() not in ext_files


def test_merge_lcov_default_mode_drops_external_test_module(
    tmp_path: pathlib.Path,
) -> None:
    """Default ``merge_lcov`` omits external ``#[cfg(test)] mod`` files."""
    import json

    merge_lcov, repo, _, _, _, lcov = _setup_external_test_mod_fixture(tmp_path)
    out_json = tmp_path / "out.json"
    rc = merge_lcov.main(  # type: ignore[attr-defined]
        ["--repo-root", str(repo), "--out", str(out_json), str(lcov)]
    )
    assert rc == 0
    by_name = {
        pathlib.Path(row["filename"]).name: row["summary"]["lines"]
        for row in json.loads(out_json.read_text(encoding="utf-8"))["data"][0][
            "files"
        ]
    }
    assert by_name == {
        "lib.rs": {"count": 1, "covered": 1},
        "prod.rs": {"count": 1, "covered": 1},
    }


def test_merge_lcov_with_include_tests_retains_external_test_module(
    tmp_path: pathlib.Path,
) -> None:
    """``--include-tests`` keeps external test module files in LCOV output."""
    import json

    merge_lcov, _, _, _, _, lcov = _setup_external_test_mod_fixture(tmp_path)
    out_inc = tmp_path / "out_inc.json"
    assert (
        merge_lcov.main(["--include-tests", "--out", str(out_inc), str(lcov)])  # type: ignore[attr-defined]
        == 0
    )
    inc_names = {
        pathlib.Path(row["filename"]).name
        for row in json.loads(out_inc.read_text(encoding="utf-8"))["data"][0][
            "files"
        ]
    }
    assert inc_names == {"lib.rs", "prod.rs", "test_helpers.rs"}


def test_case_coverage_plan_validates_short_cases_and_partitions() -> None:
    """`case_coverage_plan` validates short cases and balances shards."""
    import tomllib

    path = REPO_ROOT / "scripts" / "dashboard" / "case_coverage_plan.py"
    spec = importlib.util.spec_from_file_location("case_coverage_plan", path)
    assert spec is not None and spec.loader is not None
    plan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)

    manifest = tomllib.loads(
        (
            REPO_ROOT / "benchmarks" / "history_harness" / "case_manifest.toml"
        ).read_text(encoding="utf-8")
    )
    valid = {f"{c['suite']}/{c['case']}" for c in manifest["cases"]}
    assert set(plan.SHORT_CASES) <= valid
    assert len(plan.SHORT_CASES) == 16

    shards = [
        plan.harness_args_for_shard("short", i, 4, REPO_ROOT)
        for i in range(1, 5)
    ]
    assigned: list[str] = []
    for args in shards:
        assert "--numerics-mode" in args and "strict" in args
        assert "--step-cap-factor" in args
        cases_idx = args.index("--cases")
        flags_idx = args.index("--numerics-mode")
        shard_cases = args[cases_idx + 1 : flags_idx]
        assert shard_cases
        assigned.extend(shard_cases)
    assert sorted(assigned) == sorted(plan.SHORT_CASES)

    canary_args = plan.harness_args_for_shard("canary", 2, 8, REPO_ROOT)
    assert canary_args[:6] == [
        "--preset",
        "canary",
        "--canary-max-sec",
        "600",
        "--shard",
        "2/8",
    ]
    all_args = plan.harness_args_for_shard("all", 3, 16, REPO_ROOT)
    assert all_args[:4] == ["--preset", "all", "--shard", "3/16"]
    assert plan.cases_count_for_mode("all", REPO_ROOT) == len(valid)
    assert plan.cases_count_for_mode("short", REPO_ROOT) == 16


def test_wheel_tests_ignored_unless_env_or_target_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain ``pytest`` skips collecting ``tests/wheel`` without test skips."""
    wheel_nodeid = (
        "tests/wheel/test_user_mesa_wheel.py::"
        "test_built_wheel_runs_user_mesa_directory_without_dev_extra"
    )
    shard_nodeid = (
        "tests/unit/test_ci_shards.py::"
        "test_ci_python_shards_partition_every_collected_test_file"
    )

    def _collect(
        *args: str, wheel_path: str | None
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        if wheel_path is None:
            env.pop("SPYRES_WHEEL_PATH", None)
        else:
            env["SPYRES_WHEEL_PATH"] = wheel_path
        return subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", *args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    # Plain `pytest` discovery via testpaths ignores `tests/wheel` when
    # `SPYRES_WHEEL_PATH` is unset, emitting zero skipped tests.
    plain = _collect(
        "-o",
        "testpaths=tests/unit/test_ci_shards.py tests/wheel",
        wheel_path=None,
    )
    assert plain.returncode == 0, plain.stderr
    assert shard_nodeid in plain.stdout
    assert "tests/wheel/" not in plain.stdout
    assert "skipped" not in plain.stdout + plain.stderr

    # Setting `SPYRES_WHEEL_PATH` enables collection under `testpaths`.
    with_env = _collect(
        "-o",
        "testpaths=tests/unit/test_ci_shards.py tests/wheel",
        wheel_path=str(REPO_ROOT / "dist" / "spyres-0.0.0-py3-none-any.whl"),
    )
    assert with_env.returncode == 0, with_env.stderr
    assert shard_nodeid in with_env.stdout
    assert wheel_nodeid in with_env.stdout

    # Targeting `tests/wheel/...` explicitly collects it even without the env
    # var so `_resolve_wheel_path()` still fails loudly when run directly.
    explicit = _collect("tests/wheel/test_user_mesa_wheel.py", wheel_path=None)
    assert explicit.returncode == 0, explicit.stderr
    assert wheel_nodeid in explicit.stdout

    wheel_path = REPO_ROOT / "tests" / "wheel" / "test_user_mesa_wheel.py"
    spec = importlib.util.spec_from_file_location(
        "test_user_mesa_wheel", wheel_path
    )
    assert spec is not None and spec.loader is not None
    wheel_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wheel_mod)
    monkeypatch.delenv("SPYRES_WHEEL_PATH", raising=False)
    with pytest.raises(RuntimeError, match="SPYRES_WHEEL_PATH is required"):
        wheel_mod._resolve_wheel_path()


def _load_export_shard_lcov_module() -> types.ModuleType:
    """Load ``scripts/dashboard/export_shard_lcov.py`` directly for tests."""
    path = REPO_ROOT / "scripts" / "dashboard" / "export_shard_lcov.py"
    spec = importlib.util.spec_from_file_location("export_shard_lcov", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_fake_elf(
    path: pathlib.Path,
    *,
    covmap: bool = True,
    executable: bool = True,
    elf: bool = True,
) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = bytearray(b"\x7fELF" if elf else b"TEXT")
    payload.extend(b"\x00" * 32)
    if covmap:
        payload.extend(b"__llvm_covmap\x00")
    path.write_bytes(bytes(payload))
    path.chmod(0o755 if executable else 0o644)
    return path


def test_export_shard_lcov_discovers_and_cleans_workspace_binaries(
    tmp_path: pathlib.Path,
) -> None:
    """Discovery picks instrumented workspace binaries and cleans stale ones."""
    mod = _load_export_shard_lcov_module()
    repo = tmp_path / "repo"
    (repo / "crates" / "spyres-autodiff").mkdir(parents=True)
    (repo / "crates" / "spyres-autodiff" / "Cargo.toml").write_text(
        '[package]\nname = "spyres-autodiff"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (repo / "crates" / "spyres-py").mkdir(parents=True)
    (repo / "crates" / "spyres-py" / "Cargo.toml").write_text(
        '[package]\nname = "spyres-py"\nversion = "0.1.0"\n'
        '[lib]\nname = "_rust"\n',
        encoding="utf-8",
    )
    build_dir = tmp_path / "target"
    v2_keep = _write_fake_elf(
        build_dir
        / "ci"
        / "build"
        / "spyres-autodiff"
        / "aaaa1111"
        / "out"
        / "autodiff-aaaa1111"
    )
    v1_keep = _write_fake_elf(
        build_dir / "ci" / "deps" / "spyres_autodiff-bbbb2222"
    )
    # Ignored artifacts: excluded crate, third-party dep, build script, .so,
    # non-executable, uninstrumented, and non-ELF files.
    py_v2 = _write_fake_elf(
        build_dir
        / "ci"
        / "build"
        / "spyres-py"
        / "cccc3333"
        / "out"
        / "_rust-cccc3333"
    )
    py_v1 = _write_fake_elf(build_dir / "ci" / "deps" / "_rust-cccc3333")
    third_party = _write_fake_elf(
        build_dir / "ci" / "build" / "serde" / "dddd4444" / "out" / "b-dddd4444"
    )
    third_party_dep = _write_fake_elf(
        build_dir / "ci" / "deps" / "other_crate-eeee5555"
    )
    build_script = _write_fake_elf(
        build_dir
        / "ci"
        / "build"
        / "spyres-autodiff"
        / "ffff6666"
        / "out"
        / "build_script_build"
    )
    shared_obj = _write_fake_elf(
        build_dir
        / "ci"
        / "build"
        / "spyres-autodiff"
        / "11112222"
        / "out"
        / "libfoo.so"
    )
    no_covmap = _write_fake_elf(
        build_dir
        / "ci"
        / "build"
        / "spyres-autodiff"
        / "33334444"
        / "out"
        / "plain-33334444",
        covmap=False,
    )
    not_exec = _write_fake_elf(
        build_dir
        / "ci"
        / "build"
        / "spyres-autodiff"
        / "55556666"
        / "out"
        / "libhelper.a",
        executable=False,
    )
    not_elf = _write_fake_elf(
        build_dir
        / "ci"
        / "build"
        / "spyres-autodiff"
        / "77778888"
        / "out"
        / "script-77778888",
        elf=False,
    )

    found = mod.discover_instrumented_executables(
        build_dir,
        "ci",
        repo_root=repo,
        exclude_crates=frozenset({"spyres-py"}),
    )
    assert [p.resolve() for p in found] == sorted(
        [v2_keep.resolve(), v1_keep.resolve()],
        key=str,
    )

    rc = mod.cmd_clean_stale(
        build_dir,
        "ci",
        repo_root=repo,
        exclude_crates=frozenset({"spyres-py"}),
    )
    assert rc == 0
    assert not v2_keep.exists()
    assert not v1_keep.exists()
    for preserved in (
        py_v2,
        py_v1,
        third_party,
        third_party_dep,
        build_script,
        shared_obj,
        no_covmap,
        not_exec,
        not_elf,
    ):
        assert preserved.exists()


def test_export_shard_lcov_exports_per_binary_and_unions_hits(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each executable is exported separately and unioned via ``merge_lcov``."""
    mod = _load_export_shard_lcov_module()
    repo = tmp_path / "repo"
    src_file = repo / "crates" / "spyres-autodiff" / "src" / "order3_gen.rs"
    src_file.parent.mkdir(parents=True)
    src_file.write_text(
        "pub fn f() -> f64 {\n    1.0\n}\n"
        "#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n",
        encoding="utf-8",
    )
    (repo / "crates" / "spyres-autodiff" / "Cargo.toml").write_text(
        '[package]\nname = "spyres-autodiff"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    target_dir = tmp_path / "target"
    profraw = target_dir / "shard-1.profraw"
    profraw.parent.mkdir(parents=True)
    profraw.write_bytes(b"raw")

    bin_a = _write_fake_elf(
        target_dir
        / "ci"
        / "build"
        / "spyres-autodiff"
        / "1111aaaa"
        / "out"
        / "autodiff-1111aaaa"
    )
    bin_b = _write_fake_elf(
        target_dir
        / "ci"
        / "build"
        / "spyres-turb"
        / "2222bbbb"
        / "out"
        / "turb-2222bbbb"
    )

    llvm_profdata = tmp_path / "llvm-profdata"
    llvm_cov = tmp_path / "llvm-cov"
    _write_fake_elf(llvm_profdata, covmap=False)
    _write_fake_elf(llvm_cov, covmap=False)
    monkeypatch.setenv("LLVM_PROFDATA", str(llvm_profdata))
    monkeypatch.setenv("LLVM_COV", str(llvm_cov))

    calls: list[list[str]] = []

    def fake_run(
        cmd: list[str],
        *,
        check: bool = False,
        stdout: object = None,
    ) -> subprocess.CompletedProcess[str]:
        assert check is True
        calls.append(list(cmd))
        if cmd[0] == str(llvm_profdata):
            out_idx = cmd.index("-o") + 1
            pathlib.Path(cmd[out_idx]).write_bytes(b"profdata")
        elif cmd[0] == str(llvm_cov):
            # Exactly one executable object per `llvm-cov export` invocation.
            assert cmd[-1] in {str(bin_a), str(bin_b)}
            hits = "18" if cmd[-1] == str(bin_a) else "0"
            assert stdout is not None and hasattr(stdout, "write")
            stdout.write(
                f"TN:\nSF:{src_file}\n"
                f"DA:1,{hits}\nDA:2,{hits}\nDA:5,1\n"
                "end_of_record\n"
                "TN:\nSF:/opt/toolchain/lib/rustlib/src/rust/library/std/src/mod.rs\n"
                "DA:1,5\n"
                "end_of_record\n"
            )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    out_lcov = tmp_path / "out" / "shard.lcov"
    rc = mod.cmd_export(
        repo_root=repo,
        target_dir=target_dir,
        build_dir=target_dir,
        profile="ci",
        out_lcov=out_lcov,
    )
    assert rc == 0
    # 1 llvm-profdata merge + 2 separate llvm-cov export calls (never combined).
    assert len(calls) == 3
    assert calls[0][0] == str(llvm_profdata)
    assert [c[-1] for c in calls[1:]] == sorted([str(bin_a), str(bin_b)])
    assert r"/\.rustup/" in mod.DEFAULT_IGNORE_FILENAME_REGEX
    assert r"/lib/rustlib/" in mod.DEFAULT_IGNORE_FILENAME_REGEX
    exported = out_lcov.read_text(encoding="utf-8")
    # Positive hit from `autodiff` wins; #[cfg(test)] and sysroot stripped.
    assert "DA:1,18\n" in exported
    assert "DA:2,18\n" in exported
    assert "DA:5," not in exported
    assert "lib/rustlib" not in exported


def test_export_shard_lcov_fails_closed_when_profraw_or_binaries_missing(
    tmp_path: pathlib.Path,
) -> None:
    """Export raises explicitly when profraws or executables are absent."""
    mod = _load_export_shard_lcov_module()
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    with pytest.raises(RuntimeError, match=r"No \.profraw files"):
        mod.cmd_export(
            repo_root=tmp_path,
            target_dir=target_dir,
            build_dir=target_dir,
            profile="ci",
            out_lcov=tmp_path / "out.lcov",
        )
    (target_dir / "a.profraw").write_bytes(b"raw")
    with pytest.raises(RuntimeError, match="No instrumented workspace"):
        mod.cmd_export(
            repo_root=tmp_path,
            target_dir=target_dir,
            build_dir=target_dir,
            profile="ci",
            out_lcov=tmp_path / "out.lcov",
        )


def test_run_coverage_sh_uses_per_binary_lcov_helper() -> None:
    """`run_coverage.sh` cleans stale binaries and exports per binary."""
    script = (
        REPO_ROOT / "scripts" / "dashboard" / "run_coverage.sh"
    ).read_text(encoding="utf-8")
    assert "export_shard_lcov.py clean-stale" in script
    assert "export_shard_lcov.py export" in script
    assert "cargo llvm-cov report" not in script
