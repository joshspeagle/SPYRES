# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the MESA 26.4.1 port manifest and dashboard (`#174`)."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import subprocess

import pytest

from spyres.data import fetch
from spyres.testing.compare import declared_artifacts, history_types
from spyres.testing.dashboard import (
    _collect,
    _coverage,
    _overview,
    _render,
    dashboard,
)
from spyres.testing.harness import (
    _case_verdict,
    _step_gate,
    _verdict_types,
    case_manifest,
    report_json,
)
from spyres.testing.inventory import (
    _oracle_provenance,
    _port_parsers,
    port_manifest,
    routine_table,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _has_non_comment_data_rows(path: pathlib.Path) -> bool:
    if path.suffix == ".json":
        return bool(json.loads(path.read_text(encoding="utf-8")))
    # Decoded as `_oracle_provenance._ref_text` does: binary MESA outputs
    # (GYRE and ADIPLS files) are exact references too.
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return True
    return False


def test_port_manifest_matches_mesa_26_4_1() -> None:
    """Fragment port manifest must validate against MESA 26.4.1 sources."""
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    manifest = port_manifest.load_port_manifest_from_repo(REPO_ROOT)
    assert len(manifest.entries) == 1100
    errs = port_manifest.verify_port_manifest(
        manifest=manifest,
        repo_root=REPO_ROOT,
        mesa_dir=mesa_dir,
    )
    assert not errs


def test_oracle_reference_without_data_rows_is_rejected() -> None:
    """An exact-oracle reference must hold data, not only comments (#174)."""
    assert not _oracle_provenance.has_data_rows("a.tsv", "# header\n\n")
    assert not _oracle_provenance.has_data_rows("a.json", "{}")
    assert not _oracle_provenance.has_data_rows("a.json", "not json")
    assert _oracle_provenance.has_data_rows("a.tsv", "# header\nrow\t1\n")
    assert _oracle_provenance.has_data_rows("a.json", '{"k": 1}')
    refs = set().union(*routine_table.exact_references(REPO_ROOT).values())
    for rel in sorted(refs):
        path = REPO_ROOT / rel
        if path.is_file():
            assert _has_non_comment_data_rows(path), rel


def test_port_manifest_base_metadata_is_immutable() -> None:
    """Upstream metadata cannot change against the base manifest."""
    base = port_manifest.load_port_manifest_from_repo(REPO_ROOT)
    ported_entry = base.by_upstream_path()["const/public/const_def.f90"]
    assert not port_manifest.verify_port_manifest(
        base, repo_root=REPO_ROOT, base_manifest=base
    )
    tampered_lines = dataclasses.replace(
        ported_entry, upstream_lines=ported_entry.upstream_lines + 10
    )
    tampered_manifest = dataclasses.replace(
        base,
        entries=tuple(
            tampered_lines
            if e.upstream_path == ported_entry.upstream_path
            else e
            for e in base.entries
        ),
    )
    errs_tamper = port_manifest.verify_port_manifest(
        tampered_manifest,
        repo_root=REPO_ROOT,
        base_manifest=base,
    )
    assert any("upstream metadata" in e for e in errs_tamper)


def test_git_base_manifest_fragments_enforce_metadata_and_missing_error(
    tmp_path: pathlib.Path,
) -> None:
    """A git base enforces upstream metadata; a base with no manifest errors.

    A base revision that still carries the retired status and evidence keys
    loads, because base reads drop them (`#174`).
    """
    repo = tmp_path / "git_repo"
    frag_dir = repo / "benchmarks" / "dashboard" / "port_manifest"
    frag_dir.mkdir(parents=True, exist_ok=True)
    (frag_dir / "_metadata.toml").write_text(
        port_manifest.dump_port_manifest_metadata(
            1,
            port_manifest.EXPECTED_UPSTREAM_VERSION,
            port_manifest.EXPECTED_UPSTREAM_COMMIT,
            port_manifest.EXPECTED_ARCHIVE_MD5,
        ),
        encoding="utf-8",
    )
    const_entry = port_manifest.PortManifestEntry(
        upstream_path="const/public/const_def.f90",
        module="const",
        upstream_lines=42,
        upstream_sha256="a" * 64,
    )
    math_file = repo / "crates" / "spyres-math" / "src" / "lib.rs"
    math_file.parent.mkdir(parents=True, exist_ok=True)
    math_file.write_text("pub fn safe_sqrt(x: f64) -> f64 { x }\n")

    math_entry = port_manifest.PortManifestEntry(
        upstream_path="math/public/math_lib.f90",
        module="math",
        upstream_lines=100,
        upstream_sha256="b" * 64,
        spyres_files=("crates/spyres-math/src/lib.rs",),
        routine_map=(
            ("safe_sqrt", "crates/spyres-math/src/lib.rs::safe_sqrt"),
        ),
    )
    (frag_dir / "const.toml").write_text(
        port_manifest.dump_port_manifest_entries((const_entry,), "const")
        + 'status = "absent"\n',
        encoding="utf-8",
    )
    (frag_dir / "math.toml").write_text(
        port_manifest.dump_port_manifest_entries((math_entry,), "math"),
        encoding="utf-8",
    )

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    git("init", "-b", "base")
    git("config", "user.name", "Test User")
    git("config", "user.email", "test@example.com")
    git("add", ".")
    git("commit", "-m", "base fragment manifest")
    git("checkout", "-b", "feat")

    bad_math = dataclasses.replace(math_entry, upstream_lines=105)
    (frag_dir / "const.toml").write_text(
        port_manifest.dump_port_manifest_entries((const_entry,), "const"),
        encoding="utf-8",
    )
    (frag_dir / "math.toml").write_text(
        port_manifest.dump_port_manifest_entries((bad_math,), "math"),
        encoding="utf-8",
    )
    git("add", ".")
    git("commit", "-m", "metadata mutation and retired key dropped")

    base_m = dashboard._load_git_base_manifest(repo, "base")
    head_m = port_manifest.load_port_manifest_from_repo(repo)
    errs = port_manifest.verify_port_manifest(
        head_m, repo_root=repo, base_manifest=base_m
    )
    assert any("upstream metadata" in e for e in errs)

    (frag_dir / "math.toml").write_text(
        port_manifest.dump_port_manifest_entries((math_entry,), "math"),
        encoding="utf-8",
    )
    git("add", ".")
    git("commit", "-m", "restore metadata")
    base_m2 = dashboard._load_git_base_manifest(repo, "base")
    head_m2 = port_manifest.load_port_manifest_from_repo(repo)
    assert (
        port_manifest.verify_port_manifest(
            head_m2, repo_root=repo, base_manifest=base_m2
        )
        == []
    )

    empty_repo = tmp_path / "empty_git_repo"
    empty_repo.mkdir()
    subprocess.run(
        ["git", "-C", str(empty_repo), "init", "-b", "base"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(empty_repo), "config", "user.name", "Test User"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(empty_repo),
            "config",
            "user.email",
            "test@example.com",
        ],
        check=True,
        capture_output=True,
    )
    (empty_repo / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(empty_repo), "add", "."],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(empty_repo), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )
    with pytest.raises(FileNotFoundError, match="missing both"):
        dashboard._load_git_base_manifest(empty_repo, "base")


def test_dashboard_renders_and_manifest_invariants_hold() -> None:
    """The dashboard must render and the port manifest must be valid.

    The rendered pages are generated when the site is built and are not
    committed (`#1179`), so there is no committed copy to compare.
    """
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    errs = dashboard.verify_all_dashboard_invariants(
        repo_root=REPO_ROOT, mesa_dir=mesa_dir
    )
    assert not errs


def test_dashboard_overview_is_compact_and_covers_every_module() -> None:
    """The page overview stays short and names each manifest module once."""
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    data = dashboard.build_dashboard_data(REPO_ROOT, mesa_dir)
    lines = _overview.render_overview(data, _render.summarize_headline(data))
    block = "\n".join(lines)
    assert len(lines) <= 160
    for row in data["module_coverage"]["rows"]:
        mod = row["module"]
        assert sum(1 for ln in lines if ln.startswith(f"| `{mod}` | `")) == 1
    assert block.count("```mermaid") == 2
    assert "img.shields.io/badge/routines%20ported-" in block
    assert "img.shields.io/badge/exact%20MESA%20oracle-" in block
    hh = _render.summarize_headline(data)["hh_tot"]
    assert f"**{hh['passing']} / {hh['total']}**" in block
    page = _render.render_docs_page(data)
    assert page.index("## Overview") < page.index("## Detailed Tables")


def test_site_files_publish_badge_endpoints_matching_the_overview() -> None:
    """Each overview badge has a shields.io endpoint file with its value."""
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    data = dashboard.build_dashboard_data(REPO_ROOT, mesa_dir)
    files = dashboard.render_site_files(data)
    specs = _overview.badge_specs(data, _render.summarize_headline(data))
    expected_badges = 8 if "rust_with_cases" in data["coverage"] else 7
    assert len(specs) == expected_badges
    for spec in specs:
        payload = json.loads(files[f"badges/{spec.slug}.json"])
        assert payload == {
            "schemaVersion": 1,
            "label": spec.label,
            "message": spec.message,
            "color": spec.color,
        }
    assert json.loads(files[dashboard.DASHBOARD_JSON_URI]) == data
    assert dashboard.PROGRESS_PAGE_URI in files


def test_index_summary_fills_marked_block_and_rejects_missing_markers() -> None:
    """The home-page summary replaces only the marked block of index.md."""
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    data = dashboard.build_dashboard_data(REPO_ROOT, mesa_dir)
    index_text = (REPO_ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    filled = dashboard.render_index_summary(index_text, data)
    hh = _render.summarize_headline(data)["hh_tot"]
    assert f"**{hh['passing']} / {hh['total']}** end-to-end" in filled
    assert "filled in when the site is built" not in filled
    assert filled.endswith(index_text.split(_render.END_SUMMARY_MARKER)[1])
    with pytest.raises(ValueError, match="Missing markers"):
        dashboard.render_index_summary("# No markers\n", data)


def test_record_history_updates_given_file_and_replaces_same_commit(
    tmp_path: pathlib.Path,
) -> None:
    """A merge row lands in the given file; a rerun replaces, not appends."""
    hist = tmp_path / "history.tsv"
    old = "2026-12-04\told0000\tmain merge\t1\t2\t3\t4\t5\t6\t7\t8"
    hist.write_text(f"{dashboard.HISTORY_HEADER}\n{old}\n", encoding="utf-8")
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    for _ in range(2):
        dashboard.record_history_entry(
            REPO_ROOT, mesa_dir, "2026-12-05", "new1111", "main merge", hist
        )
    rows = dashboard.load_history_tsv(hist)
    assert [r["commit"] for r in rows] == ["old0000", "new1111"]


def test_published_history_prefers_local_copy_then_data_branch(
    tmp_path: pathlib.Path,
) -> None:
    """Site builds read history locally, else from origin/dashboard-data."""
    header = dashboard.HISTORY_HEADER
    row = "2026-12-05\tabc1234\tmain merge\t1\t2\t3\t4\t5\t6\t7\t8"
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    with pytest.raises(FileNotFoundError, match="git fetch origin"):
        dashboard.load_published_history(repo)

    # A branch named like the remote-tracking ref stands in for the remote.
    (repo / "history.tsv").write_text(f"# c\n{header}\n{row}\n")
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    subprocess.run([*git, "add", "history.tsv"], check=True)
    subprocess.run(
        [*git, "commit", "-q", "-m", "h"], check=True, env={**os.environ, **env}
    )
    subprocess.run(
        [*git, "update-ref", "refs/remotes/origin/dashboard-data", "HEAD"],
        check=True,
    )
    rows = dashboard.load_published_history(repo)
    assert [r["commit"] for r in rows] == ["abc1234"]

    local = repo / dashboard.LOCAL_HISTORY_REL
    local.parent.mkdir(parents=True)
    local.write_text(f"{header}\n{row.replace('abc1234', 'def5678')}\n")
    rows = dashboard.load_published_history(repo)
    assert [r["commit"] for r in rows] == ["def5678"]


def test_fortran_and_rust_parsers_handle_interfaces_fixed_form_and_macros(
    tmp_path: pathlib.Path,
) -> None:
    """Parsers must extract generic interfaces, fixed-form .f, and const fn."""
    f90_src = """
    module demo_mod
      implicit none
      private
      public :: generic_op, direct_sub
      interface generic_op
        module procedure impl_op_a
      end interface generic_op
    contains
      subroutine direct_sub(x)
        real :: x
      end subroutine direct_sub
      subroutine impl_op_a(x)
        real :: x
      end subroutine impl_op_a
    end module demo_mod
    """
    assert _port_parsers.extract_fortran_public_routines(f90_src, ".f90") == [
        "generic_op",
        "direct_sub",
    ]

    f77_src = (
        "      character*(*) function f77_fn(\n"
        "     &  arg1)\n"
        "      integer arg1\n"
        "      f77_fn = 'x'\n"
        "      end\n"
        "      subroutine f77_sub(y)\n"
        "      real y\n"
        "      end\n"
    )
    assert _port_parsers.extract_fortran_public_routines(f77_src, ".f") == [
        "f77_fn",
        "f77_sub",
    ]

    rs_file = tmp_path / "sample.rs"
    rs_file.write_text(
        "// pub fn fake_comment() {}\n"
        'const DOC: &str = "pub fn fake_string() {}";\n'
        "pub const fn real_const_fn() {}\n"
        'unary_method!(exp, kernels::u_exp, "doc");\n',
        encoding="utf-8",
    )
    syms = _port_parsers.extract_spyres_symbols(rs_file)
    assert "real_const_fn" in syms
    assert "exp" in syms
    assert "fake_comment" not in syms
    assert "fake_string" not in syms

    rs_skips = _collect.extract_rust_ignores_from_text(
        '/// #[ignore]\n#[test] #[ignore = "tracked in #152"]\n'
        '#[cfg_attr(unix, ignore = "tracked in #155")]\nfn t() {}\n',
        "crates/x/tests/t.rs",
    )
    assert len(rs_skips) == 2
    assert rs_skips[0]["issues"] == "#152"
    assert rs_skips[1]["issues"] == "#155"

    py_skips = _collect.extract_py_decorator_skips_from_text(
        "import pytest\n"
        '@pytest.mark.skipif(True, reason="pending #153")\n'
        "def test_x(): pass\n",
        "tests/test_x.py",
    )
    assert len(py_skips) == 1
    assert py_skips[0]["issues"] == "#153"


def test_dashboard_numerics_rows_reflect_165_ci_presence(
    tmp_path: pathlib.Path,
) -> None:
    """Numerics rows report #165 data when CI jobs exist, else unmeasured."""
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    data = dashboard.build_dashboard_data(REPO_ROOT, mesa_dir)
    assert "gated in CI" in data["numerics"]["strict_cross_machine_identical"]
    assert (
        "403,258/403,258 CRMATH"
        in (data["numerics"]["strict_kernels_bit_identical"])
    )

    fake_root = tmp_path / "pre165"
    (fake_root / ".github" / "workflows").mkdir(parents=True)
    (fake_root / ".github" / "workflows" / "ci.yml").write_text(
        "jobs:\n  rust:\n    runs-on: ubuntu-latest\n", encoding="utf-8"
    )
    (fake_root / "tests").symlink_to(REPO_ROOT / "tests")
    pre_165 = _collect.collect_numerics_and_module_verification(fake_root)
    assert pre_165["strict_cross_machine_identical"] == "not yet measured"
    assert pre_165["strict_kernels_bit_identical"] == "not yet measured"


def test_coverage_parsers_aggregate_crate_and_subpackage_totals() -> None:
    """Coverage JSON parsers must aggregate crate and subpackage lines."""
    llvm_sample = {
        "data": [
            {
                "files": [
                    {
                        "filename": "/work/crates/spyres-const/src/lib.rs",
                        "summary": {"lines": {"count": 100, "covered": 95}},
                    },
                    {
                        "filename": "/work/crates/spyres-math/src/lib.rs",
                        "summary": {"lines": {"count": 100, "covered": 85}},
                    },
                    {
                        "filename": (
                            "/work/crates/spyres-star/src/solver/test_partials.rs"
                        ),
                        "summary": {"lines": {"count": 50, "covered": 45}},
                    },
                    {
                        "filename": (
                            "/work/crates/spyres-star/src/unit_tests/foo.rs"
                        ),
                        "summary": {"lines": {"count": 200, "covered": 200}},
                    },
                    {
                        "filename": (
                            "/work/crates/spyres-astero/src/search/driver/tests.rs"
                        ),
                        "summary": {"lines": {"count": 40, "covered": 40}},
                    },
                    {
                        "filename": (
                            "/work/crates/spyres-star/src/star/extras_tests.rs"
                        ),
                        "summary": {"lines": {"count": 30, "covered": 30}},
                    },
                ]
            }
        ]
    }
    rs_out = _coverage.parse_llvm_cov_summary(llvm_sample)
    assert rs_out["overall"] == {"lines": 250, "covered": 225, "percent": 90.0}
    assert len(rs_out["by_crate"]) == 3

    py_sample = {
        "files": {
            "src/spyres/__init__.py": {
                "summary": {"num_statements": 10, "covered_lines": 10}
            },
            "src/spyres/eos/core.py": {
                "summary": {"num_statements": 90, "covered_lines": 70}
            },
        }
    }
    py_out = _coverage.parse_pytest_cov_json(py_sample)
    assert py_out["overall"] == {
        "statements": 100,
        "covered": 80,
        "percent": 80.0,
    }
    assert [r["subpackage"] for r in py_out["by_subpackage"]] == [
        "spyres",
        "spyres.eos",
    ]


def test_llvm_cov_parser_excludes_spyres_py_and_renders_cases_badge() -> None:
    """`spyres-py` is excluded and `rust_with_cases` drives the extra badge."""
    llvm_sample = {
        "data": [
            {
                "files": [
                    {
                        "filename": "/work/crates/spyres-math/src/lib.rs",
                        "summary": {"lines": {"count": 100, "covered": 85}},
                    },
                    {
                        "filename": "/work/crates/spyres-py/src/lib.rs",
                        "summary": {"lines": {"count": 500, "covered": 10}},
                    },
                ]
            }
        ]
    }
    rs_out = _coverage.parse_llvm_cov_summary(llvm_sample)
    assert [r["crate"] for r in rs_out["by_crate"]] == ["spyres-math"]
    assert rs_out["overall"] == {"lines": 100, "covered": 85, "percent": 85.0}

    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    base_data = dashboard.build_dashboard_data(REPO_ROOT, mesa_dir)
    base_cov = dict(base_data["coverage"])
    base_cov.pop("rust_with_cases", None)
    base_data["coverage"] = base_cov
    head = _render.summarize_headline(base_data)
    specs_without = _overview.badge_specs(base_data, head)
    assert [s.slug for s in specs_without] == [
        "routines-ported",
        "exact-oracle",
        "cases-passing",
        "undeclared-failures",
        "rust-coverage",
        "python-coverage",
        "packages-closed",
    ]

    with_cases = dict(base_cov)
    with_cases["rust_with_cases"] = {
        "tool": "cargo llvm-cov",
        "case_mode": "short",
        "cases_measured": 16,
        "overall": {"lines": 100, "covered": 92, "percent": 92.0},
        "by_crate": [
            {
                "crate": r["crate"],
                "lines": r["lines"],
                "covered": min(r["lines"], r["covered"] + 1),
                "percent": 92.0,
            }
            for r in base_cov["rust"]["by_crate"]
        ],
    }
    base_data["coverage"] = with_cases
    specs_with = _overview.badge_specs(base_data, head)
    assert len(specs_with) == 8
    case_badge = specs_with[5]
    assert case_badge.slug == "rust-coverage-cases"
    assert case_badge.label == "Rust coverage (+ cases)"
    assert case_badge.message == "92.0%"

    ov_lines = _overview.render_overview(base_data, head)
    assert len(ov_lines) <= 160
    assert "Rust (+ cases) 92.0%" in "\n".join(ov_lines)

    page = _render.render_docs_page(base_data)
    assert "`short`, `16` cases" in page
    assert (
        "| Crate | Executable Lines | Covered Lines | Unit Cov | With Cases |"
        in page
    )
    idx_md = _render.render_docs_index_summary(base_data)
    assert "(`92.0%` with cases)" in idx_md


def test_dashboard_separates_pass_and_tolerance_pass_and_surfaces_first_diff(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dashboard summary and renderers split pass vs tolerance pass."""
    from spyres.testing.compare.history import types as fhc_types

    monkeypatch.setattr(_step_gate, "_mesa_stage_steps", lambda _key: (2,))

    hh_dir = tmp_path / "benchmarks" / "history_harness"
    hh_dir.mkdir(parents=True)
    (hh_dir / "figures").mkdir()
    (hh_dir / "case_manifest.toml").write_text(
        '[metadata]\nmesa_release = "26.4.1"\nzenodo_record = "19722306"\n\n'
        "[defaults.star.final_tolerances]\nlog_L = 0.01\n"
        "[defaults.star.track_tolerances]\nlog_L = 0.01\n\n"
        '[[cases]]\nsuite = "star"\ncase = "c_pass"\n'
        'reference_status = "mesa_26_4_1"\n'
        'reference_path = "runs/star/c_pass/LOGS/history.data"\n'
        'required_termination = "max_age"\n\n'
        '[[cases]]\nsuite = "star"\ncase = "c_tol"\n'
        'reference_status = "mesa_26_4_1"\n'
        'reference_path = "runs/star/c_tol/LOGS/history.data"\n'
        'required_termination = "max_age"\n\n'
        '[[cases]]\nsuite = "star"\ncase = "c_fail"\n'
        'reference_status = "mesa_26_4_1"\n'
        'reference_path = "runs/star/c_fail/LOGS/history.data"\n'
        'required_termination = "max_age"\n',
        encoding="utf-8",
    )
    (hh_dir / "known_gaps.toml").write_text(
        '[[gaps]]\nsuite = "star"\ncase = "c_tol"\nissue = "#152"\n'
        'reason = "extra_col differs"\n',
        encoding="utf-8",
    )
    manifest = case_manifest.load_case_manifest(hh_dir / "case_manifest.toml")
    gaps = case_manifest.load_known_gaps(hh_dir / "known_gaps.toml")
    comp_ok = history_types.HistoryComparison(
        independent_var="star_age",
        ref_rows=2,
        run_rows=2,
        overlap_min=0.0,
        overlap_max=1.0,
        final_diffs={"log_L": 0.0},
        within_final_tolerances=True,
        failed_final_columns=(),
        track_deviations=(
            history_types.TrackDeviation(
                column="log_L",
                max_abs_diff=0.0,
                median_abs_diff=0.0,
                x_at_max=1.0,
                tolerance=0.01,
                within_tolerance=True,
            ),
        ),
        within_track_tolerances=True,
        failed_track_columns=(),
        first_diverging_step=None,
        first_diverging_x=None,
        ref_span=1.0,
    )
    fc_pass = fhc_types.FullHistoryComparison(
        suite="star",
        case="c_pass",
        status="bit_identical",
        bit_identical=True,
        byte_identical=True,
        judged_part="LOGS/history.data",
        identical_rows=2,
        total_ref_rows=2,
        total_run_rows=2,
        compared_rows=2,
        identical_cols=2,
        total_ref_cols=2,
        total_run_cols=2,
        columns_only_in_ref=(),
        columns_only_in_run=(),
        first_diff=None,
        max_abs_diff_per_col={"extra_col": 0.0},
        max_rel_diff_per_col={"extra_col": 0.0},
        max_ulp_diff_per_col={"extra_col": 0},
        differing_columns=(),
        parts=(),
    )
    fc_diff = fhc_types.FullHistoryComparison(
        suite="star",
        case="c_tol",
        status="diverged",
        bit_identical=False,
        byte_identical=False,
        judged_part="LOGS/history.data",
        identical_rows=1,
        total_ref_rows=2,
        total_run_rows=2,
        compared_rows=2,
        identical_cols=1,
        total_ref_cols=2,
        total_run_cols=2,
        columns_only_in_ref=(),
        columns_only_in_run=(),
        first_diff=fhc_types.FirstDiff(
            part="LOGS/history.data",
            kind="value",
            model_number=2,
            row_index=1,
            run_row_index=1,
            column="extra_col",
            ref_value=2.0,
            run_value=2.000001,
            abs_diff=1.0e-6,
            rel_diff=5.0e-7,
            ulp_diff=4503599627,
        ),
        max_abs_diff_per_col={"extra_col": 1.0e-6},
        max_rel_diff_per_col={"extra_col": 5.0e-7},
        max_ulp_diff_per_col={"extra_col": 4503599627},
        differing_columns=("extra_col",),
        parts=(),
    )
    recs = [
        _case_verdict.evaluate_case_record(
            manifest.cases[i],
            gaps,
            _verdict_types.TraceRunOutcome(
                suite="star",
                case=manifest.cases[i].case,
                status="ok",
                termination_code="max_age",
                steps=2,
                retries=0,
                wall_time_sec=0.1,
                peak_rss_gb=0.1,
                history_path=None,
                stage_steps=(2,),
                numerics_mode="strict",
            ),
            precomputed_comparison=comp_ok,
            precomputed_full_comparison=(
                fc_pass
                if i == 0
                else dataclasses.replace(fc_diff, case=manifest.cases[i].case)
            ),
            artifacts_comparison=declared_artifacts.CaseArtifactsComparison(
                suite="star",
                case=manifest.cases[i].case,
                status="ok",
                byte_identical=True,
                total_ref_files=1,
                total_run_files=1,
                identical_files=1,
                differing_files=0,
                missing_run_files=0,
                extra_run_files=0,
                covered_kinds=("profile",),
                files=(),
            ),
            enforce_artifacts=True,
        )
        for i in range(3)
    ]
    payload = report_json.build_deterministic_baseline_payload(
        manifest, recs, gaps
    )
    (hh_dir / "baseline_run_26_4_1.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

    hh = _collect.collect_harness_summary(tmp_path)
    st = hh["by_suite"]["star"]
    assert st["passing"] == 1
    assert st["tolerance_pass"] == 1
    assert st["bit_identical"] == 1
    assert st["declared_gaps"] == 1
    assert st["undeclared_failures"] == 1
    assert len(hh["full_history_diffs"]) == 2
    assert hh["full_history_diffs"][0]["first_diff"]["column"] == "extra_col"
    assert hh["full_history_diffs"][0]["first_diff"]["model_number"] == 2

    real_data = dashboard.build_dashboard_data(
        REPO_ROOT, fetch.resolve_mesa_test_inputs_dir()
    )
    real_data["harness"] = hh
    idx_md = _render.render_docs_index_summary(real_data)
    assert "**1 / 3** end-to-end" in idx_md
    assert "`1` tolerance pass" in idx_md
    readme_lines = _overview.render_overview(
        real_data, _render.summarize_headline(real_data)
    )
    readme_text = "\n".join(readme_lines)
    assert "(1 tolerance pass, 0 unmeasured pre-strict)" in readme_text
    assert "| `star` | 3 | 3 | 3 | 1 | 1 | 0 | 1 |" in readme_text
    docs_page = _render.render_docs_page(real_data)
    assert "`m2 extra_col`" in docs_page
    assert "`extra_col` (5.000e-07)" in docs_page


def test_dashboard_reports_deferred_scope_stella_and_na_routines() -> None:
    """Module coverage separates deferred stella (#172) and N/A counts."""
    manifest = port_manifest.load_port_manifest_from_repo(REPO_ROOT)
    mod_cov = _collect.collect_module_coverage(manifest, REPO_ROOT)
    by_mod = {str(r["module"]): r for r in mod_cov["rows"]}

    assert (
        by_mod["stella"]["deferred_scope"]
        == (by_mod["stella"]["upstream_lines"])
    )
    assert by_mod["stella"]["routines_deferred_scope"] == 183
    assert by_mod["stella"]["routines_na"] == 56
    assert by_mod["stella"]["routines_unmapped"] == 0
    assert by_mod["plotting"]["deferred_scope"] == 0
    assert by_mod["plotting"]["routines_na"] == 559
    assert by_mod["const"]["routines_na"] == 2
    assert by_mod["star_data"]["routines_na"] == 5

    dash_doc = _render.render_docs_page(
        dashboard.build_dashboard_data(
            REPO_ROOT, fetch.resolve_mesa_test_inputs_dir()
        )
    )
    assert "Deferred (#172)" in dash_doc
    assert "N/A routines" in dash_doc
    assert "stella" in dash_doc and "183 routines" in dash_doc


def test_port_manifest_rejects_retired_status_key() -> None:
    """Live manifests reject the retired hand-set status key (#174)."""
    bad_toml = (
        "[metadata]\n"
        "schema_version = 1\n"
        f'upstream_version = "{port_manifest.EXPECTED_UPSTREAM_VERSION}"\n'
        f'upstream_commit = "{port_manifest.EXPECTED_UPSTREAM_COMMIT}"\n'
        f'archive_md5 = "{port_manifest.EXPECTED_ARCHIVE_MD5}"\n\n'
        "[[files]]\n"
        'upstream_path = "const/public/const_def.f90"\n'
        'module = "const"\n'
        "upstream_lines = 10\n"
        f'upstream_sha256 = "{"0" * 64}"\n'
        'status = "ported_unverified"\n'
    )
    with pytest.raises(ValueError, match="retired keys"):
        port_manifest.parse_port_manifest_text(bad_toml, "synthetic.toml")
