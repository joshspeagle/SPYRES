# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the MESA 26.4.1 port manifest and dashboard (`#174`)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import subprocess

import pytest

from spyres.data import fetch
from spyres.testing.compare import history_types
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
    _port_parsers,
    port_manifest,
    routine_inventory,
    routine_table,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

# Legacy pre-#563 verified entries exempted from the exact-oracle
# routine ceiling. This set may only shrink as #156/#158 gain 0-ULP coverage.
_LEGACY_PRE_DECISIONS_80_KERNEL_FILES: frozenset[str] = frozenset(
    {
        "star/private/diffusion.f90",
        "star/private/diffusion_support.f90",
        "star/private/paquette_coeffs.f90",
        "star/private/phase_separation.f90",
        "star/private/solve_omega_mix.f90",
    }
)


def _has_non_comment_data_rows(path: pathlib.Path) -> bool:
    if path.suffix == ".json":
        return bool(json.loads(path.read_text(encoding="utf-8")))
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return True
    return False


def test_port_manifest_matches_mesa_26_4_1_and_verified_evidence() -> None:
    """Fragment port manifest must validate against MESA 26.4.1 & oracles."""
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    manifest = port_manifest.load_port_manifest_from_repo(REPO_ROOT)
    assert len(manifest.entries) == 1100
    errs = port_manifest.verify_port_manifest(
        manifest=manifest,
        repo_root=REPO_ROOT,
        mesa_dir=mesa_dir,
        baseline_harness_json=(
            REPO_ROOT
            / "benchmarks"
            / "history_harness"
            / "baseline_run_26_4_1.json"
        ),
    )
    assert not errs
    inv = routine_inventory.load_inventory(
        REPO_ROOT / routine_inventory.INVENTORY_RELPATH
    )
    claims = routine_table.oracle_claims(REPO_ROOT, manifest)
    table = routine_table.build_table(manifest, inv, REPO_ROOT)
    by_file = {f["upstream_path"]: f for f in table["files"]}

    verified_entries = [e for e in manifest.entries if e.status.is_mesa_checked]
    kernel_entries = [
        e
        for e in verified_entries
        if e.status == port_manifest.PortStatus.KERNEL_REFERENCE_VECTORS
    ]
    non_legacy = [
        e
        for e in kernel_entries
        if e.upstream_path not in _LEGACY_PRE_DECISIONS_80_KERNEL_FILES
    ]
    # Regression floor: 6 non-legacy files held kernel_reference_vectors on
    # main at base SHA 24c9069e (chem x5, hydro_alpha_rti_eqns x1).
    assert len(non_legacy) >= 6

    below_ceiling = {
        e.upstream_path
        for e in kernel_entries
        if by_file[e.upstream_path]["ceiling"] != "kernel_reference_vectors"
    }
    # With the reach gate on (#1520) the derived ceiling of a file drops
    # when its oracle routines are demoted. The files that sit above the
    # gated ceiling today are pinned in ceiling_pending.txt; the set may
    # only shrink, so a new file above the ceiling fails here.
    pending = {
        ln.strip()
        for ln in (REPO_ROOT / "benchmarks/dashboard/reach/ceiling_pending.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip() and not ln.startswith("#")
    }
    assert pending <= {e.upstream_path for e in manifest.entries}
    assert below_ceiling <= _LEGACY_PRE_DECISIONS_80_KERNEL_FILES | pending

    case_verified = [
        e
        for e in verified_entries
        if e.status == port_manifest.PortStatus.CASE_LEVEL_EVIDENCE
    ]
    assert not case_verified
    assert len(kernel_entries) == len(verified_entries)
    for entry in verified_entries:
        assert entry.status == port_manifest.PortStatus.KERNEL_REFERENCE_VECTORS
        assert entry.evidence_artifacts
        for art_rel in entry.evidence_artifacts:
            assert _has_non_comment_data_rows(REPO_ROOT / art_rel), art_rel
        assert entry.evidence_tests

    # Pinned files are judged by the gate (#1520), not by this exact-count
    # check; they leave ceiling_pending.txt as their reach reports complete.
    for entry in (e for e in non_legacy if e.upstream_path not in pending):
        rec = by_file[entry.upstream_path]
        applicable = rec["routines"] - rec["routines_na"]
        assert applicable > 0, entry.upstream_path
        assert rec["routines_full"] == applicable, entry.upstream_path
        assert rec["routines_partial"] == 0, entry.upstream_path
        assert rec["routines_unmapped"] == 0, entry.upstream_path
        assert rec["routines_oracle_exact"] == applicable, entry.upstream_path
        assert rec["ceiling"] == "kernel_reference_vectors", entry.upstream_path
        prefix = f"{entry.upstream_path}::"
        exact_claims = [
            c
            for c in claims
            if c.routine.startswith(prefix)
            and c.precision == "exact"
            and c.counts
        ]
        matching_claims = [
            c for c in exact_claims if c.test in set(entry.evidence_tests)
        ]
        assert matching_claims, entry.upstream_path
        assert any(
            c.reference in set(entry.evidence_artifacts)
            for c in matching_claims
        ), entry.upstream_path


def test_legacy_pre_decisions_80_kernel_files_cap() -> None:
    """Legacy exemption set is capped at 5 known #156/#158 files only."""
    known_legacy = frozenset(
        {
            "star/private/diffusion.f90",
            "star/private/diffusion_support.f90",
            "star/private/paquette_coeffs.f90",
            "star/private/phase_separation.f90",
            "star/private/solve_omega_mix.f90",
        }
    )
    assert len(_LEGACY_PRE_DECISIONS_80_KERNEL_FILES) <= 5
    assert _LEGACY_PRE_DECISIONS_80_KERNEL_FILES <= known_legacy


def test_port_manifest_rejects_ported_without_routine_counterpart() -> None:
    """Raising an entry to ported_unchecked without routine_map must fail."""
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    manifest = port_manifest.load_port_manifest_from_repo(REPO_ROOT)
    by_path = manifest.by_upstream_path()
    target = by_path["star/private/eps_grav.f90"]
    broken = dataclasses.replace(target, routine_map=())
    mutated = dataclasses.replace(
        manifest,
        entries=tuple(
            broken if e.upstream_path == target.upstream_path else e
            for e in manifest.entries
        ),
    )
    errs = port_manifest.verify_port_manifest(
        manifest=mutated,
        repo_root=REPO_ROOT,
        mesa_dir=mesa_dir,
    )
    assert any("eval_eps_grav_and_partials" in err for err in errs)


def test_port_manifest_rejects_verified_without_artifact_or_test(
    tmp_path: pathlib.Path,
) -> None:
    """Verified status tiers must fail when artifacts or tests are missing."""
    manifest = port_manifest.load_port_manifest_from_repo(REPO_ROOT)
    by_path = manifest.by_upstream_path()
    target = by_path["const/public/const_def.f90"]

    no_art = dataclasses.replace(
        target,
        status=port_manifest.PortStatus.KERNEL_REFERENCE_VECTORS,
        evidence_artifacts=(),
    )
    mutated_1 = dataclasses.replace(
        manifest,
        entries=tuple(
            no_art if e.upstream_path == target.upstream_path else e
            for e in manifest.entries
        ),
    )
    errs_1 = port_manifest.verify_port_manifest(mutated_1, repo_root=REPO_ROOT)
    assert any("requires non-empty evidence_artifacts" in e for e in errs_1)

    no_test = dataclasses.replace(
        target,
        status=port_manifest.PortStatus.KERNEL_REFERENCE_VECTORS,
        evidence_artifacts=("tests/fixtures/golden/module_hex/summary.json",),
        evidence_tests=(),
    )
    mutated_1b = dataclasses.replace(
        manifest,
        entries=tuple(
            no_test if e.upstream_path == target.upstream_path else e
            for e in manifest.entries
        ),
    )
    errs_1b = port_manifest.verify_port_manifest(
        mutated_1b, repo_root=REPO_ROOT
    )
    assert any("requires non-empty evidence_tests" in e for e in errs_1b)

    traversal_art = dataclasses.replace(
        target,
        status=port_manifest.PortStatus.KERNEL_REFERENCE_VECTORS,
        evidence_artifacts=("benchmarks/../README.md",),
        evidence_tests=("crates/spyres-const/tests/const_tests/main.rs",),
    )
    mutated_1c = dataclasses.replace(
        manifest,
        entries=tuple(
            traversal_art if e.upstream_path == target.upstream_path else e
            for e in manifest.entries
        ),
    )
    errs_1c = port_manifest.verify_port_manifest(
        mutated_1c, repo_root=REPO_ROOT
    )
    assert any("must be a safe path" in e for e in errs_1c)

    bad_case = dataclasses.replace(
        target,
        status=port_manifest.PortStatus.CASE_LEVEL_EVIDENCE,
        evidence_artifacts=("notes/audit/case_table.md",),
        harness_cases=("star/custom_rates",),
    )
    mutated_2 = dataclasses.replace(
        manifest,
        entries=tuple(
            bad_case if e.upstream_path == target.upstream_path else e
            for e in manifest.entries
        ),
    )
    fake_baseline = tmp_path / "baseline.json"
    fake_baseline.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "suite": "star",
                        "case": "custom_rates",
                        "reference_status": "mesa_26_4_1",
                        "verdict": "declared gap (#161)",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    errs_2 = port_manifest.verify_port_manifest(
        mutated_2,
        repo_root=REPO_ROOT,
        baseline_harness_json=fake_baseline,
    )
    assert any("is not passing against mesa_26_4_1" in e for e in errs_2)


def test_port_manifest_promotion_and_base_metadata_immutability() -> None:
    """Raising status requires diffing evidence; upstream metadata is fixed."""
    base = port_manifest.load_port_manifest_from_repo(REPO_ROOT)
    by_path = base.by_upstream_path()

    ported_entry = by_path["const/public/const_def.f90"]
    lowered = dataclasses.replace(
        ported_entry,
        status=port_manifest.PortStatus.PARTIAL,
        routine_map=(),
    )
    lowered_manifest = dataclasses.replace(
        base,
        entries=tuple(
            lowered if e.upstream_path == ported_entry.upstream_path else e
            for e in base.entries
        ),
    )
    errs_low = port_manifest.verify_port_manifest(
        lowered_manifest,
        repo_root=REPO_ROOT,
        base_manifest=base,
        changed_paths=frozenset(
            {"benchmarks/dashboard/port_manifest/const.toml"}
        ),
    )
    assert not errs_low

    absent_entry = next(
        e for e in base.entries if e.status == port_manifest.PortStatus.ABSENT
    )
    unver_promoted = dataclasses.replace(
        absent_entry,
        status=port_manifest.PortStatus.PARTIAL,
        spyres_files=("crates/spyres-math/src/lib.rs",),
    )
    unver_manifest = dataclasses.replace(
        base,
        entries=tuple(
            unver_promoted
            if e.upstream_path == absent_entry.upstream_path
            else e
            for e in base.entries
        ),
    )
    errs_unver_blocked = port_manifest.verify_port_manifest(
        unver_manifest,
        repo_root=REPO_ROOT,
        base_manifest=base,
        changed_paths=frozenset(
            {"benchmarks/dashboard/port_manifest/const.toml"}
        ),
    )
    assert any("implementing spyres_files" in e for e in errs_unver_blocked)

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
        changed_paths=frozenset(
            {"benchmarks/dashboard/port_manifest/const.toml"}
        ),
    )
    assert any("upstream metadata" in e for e in errs_tamper)

    promoted = dataclasses.replace(
        ported_entry,
        status=port_manifest.PortStatus.KERNEL_REFERENCE_VECTORS,
        evidence_artifacts=("tests/fixtures/golden/module_hex/summary.json",),
        evidence_tests=("crates/spyres-const/tests/const_tests/main.rs",),
    )
    promoted_manifest = dataclasses.replace(
        base,
        entries=tuple(
            promoted if e.upstream_path == ported_entry.upstream_path else e
            for e in base.entries
        ),
    )
    errs_raise_blocked = port_manifest.verify_port_manifest(
        promoted_manifest,
        repo_root=REPO_ROOT,
        base_manifest=base,
        changed_paths=frozenset(
            {
                "benchmarks/dashboard/port_manifest/const.toml",
                "benchmarks/history_harness/baseline_run_26_4_1.json",
            }
        ),
    )
    assert any(
        "without adding or updating evidence" in e for e in errs_raise_blocked
    )

    errs_raise_ok = port_manifest.verify_port_manifest(
        promoted_manifest,
        repo_root=REPO_ROOT,
        base_manifest=base,
        changed_paths=frozenset(
            {
                "benchmarks/dashboard/port_manifest/const.toml",
                "tests/fixtures/golden/module_hex/summary.json",
            }
        ),
    )
    assert not errs_raise_ok


def test_git_base_manifest_fragments_enforce_promotion_and_missing_error(
    tmp_path: pathlib.Path,
) -> None:
    """Two-commit git repo enforces promotions & metadata; missing errors."""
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
        status=port_manifest.PortStatus.ABSENT,
    )
    math_file = repo / "crates" / "spyres-math" / "src" / "lib.rs"
    math_file.parent.mkdir(parents=True, exist_ok=True)
    math_file.write_text("pub fn safe_sqrt(x: f64) -> f64 { x }\n")
    art_file = repo / "benchmarks" / "fortran_mesa" / "math_oracles.tsv"
    art_file.parent.mkdir(parents=True, exist_ok=True)
    art_file.write_text("# MESA 26.4.1 oracle\nrow\t1\n", encoding="utf-8")
    test_file = repo / "crates" / "spyres-math" / "tests" / "math_oracle.rs"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text("#[test]\nfn ok() {}\n", encoding="utf-8")

    math_entry = port_manifest.PortManifestEntry(
        upstream_path="math/public/math_lib.f90",
        module="math",
        upstream_lines=100,
        upstream_sha256="b" * 64,
        status=port_manifest.PortStatus.PORTED_UNCHECKED,
        spyres_files=("crates/spyres-math/src/lib.rs",),
        routine_map=(
            ("safe_sqrt", "crates/spyres-math/src/lib.rs::safe_sqrt"),
        ),
    )
    (frag_dir / "const.toml").write_text(
        port_manifest.dump_port_manifest_entries((const_entry,), "const"),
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

    bad_const = dataclasses.replace(
        const_entry,
        status=port_manifest.PortStatus.PARTIAL,
        spyres_files=("crates/spyres-math/src/lib.rs",),
    )
    bad_math = dataclasses.replace(math_entry, upstream_lines=105)
    (frag_dir / "const.toml").write_text(
        port_manifest.dump_port_manifest_entries((bad_const,), "const"),
        encoding="utf-8",
    )
    (frag_dir / "math.toml").write_text(
        port_manifest.dump_port_manifest_entries((bad_math,), "math"),
        encoding="utf-8",
    )
    git("add", ".")
    git("commit", "-m", "bad raise and metadata mutation")

    base_m, changed = dashboard._load_git_base_manifest(repo, "base")
    head_m = port_manifest.load_port_manifest_from_repo(repo)
    errs = port_manifest.verify_port_manifest(
        head_m,
        repo_root=repo,
        base_manifest=base_m,
        changed_paths=changed,
    )
    assert any("upstream metadata" in e for e in errs)
    assert any("without modifying implementing spyres_files" in e for e in errs)

    good_math = dataclasses.replace(
        math_entry,
        status=port_manifest.PortStatus.KERNEL_REFERENCE_VECTORS,
        evidence_artifacts=("benchmarks/fortran_mesa/math_oracles.tsv",),
        evidence_tests=("crates/spyres-math/tests/math_oracle.rs",),
    )
    (frag_dir / "const.toml").write_text(
        port_manifest.dump_port_manifest_entries((const_entry,), "const"),
        encoding="utf-8",
    )
    (frag_dir / "math.toml").write_text(
        port_manifest.dump_port_manifest_entries((good_math,), "math"),
        encoding="utf-8",
    )
    art_file.write_text("# MESA 26.4.1 oracle\nrow\t2\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "valid evidence promotion")

    base_m2, changed2 = dashboard._load_git_base_manifest(repo, "base")
    head_m2 = port_manifest.load_port_manifest_from_repo(repo)
    assert (
        port_manifest.verify_port_manifest(
            head_m2,
            repo_root=repo,
            base_manifest=base_m2,
            changed_paths=changed2,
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
    assert "img.shields.io/badge/engine%20ported-" in block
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
    assert len(specs) == 6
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
                ]
            }
        ]
    }
    rs_out = _coverage.parse_llvm_cov_summary(llvm_sample)
    assert rs_out["overall"] == {"lines": 200, "covered": 180, "percent": 90.0}
    assert len(rs_out["by_crate"]) == 2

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


def test_port_manifest_accepts_na_routines_without_routine_map_entry(
    tmp_path: pathlib.Path,
) -> None:
    """Ported entries may omit routine_map entries declared N/A."""
    src_text = (
        "module mod_const\ncontains\n"
        "subroutine do_init()\nend subroutine do_init\n"
        "end module mod_const\n"
    )
    up_rel = "const/public/const_lib.f90"
    mesa_dir = tmp_path / "mesa"
    mesa_file = mesa_dir / up_rel
    mesa_file.parent.mkdir(parents=True)
    mesa_file.write_text(src_text, encoding="utf-8")
    raw = mesa_file.read_bytes()

    repo = tmp_path / "repo"
    rust_file = repo / "crates" / "spyres-const" / "src" / "lib.rs"
    rust_file.parent.mkdir(parents=True)
    rust_file.write_text("pub const PI: f64 = 3.0;\n", encoding="utf-8")

    man_path = repo / "benchmarks" / "dashboard" / "port_manifest.toml"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    entry = port_manifest.PortManifestEntry(
        upstream_path=up_rel,
        module="const",
        upstream_lines=len(raw.splitlines()),
        upstream_sha256=hashlib.sha256(raw).hexdigest(),
        status=port_manifest.PortStatus.PORTED_UNCHECKED,
        spyres_files=("crates/spyres-const/src/lib.rs",),
        notes="init routine declared N/A",
    )
    manifest = port_manifest.PortManifest(
        schema_version=1,
        upstream_version=port_manifest.EXPECTED_UPSTREAM_VERSION,
        upstream_commit=port_manifest.EXPECTED_UPSTREAM_COMMIT,
        archive_md5=port_manifest.EXPECTED_ARCHIVE_MD5,
        entries=(entry,),
    )

    errs = port_manifest.verify_port_manifest(
        manifest=manifest,
        repo_root=repo,
        mesa_dir=mesa_dir,
    )
    assert any("missing public routine 'do_init'" in e for e in errs)

    na_path = repo / "benchmarks" / "dashboard" / "port_status_na.toml"
    na_path.write_text(
        "[[na]]\n"
        f'upstream_path = "{up_rel}"\n'
        'routine = "do_init"\n'
        'parent = "nested_only"\n'
        "first = 3\nlast = 4\n"
        'category = "fortran_global"\n'
        'reason = "nested only must not exempt top-level public"\n',
        encoding="utf-8",
    )
    errs_nested = port_manifest.verify_port_manifest(
        manifest=manifest,
        repo_root=repo,
        mesa_dir=mesa_dir,
    )
    assert any("missing public routine 'do_init'" in e for e in errs_nested)

    na_path.write_text(
        "[[na]]\n"
        f'upstream_path = "{up_rel}"\n'
        'routine = "DO_INIT"\n'
        'parent = ""\n'
        "first = 3\nlast = 4\n"
        'category = "fortran_global"\n'
        'reason = "Fortran cache init global N/A"\n',
        encoding="utf-8",
    )
    assert (
        port_manifest.verify_port_manifest(
            manifest=manifest,
            repo_root=repo,
            mesa_dir=mesa_dir,
        )
        == []
    )


def test_dashboard_reports_deferred_scope_stella_and_na_routines() -> None:
    """Module coverage separates deferred stella (#172) and N/A counts."""
    manifest = port_manifest.load_port_manifest_from_repo(REPO_ROOT)
    mod_cov = _collect.collect_module_coverage(manifest, REPO_ROOT)
    by_mod = {str(r["module"]): r for r in mod_cov["rows"]}

    assert (
        by_mod["stella"]["deferred_scope"]
        == (by_mod["stella"]["upstream_lines"])
    )
    assert by_mod["stella"]["routines_deferred_scope"] == 238
    assert by_mod["stella"]["routines_na"] == 0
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
    assert "stella" in dash_doc and "238 routines" in dash_doc


def test_port_manifest_rejects_retired_ported_unverified_status() -> None:
    """Live manifests reject the retired ported_unverified status (L28)."""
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
    with pytest.raises(ValueError, match="ported_unverified"):
        port_manifest.parse_port_manifest_text(bad_toml, "synthetic.toml")
