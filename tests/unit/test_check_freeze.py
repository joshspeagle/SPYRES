# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and repository tests for ``scripts/ci/check_freeze.py`` (#2209)."""

from __future__ import annotations

import hashlib
import importlib.util
import pathlib
import subprocess
import sys
import types
from typing import Any

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "check_freeze.py"


def _load_freeze_module() -> types.ModuleType:
    name = "check_freeze_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def _git(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(repo: pathlib.Path, rel: str, text: str) -> pathlib.Path:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_fixture_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")

    rules = (
        "- **Frozen crates** [mesa-26.4.1 engine]: `spyres-star`, "
        "`spyres-math`, `spyres-crlibm-sys`. "
        "Their sources equal the `v0.2.0` tag plus merged `frozen-fix` "
        "commits. Shared crates `spyres-runner` and `spyres-py` may change.\n"
    )
    _write(repo, ".claude/rules/verification-and-governance.md", rules)
    _write(repo, "clippy.toml", "disallowed-methods = []\n")
    _write(
        repo,
        "scripts/ci/frozen_fixes.toml",
        'schema = "spyres-frozen-fixes/1"\nbase_tag = "v0.2.0"\nfixes = []\n',
    )
    for crate in ("spyres-star", "spyres-math", "spyres-crlibm-sys"):
        _write(
            repo,
            f"crates/{crate}/Cargo.toml",
            f'[package]\nname = "{crate}"\n',
        )
        _write(repo, f"crates/{crate}/src/lib.rs", "pub fn f() {}\n")
    _write(
        repo,
        "crates/spyres-crlibm-sys/csrc/stub.c",
        "int stub(void) { return 0; }\n",
    )
    _write(
        repo,
        "crates/spyres-math/tests/math/routing_governance.rs",
        "fn check() { let _ = std::fs::read_dir(&crates_root); }\n",
    )
    _write(
        repo,
        "crates/spyres-star/tests/existing.rs",
        "#[test]\nfn existing_v020_check() {}\n",
    )
    _write(
        repo,
        "crates/spyres-runner/Cargo.toml",
        '[package]\nname = "spyres-runner"\n',
    )
    _write(repo, "crates/spyres-runner/src/lib.rs", "pub fn run() {}\n")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial v0.2.0")
    _git(repo, "tag", "v0.2.0")
    _write(
        repo,
        "crates/spyres-next-engine/Cargo.toml",
        '[package]\nname = "spyres-next-engine"\n',
    )
    _write(repo, "crates/spyres-next-engine/src/lib.rs", "pub fn next() {}\n")
    _git(repo, "add", "crates/spyres-next-engine")
    _git(repo, "commit", "-m", "add spyres-next-engine after v0.2.0")
    return repo


def _load_yaml(path: pathlib.Path) -> dict[Any, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return raw


def test_parse_crate_lists_reads_repo_rules_and_rejects_malformed() -> None:
    mod = _load_freeze_module()
    rules = (
        REPO_ROOT / ".claude/rules/verification-and-governance.md"
    ).read_text(encoding="utf-8")
    frozen, shared = mod.parse_crate_lists(rules)
    assert len(frozen) == 29
    assert len(shared) == 5
    assert "spyres-star" in frozen
    assert "spyres-math" in frozen
    assert "spyres-runner" in shared
    assert "spyres-py" in shared
    assert not (set(frozen) & set(shared))

    with pytest.raises(ValueError, match="No '- \\*\\*Frozen crates\\*\\*'"):
        mod.parse_crate_lists("# empty rules\n")
    with pytest.raises(ValueError, match="both frozen and shared"):
        mod.parse_crate_lists(
            "- **Frozen crates**: `spyres-a`. Their sources match. "
            "Shared crates `spyres-a` may change.\n"
        )
    with pytest.raises(ValueError, match="zero frozen crates"):
        mod.parse_crate_lists(
            "- **Frozen crates**: none. Their sources match. "
            "Shared crates `spyres-b` may change.\n"
        )


def test_clean_fixture_repo_passes_freeze_guard(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_freeze_module()
    repo = _make_fixture_repo(tmp_path)
    res = mod.check_freeze(repo, base_tag="v0.2.0", base_ref="main")
    assert res.ok, res.violations
    assert res.changed_frozen_paths == ()
    assert res.registered_fix_count == 0


def test_frozen_source_edits_fail_when_committed_staged_unstaged_or_untracked(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_freeze_module()
    repo = _make_fixture_repo(tmp_path)

    # Unstaged edit
    _write(repo, "crates/spyres-star/src/lib.rs", "pub fn f() { let _ = 1; }\n")
    res = mod.check_freeze(repo, base_tag="v0.2.0")
    assert not res.ok
    assert any("crates/spyres-star/src/lib.rs" in v for v in res.violations)

    # Staged edit
    _git(repo, "add", "crates/spyres-star/src/lib.rs")
    res = mod.check_freeze(repo, base_tag="v0.2.0")
    assert not res.ok
    assert any("crates/spyres-star/src/lib.rs" in v for v in res.violations)

    # Committed edit
    _git(repo, "commit", "-m", "edit frozen")
    res = mod.check_freeze(repo, base_tag="v0.2.0", check_worktree=False)
    assert not res.ok
    assert any("crates/spyres-star/src/lib.rs" in v for v in res.violations)

    # Untracked file inside frozen crate
    repo2 = _make_fixture_repo(tmp_path / "u")
    _write(repo2, "crates/spyres-star/src/extra.rs", "pub fn g() {}\n")
    res2 = mod.check_freeze(repo2, base_tag="v0.2.0")
    assert not res2.ok
    assert any("crates/spyres-star/src/extra.rs" in v for v in res2.violations)


def test_frozen_manifest_csrc_and_routing_governance_edits_fail(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_freeze_module()
    for rel, content in (
        (
            "crates/spyres-star/Cargo.toml",
            '[package]\nname = "spyres-star"\nversion = "0.2.1"\n',
        ),
        ("crates/spyres-star/build.rs", "fn main() {}\n"),
        (
            "crates/spyres-crlibm-sys/csrc/stub.c",
            "int stub(void) { return 1; }\n",
        ),
        (
            "crates/spyres-math/tests/math/routing_governance.rs",
            "fn check() { let _ = std::fs::read_dir(&crates_root); /* x */ }\n",
        ),
    ):
        repo = _make_fixture_repo(tmp_path / rel.replace("/", "_"))
        _write(repo, rel, content)
        res = mod.check_freeze(repo, base_tag="v0.2.0")
        assert not res.ok, rel
        assert any(rel in v for v in res.violations), (rel, res.violations)


def test_frozen_crate_integration_tests_allowed_unless_include_tests(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_freeze_module()
    repo = _make_fixture_repo(tmp_path)
    _write(
        repo,
        "crates/spyres-star/tests/new_cov.rs",
        "#[test]\nfn covers_branch() {}\n",
    )
    res_new = mod.check_freeze(repo, base_tag="v0.2.0", base_ref="main")
    assert res_new.ok, res_new.violations
    assert res_new.modified_frozen_tests == ()
    assert (
        mod.main(
            [
                "--repo-root",
                str(repo),
                "--base-tag",
                "v0.2.0",
                "--base-ref",
                "main",
            ]
        )
        == 0
    )
    out_new = capsys.readouterr().out
    assert "new_cov.rs" not in out_new
    res_inc = mod.check_freeze(
        repo, base_tag="v0.2.0", base_ref="main", include_tests=True
    )
    assert not res_inc.ok
    assert any("new_cov.rs" in v for v in res_inc.violations)


def test_modified_or_deleted_v020_frozen_test_is_reported_without_failing(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_freeze_module()
    repo = _make_fixture_repo(tmp_path)
    existing = "crates/spyres-star/tests/existing.rs"
    added = "crates/spyres-star/tests/added_cov.rs"

    # Modifying an existing v0.2.0 test plus adding a new one: ok=True,
    # only the modified v0.2.0 file is recorded and printed.
    _write(repo, existing, "#[test]\nfn existing_v020_check() { /* edit */ }\n")
    _write(repo, added, "#[test]\nfn added_check() {}\n")
    res_mod = mod.check_freeze(repo, base_tag="v0.2.0", base_ref="main")
    assert res_mod.ok, res_mod.violations
    assert res_mod.modified_frozen_tests == (existing,)
    assert existing in res_mod.to_dict()["modified_frozen_tests"]
    assert (
        mod.main(
            [
                "--repo-root",
                str(repo),
                "--base-tag",
                "v0.2.0",
                "--base-ref",
                "main",
            ]
        )
        == 0
    )
    out_mod = capsys.readouterr().out
    assert existing in out_mod
    assert added not in out_mod

    # Committed deletion of the v0.2.0 test is also reported with ok=True.
    (repo / existing).unlink()
    _git(repo, "add", "-u", existing)
    _git(repo, "add", added)
    _git(repo, "commit", "-m", "delete v0.2.0 test and add new test")
    res_del = mod.check_freeze(
        repo, base_tag="v0.2.0", base_ref="main", check_worktree=False
    )
    assert res_del.ok, res_del.violations
    assert res_del.modified_frozen_tests == (existing,)
    assert (
        mod.main(
            [
                "--repo-root",
                str(repo),
                "--base-tag",
                "v0.2.0",
                "--base-ref",
                "main",
                "--no-worktree",
            ]
        )
        == 0
    )
    out_del = capsys.readouterr().out
    assert existing in out_del
    assert added not in out_del


def test_dropping_crate_from_frozen_list_fails_completeness_and_diff(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_freeze_module()
    repo = _make_fixture_repo(tmp_path)
    _git(repo, "checkout", "-b", "rules/drop-crate")
    dropped_rules = (
        "- **Frozen crates** [mesa-26.4.1 engine]: `spyres-star`, "
        "`spyres-math`. "
        "Their sources equal the `v0.2.0` tag plus merged `frozen-fix` "
        "commits. Shared crates `spyres-runner` and `spyres-py` may change.\n"
    )
    _write(repo, ".claude/rules/verification-and-governance.md", dropped_rules)
    _git(repo, "add", ".claude/rules/verification-and-governance.md")
    _git(repo, "commit", "-m", "drop spyres-crlibm-sys from rules")

    res_no_label = mod.check_freeze(
        repo,
        base_tag="v0.2.0",
        base_ref="main",
        allow_frozen_fix=False,
        check_worktree=False,
    )
    assert not res_no_label.ok
    assert any(
        "omits v0.2.0 crate directory(ies)" in v and "spyres-crlibm-sys" in v
        for v in res_no_label.violations
    )
    assert any(
        "modifies the frozen crate list" in v and "spyres-crlibm-sys" in v
        for v in res_no_label.violations
    )

    # Even with --allow-frozen-fix, dropping a v0.2.0 crate fails completeness.
    res_with_label = mod.check_freeze(
        repo,
        base_tag="v0.2.0",
        base_ref="main",
        allow_frozen_fix=True,
        check_worktree=False,
    )
    assert not res_with_label.ok
    assert any(
        "omits v0.2.0 crate directory(ies)" in v and "spyres-crlibm-sys" in v
        for v in res_with_label.violations
    )


def test_moving_crate_from_frozen_to_shared_requires_frozen_fix_label(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_freeze_module()
    repo = _make_fixture_repo(tmp_path)
    _git(repo, "checkout", "-b", "rules/move-crate")
    moved_rules = (
        "- **Frozen crates** [mesa-26.4.1 engine]: `spyres-star`, "
        "`spyres-math`. "
        "Their sources equal the `v0.2.0` tag plus merged `frozen-fix` "
        "commits. Shared crates `spyres-runner`, `spyres-py` and "
        "`spyres-crlibm-sys` may change.\n"
    )
    _write(repo, ".claude/rules/verification-and-governance.md", moved_rules)
    _git(repo, "add", ".claude/rules/verification-and-governance.md")
    _git(repo, "commit", "-m", "move spyres-crlibm-sys to shared")

    denied = mod.check_freeze(
        repo,
        base_tag="v0.2.0",
        base_ref="main",
        allow_frozen_fix=False,
        check_worktree=False,
    )
    assert not denied.ok
    assert any(
        "modifies the frozen crate list" in v and "spyres-crlibm-sys" in v
        for v in denied.violations
    )

    allowed = mod.check_freeze(
        repo,
        base_tag="v0.2.0",
        base_ref="main",
        allow_frozen_fix=True,
        check_worktree=False,
    )
    assert allowed.ok, allowed.violations

    # Unregistered edits to the moved crate are still blocked against v0.2.0.
    _write(
        repo,
        "crates/spyres-crlibm-sys/csrc/stub.c",
        "int stub(void) { return 2; }\n",
    )
    still_guarded = mod.check_freeze(
        repo,
        base_tag="v0.2.0",
        base_ref="main",
        allow_frozen_fix=True,
    )
    assert not still_guarded.ok
    assert any(
        "crates/spyres-crlibm-sys/csrc/stub.c" in v
        for v in still_guarded.violations
    )


def test_shared_and_next_crate_edits_pass_freeze_guard(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_freeze_module()
    repo = _make_fixture_repo(tmp_path)
    _write(
        repo, "crates/spyres-runner/src/lib.rs", "pub fn run() { /* ok */ }\n"
    )
    _write(
        repo,
        "crates/spyres-next-engine/src/lib.rs",
        "pub fn next() { /* ok */ }\n",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "shared and next edits")
    res = mod.check_freeze(repo, base_tag="v0.2.0", base_ref="main")
    assert res.ok, res.violations


def test_frozen_fix_registration_label_and_post_merge_flow(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_freeze_module()
    repo = _make_fixture_repo(tmp_path)
    _git(repo, "checkout", "-b", "fix/crash-1")
    new_src = "pub fn f() { /* crash fix */ }\n"
    _write(repo, "crates/spyres-star/src/lib.rs", new_src)
    digest = _sha256_bytes(new_src.encode("utf-8"))
    _write(
        repo,
        "scripts/ci/frozen_fixes.toml",
        (
            'schema = "spyres-frozen-fixes/1"\n'
            'base_tag = "v0.2.0"\n\n'
            "[[fixes]]\n"
            'id = "fix-star-crash"\n'
            "issue = 3001\n"
            "pr = 3002\n"
            'kind = "crash"\n'
            'reason = "avoid panic on empty profile"\n'
            "[fixes.file_sha256]\n"
            f'"crates/spyres-star/src/lib.rs" = "{digest}"\n'
        ),
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "registered frozen fix")

    # PR without frozen-fix label fails authorization.
    denied = mod.check_freeze(
        repo,
        base_tag="v0.2.0",
        base_ref="main",
        allow_frozen_fix=False,
        check_worktree=False,
    )
    assert not denied.ok
    assert any("frozen-fix" in v for v in denied.violations)

    # PR with frozen-fix label passes.
    allowed = mod.check_freeze(
        repo,
        base_tag="v0.2.0",
        base_ref="main",
        allow_frozen_fix=True,
        check_worktree=False,
    )
    assert allowed.ok, allowed.violations
    assert allowed.registered_fix_count == 1

    # After merge, an unrelated PR without the label passes.
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "fix/crash-1", "-m", "merge fix")
    _git(repo, "checkout", "-b", "docs/followup")
    _write(repo, "README.md", "# docs\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "docs only")
    post_merge = mod.check_freeze(
        repo,
        base_tag="v0.2.0",
        base_ref="main",
        allow_frozen_fix=False,
        check_worktree=False,
    )
    assert post_merge.ok, post_merge.violations

    # A later edit to the same file breaks the registered SHA-256.
    _write(
        repo, "crates/spyres-star/src/lib.rs", "pub fn f() { /* drift */ }\n"
    )
    drift = mod.check_freeze(repo, base_tag="v0.2.0", base_ref="main")
    assert not drift.ok
    assert any("digest mismatch" in v for v in drift.violations)


def test_initial_empty_manifest_creation_passes_pr_without_label(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_freeze_module()
    repo = _make_fixture_repo(tmp_path)
    _git(repo, "checkout", "-b", "ci/add-guard")
    _write(
        repo,
        "scripts/ci/frozen_fixes.toml",
        (
            "# comment update\n"
            'schema = "spyres-frozen-fixes/1"\n'
            'base_tag = "v0.2.0"\n'
            "fixes = []\n"
        ),
    )
    _git(repo, "add", "scripts/ci/frozen_fixes.toml")
    _git(repo, "commit", "-m", "update empty manifest comment")
    res = mod.check_freeze(
        repo,
        base_tag="v0.2.0",
        base_ref="main",
        allow_frozen_fix=False,
        check_worktree=False,
    )
    assert res.ok, res.violations


def test_manifest_rejects_malformed_and_stale_entries(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_freeze_module()
    frozen = frozenset({"spyres-star"})
    good_sha = "a" * 64
    bad_cases = [
        (
            "bad kind",
            f'schema = "spyres-frozen-fixes/1"\nbase_tag = "v0.2.0"\n'
            f'[[fixes]]\nid = "f1"\nissue = 1\npr = 2\nkind = "perf"\n'
            f'reason = "x"\n[fixes.file_sha256]\n'
            f'"crates/spyres-star/src/lib.rs" = "{good_sha}"\n',
        ),
        (
            "non-frozen path",
            f'schema = "spyres-frozen-fixes/1"\nbase_tag = "v0.2.0"\n'
            f'[[fixes]]\nid = "f1"\nissue = 1\npr = 2\nkind = "crash"\n'
            f'reason = "x"\n[fixes.file_sha256]\n'
            f'"crates/spyres-runner/src/lib.rs" = "{good_sha}"\n',
        ),
        (
            "bad digest",
            'schema = "spyres-frozen-fixes/1"\nbase_tag = "v0.2.0"\n'
            '[[fixes]]\nid = "f1"\nissue = 1\npr = 2\nkind = "build"\n'
            'reason = "x"\n[fixes.file_sha256]\n'
            '"crates/spyres-star/src/lib.rs" = "not-a-sha"\n',
        ),
    ]
    for label, text in bad_cases:
        p = tmp_path / f"{label.replace(' ', '_')}.toml"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            mod.load_frozen_fixes(p, frozen)

    # Stale entry pointing at an unmodified file fails check_freeze.
    repo = _make_fixture_repo(tmp_path / "stale")
    _write(
        repo,
        "scripts/ci/frozen_fixes.toml",
        (
            'schema = "spyres-frozen-fixes/1"\nbase_tag = "v0.2.0"\n'
            '[[fixes]]\nid = "f1"\nissue = 1\npr = 2\nkind = "crash"\n'
            'reason = "stale"\n[fixes.file_sha256]\n'
            f'"crates/spyres-star/src/lib.rs" = "{good_sha}"\n'
        ),
    )
    res = mod.check_freeze(repo, base_tag="v0.2.0", allow_frozen_fix=True)
    assert not res.ok
    assert any("Stale frozen-fix manifest entry" in v for v in res.violations)


def test_crate_local_clippy_and_frozen_next_dep_fail_governance(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_freeze_module()
    for fname in ("clippy.toml", ".clippy.toml"):
        repo = _make_fixture_repo(tmp_path / fname.replace(".", "dot"))
        _write(
            repo, f"crates/spyres-next-num/{fname}", "disallowed-methods = []\n"
        )
        res = mod.check_freeze(repo, base_tag="v0.2.0")
        assert not res.ok
        assert any("Crate-local Clippy config" in v for v in res.violations)

    repo_dep = _make_fixture_repo(tmp_path / "dep")
    _write(
        repo_dep,
        "crates/spyres-star/Cargo.toml",
        '[package]\nname = "spyres-star"\n[dependencies]\n'
        'spyres-next-engine = { path = "../spyres-next-engine" }\n',
    )
    res_dep = mod.check_freeze(repo_dep, base_tag="v0.2.0")
    assert not res_dep.ok
    assert any("spyres-next-engine" in v for v in res_dep.violations)


def test_real_repo_freeze_guard_ci_and_release_wiring() -> None:
    mod = _load_freeze_module()
    res = mod.check_freeze(REPO_ROOT, base_tag="v0.2.0", check_worktree=False)
    assert res.ok, res.violations
    assert len(res.frozen_crates) == 29

    ci_doc = _load_yaml(REPO_ROOT / ".github" / "workflows" / "ci.yml")
    jobs = ci_doc["jobs"]
    assert "frozen_gates" in jobs["changes"]["outputs"]
    docs_runs = "\n".join(
        str(step["run"])
        for step in jobs["docs"]["steps"]
        if isinstance(step, dict) and "run" in step
    )
    assert "scripts/ci/check_freeze.py" in docs_runs
    assert "ruff format --check" in docs_runs and "check_freeze.py" in docs_runs
    assert "mypy --strict" in docs_runs and "check_freeze.py" in docs_runs
    py_checkout = next(
        step
        for step in jobs["python-jax-tests"]["steps"]
        if isinstance(step, dict)
        and str(step.get("uses", "")).startswith("actions/checkout@")
    )
    assert py_checkout.get("with", {}).get("fetch-depth") == 0
    py_runs = "\n".join(
        str(step["run"])
        for step in jobs["python-jax-tests"]["steps"]
        if isinstance(step, dict) and "run" in step
    )
    assert "refs/tags/v0.2.0" in py_runs
    tag_fetch_lines = [
        line for line in py_runs.splitlines() if "refs/tags/v0.2.0" in line
    ]
    assert tag_fetch_lines
    assert all("--depth=1" not in line for line in tag_fetch_lines)

    t1_jobs = (
        "strict-cross-machine-gate",
        "strict-determinism-star-macos",
        "strict-determinism-stella-macos",
        "train-canary-shard",
        "train-canary-prefix",
        "cli-restart",
    )
    for name in t1_jobs:
        assert "needs.changes.outputs.frozen_gates == 'true'" in str(
            jobs[name]["if"]
        ), name
    assert "needs.changes.outputs.frozen_gates == 'true'" in str(
        jobs["strict-determinism"]["strategy"]["matrix"]["os"]
    )
    assert "changes" in jobs["strict-cross-machine-gate"]["needs"]

    release_doc = _load_yaml(
        REPO_ROOT / ".github" / "workflows" / "release.yml"
    )
    gate_runs = "\n".join(
        str(step["run"])
        for step in release_doc["jobs"]["gate"]["steps"]
        if isinstance(step, dict) and "run" in step
    )
    assert "scripts/ci/check_freeze.py" in gate_runs
    assert "v0.2.0" in gate_runs
    # Build-sdist must not duplicate the R8 freeze guard step.
    sdist_runs = "\n".join(
        str(step["run"])
        for step in release_doc["jobs"]["build-sdist"]["steps"]
        if isinstance(step, dict) and "run" in step
    )
    assert "check_freeze.py" not in sdist_runs

    gov_text = (
        REPO_ROOT / "crates/spyres-math/tests/math/routing_governance.rs"
    ).read_text(encoding="utf-8")
    assert "read_dir(&crates_root)" in gov_text
    assert "spyres-next" not in gov_text


def test_shallow_clone_reports_missing_history(
    tmp_path: pathlib.Path,
) -> None:
    """Shallow clones without history report why the ancestor check failed."""
    mod = _load_freeze_module()
    origin = _make_fixture_repo(tmp_path / "origin")
    # Add a commit after v0.2.0 so a depth-1 clone lacks the tag's ancestry.
    _write(origin, "README.md", "post-tag commit\n")
    _git(origin, "add", "README.md")
    _git(origin, "commit", "-m", "post tag")

    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "--depth=1", f"file://{origin}", str(shallow))
    _git(
        shallow,
        "fetch",
        "--no-tags",
        "--depth=1",
        "origin",
        "refs/tags/v0.2.0:refs/tags/v0.2.0",
    )
    probe = subprocess.run(
        ["git", "rev-parse", "--is-shallow-repository"],
        cwd=shallow,
        check=True,
        capture_output=True,
        text=True,
    )
    assert probe.stdout.strip() == "true"

    res = mod.check_freeze(shallow, base_tag="v0.2.0", check_worktree=False)
    assert not res.ok
    assert any("shallow clone, history missing" in v for v in res.violations)
