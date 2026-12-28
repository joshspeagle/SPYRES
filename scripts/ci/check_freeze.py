#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Freeze guard for the `mesa-26.4.1` engine crates (`#2209`, gate R8).

Verifies that:

1. Every frozen crate source path (excluding integration test directories
   other than ``crates/spyres-math/tests/math/routing_governance.rs``)
   matches the ``v0.2.0`` tag plus any merged ``frozen-fix`` entries
   registered in ``scripts/ci/frozen_fixes.toml`` with exact SHA-256 digests.
   Any ``v0.2.0`` frozen-crate test file modified or deleted under
   ``crates/<frozen>/tests/**`` is reported in stdout (and JSON output)
   without failing the guard so post-release coverage tests can be added.
2. Every crate directory present under ``crates/`` at ``--base-tag`` is
   classified as either frozen or shared in
   ``.claude/rules/verification-and-governance.md``. When ``--base-ref`` is
   given (pull requests), edits to frozen crate sources, changes to the
   frozen crate list relative to the merge base, or non-empty
   ``frozen_fixes.toml`` registries require ``--allow-frozen-fix`` (passed
   when the PR carries the ``frozen-fix`` label). Every crate listed as
   frozen at ``--base-tag``, at the merge base, or in the current rules
   file is guarded against ``--base-tag``.
3. Crate governance holds: no crate-local ``clippy.toml`` / ``.clippy.toml``
   exists anywhere under ``crates/``, no frozen crate depends on a
   ``spyres-next-*`` crate, workspace ``clippy.toml`` exists, and
   ``routing_governance.rs`` continues to scan ``crates/`` without excluding
   ``spyres-next-*``.

Usage::

    python3 scripts/ci/check_freeze.py [--base-tag v0.2.0] [--head HEAD] \\
        [--base-ref origin/main] [--allow-frozen-fix] [--no-worktree] [--json]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tomllib
from collections.abc import Collection, Sequence
from pathlib import PurePosixPath
from typing import Any

RULES_RELPATH = pathlib.Path(".claude/rules/verification-and-governance.md")
DEFAULT_MANIFEST_RELPATH = pathlib.Path("scripts/ci/frozen_fixes.toml")
MANIFEST_SCHEMA = "spyres-frozen-fixes/1"
ALLOWED_FIX_KINDS = frozenset({"crash", "build", "correctness"})
FROZEN_GOVERNANCE_TEST = "crates/spyres-math/tests/math/routing_governance.rs"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CRATE_NAME_RE = re.compile(r"`(spyres-[a-z0-9-]+)`")
_NEXT_CRATE_RE = re.compile(r"\bspyres-next-[a-z0-9_-]*")


@dataclasses.dataclass(frozen=True)
class FrozenFixEntry:
    """One registered merged ``frozen-fix`` entry."""

    id: str
    issue: int
    pr: int
    kind: str
    reason: str
    file_sha256: dict[str, str]


@dataclasses.dataclass(frozen=True)
class FrozenFixesManifest:
    """Validated contents of ``scripts/ci/frozen_fixes.toml``."""

    schema: str
    base_tag: str
    fixes: tuple[FrozenFixEntry, ...]
    expected_sha256: dict[str, str]


@dataclasses.dataclass(frozen=True)
class FreezeCheckResult:
    """Outcome of :func:`check_freeze`."""

    ok: bool
    base_tag: str
    head: str
    frozen_crates: tuple[str, ...]
    shared_crates: tuple[str, ...]
    changed_frozen_paths: tuple[str, ...]
    modified_frozen_tests: tuple[str, ...]
    registered_fix_count: int
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the result to a JSON-compatible dictionary."""
        return {
            "ok": self.ok,
            "base_tag": self.base_tag,
            "head": self.head,
            "frozen_crates": list(self.frozen_crates),
            "shared_crates": list(self.shared_crates),
            "changed_frozen_paths": list(self.changed_frozen_paths),
            "modified_frozen_tests": list(self.modified_frozen_tests),
            "registered_fix_count": self.registered_fix_count,
            "violations": list(self.violations),
        }


def _normalize_posix(path: str) -> str:
    """Return a clean repository-relative POSIX path string."""
    parts = [p for p in PurePosixPath(path).parts if p not in ("", ".")]
    return "/".join(parts)


def parse_crate_lists(
    rules_text: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Parse frozen and shared crate names from the repository rules file.

    Args:
        rules_text: Contents of ``verification-and-governance.md``.

    Returns:
        Tuple ``(frozen_crates, shared_crates)`` in listed order.

    Raises:
        ValueError: If either crate list is missing, empty, or overlapping.
    """
    for line in rules_text.splitlines():
        if not line.startswith("- **Frozen crates**"):
            continue
        if "Their sources" not in line or "Shared crates" not in line:
            raise ValueError(
                "Frozen crates bullet missing 'Their sources' or "
                "'Shared crates' delimiter"
            )
        frozen_part = line.split("Their sources", 1)[0]
        shared_part = line.split("Shared crates", 1)[1].split(".", 1)[0]
        frozen = tuple(dict.fromkeys(_CRATE_NAME_RE.findall(frozen_part)))
        shared = tuple(dict.fromkeys(_CRATE_NAME_RE.findall(shared_part)))
        if not frozen:
            raise ValueError("Frozen crates bullet lists zero frozen crates")
        if not shared:
            raise ValueError("Frozen crates bullet lists zero shared crates")
        overlap = sorted(set(frozen) & set(shared))
        if overlap:
            raise ValueError(
                f"Crates listed as both frozen and shared: {overlap}"
            )
        return frozen, shared
    raise ValueError(
        "No '- **Frozen crates**' bullet found in governance rules"
    )


def is_frozen_source_path(
    path: str,
    frozen_crates: Collection[str],
    *,
    include_tests: bool = False,
) -> bool:
    """Return whether ``path`` is a guarded frozen-crate source path.

    Integration test directories (``crates/<frozen>/tests/**``) are excluded
    by default so post-release test coverage additions do not trip the source
    guard, except ``crates/spyres-math/tests/math/routing_governance.rs``
    which is always guarded.

    Args:
        path: Repository-relative path.
        frozen_crates: Names of the frozen crates.
        include_tests: When ``True``, also guard ``crates/<frozen>/tests/**``.

    Returns:
        ``True`` if ``path`` belongs to the guarded frozen surface.
    """
    norm = _normalize_posix(path)
    parts = norm.split("/")
    if len(parts) < 3 or parts[0] != "crates" or parts[1] not in frozen_crates:
        return False
    if include_tests:
        return True
    if norm == FROZEN_GOVERNANCE_TEST:
        return True
    return parts[2] != "tests"


def _require_pos_int(data: dict[str, Any], key: str, label: str) -> int:
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{label}: {key!r} must be a positive integer")
    return val


def _require_nonempty_str(data: dict[str, Any], key: str, label: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{label}: {key!r} must be a non-empty string")
    return val.strip()


def load_frozen_fixes(
    manifest_path: pathlib.Path,
    frozen_crates: Collection[str],
) -> FrozenFixesManifest:
    """Read and strictly validate a ``spyres-frozen-fixes/1`` manifest.

    Args:
        manifest_path: Path to ``frozen_fixes.toml``.
        frozen_crates: Names of the frozen crates.

    Returns:
        Validated :class:`FrozenFixesManifest`.

    Raises:
        FileNotFoundError: If ``manifest_path`` does not exist.
        ValueError: If any schema or digest rule is violated.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen-fix manifest not found: {manifest_path}"
        )
    raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    schema = raw.get("schema")
    if schema != MANIFEST_SCHEMA:
        raise ValueError(
            f"{manifest_path}: expected schema {MANIFEST_SCHEMA!r}, "
            f"got {schema!r}"
        )
    base_tag = _require_nonempty_str(raw, "base_tag", str(manifest_path))
    raw_fixes = raw.get("fixes")
    if not isinstance(raw_fixes, list):
        raise ValueError(f"{manifest_path}: 'fixes' must be a list")

    entries: list[FrozenFixEntry] = []
    seen_ids: set[str] = set()
    expected: dict[str, str] = {}
    for idx, item in enumerate(raw_fixes):
        label = f"{manifest_path} fixes[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{label}: entry must be a table")
        fix_id = _require_nonempty_str(item, "id", label)
        if fix_id in seen_ids:
            raise ValueError(f"{label}: duplicate fix id {fix_id!r}")
        seen_ids.add(fix_id)
        issue = _require_pos_int(item, "issue", label)
        pr = _require_pos_int(item, "pr", label)
        kind = _require_nonempty_str(item, "kind", label)
        if kind not in ALLOWED_FIX_KINDS:
            raise ValueError(
                f"{label}: 'kind' must be one of "
                f"{sorted(ALLOWED_FIX_KINDS)}, got {kind!r}"
            )
        reason = _require_nonempty_str(item, "reason", label)
        raw_hashes = item.get("file_sha256")
        if not isinstance(raw_hashes, dict) or not raw_hashes:
            raise ValueError(
                f"{label}: 'file_sha256' must be a non-empty table"
            )
        file_sha256: dict[str, str] = {}
        for fpath, digest in raw_hashes.items():
            if not isinstance(fpath, str) or not fpath.strip():
                raise ValueError(
                    f"{label}: file_sha256 key must be a non-empty path"
                )
            norm = _normalize_posix(fpath)
            if not is_frozen_source_path(norm, frozen_crates):
                raise ValueError(
                    f"{label}: file_sha256 path {fpath!r} is not a frozen "
                    "crate source path"
                )
            if not isinstance(digest, str) or (
                digest != "deleted" and not _SHA256_RE.match(digest)
            ):
                raise ValueError(
                    f"{label}: invalid digest for {norm!r}: {digest!r} "
                    "(expected 64 lowercase hex chars or 'deleted')"
                )
            file_sha256[norm] = digest
            expected[norm] = digest
        entries.append(
            FrozenFixEntry(
                id=fix_id,
                issue=issue,
                pr=pr,
                kind=kind,
                reason=reason,
                file_sha256=file_sha256,
            )
        )
    return FrozenFixesManifest(
        schema=schema,
        base_tag=base_tag,
        fixes=tuple(entries),
        expected_sha256=expected,
    )


def _strip_toml_comment(line: str) -> str:
    """Strip a ``#`` comment outside double- or single-quoted strings."""
    in_dq = False
    in_sq = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_dq and ch == "\\":
            escaped = True
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == "#" and not in_dq and not in_sq:
            return line[:idx]
    return line


def _find_next_crate_refs(manifest_text: str) -> list[str]:
    """Return sorted ``spyres-next-*`` references inside non-comment lines."""
    hits: set[str] = set()
    for raw_line in manifest_text.splitlines():
        code = _strip_toml_comment(raw_line)
        hits.update(_NEXT_CRATE_RE.findall(code))
    return sorted(hits)


def check_crate_governance(
    repo_root: pathlib.Path,
    frozen_crates: Collection[str],
) -> list[str]:
    """Check workspace clippy routing and frozen-crate dependency rules.

    Args:
        repo_root: Repository root path.
        frozen_crates: Names of the frozen crates.

    Returns:
        List of violation messages (empty when clean).
    """
    violations: list[str] = []
    crates_dir = repo_root / "crates"
    if not crates_dir.is_dir():
        return [f"Missing crates directory: {crates_dir}"]

    for crate in sorted(frozen_crates):
        cdir = crates_dir / crate
        if not cdir.is_dir():
            violations.append(f"Missing frozen crate directory: crates/{crate}")
            continue
        cargo_toml = cdir / "Cargo.toml"
        if not cargo_toml.is_file():
            violations.append(f"Missing manifest: crates/{crate}/Cargo.toml")
        else:
            next_refs = _find_next_crate_refs(
                cargo_toml.read_text(encoding="utf-8")
            )
            if next_refs:
                violations.append(
                    f"Frozen crate crates/{crate}/Cargo.toml references "
                    f"spyres-next crate(s): {next_refs}"
                )

    for dirpath, dirnames, filenames in os.walk(crates_dir):
        dirnames[:] = sorted(d for d in dirnames if d != "target")
        for fname in sorted(filenames):
            if fname in ("clippy.toml", ".clippy.toml"):
                rel = (
                    (pathlib.Path(dirpath) / fname)
                    .relative_to(repo_root)
                    .as_posix()
                )
                violations.append(
                    f"Crate-local Clippy config is forbidden under crates/: "
                    f"{rel}"
                )

    if not (repo_root / "clippy.toml").is_file():
        violations.append("Missing workspace clippy.toml")

    gov_test = repo_root / FROZEN_GOVERNANCE_TEST
    if not gov_test.is_file():
        violations.append(
            f"Missing math-routing governance test: {FROZEN_GOVERNANCE_TEST}"
        )
    else:
        gov_text = gov_test.read_text(encoding="utf-8")
        if "read_dir(&crates_root)" not in gov_text:
            violations.append(
                f"{FROZEN_GOVERNANCE_TEST} no longer scans all crates/ entries"
            )
        if _NEXT_CRATE_RE.search(gov_text):
            violations.append(
                f"{FROZEN_GOVERNANCE_TEST} references or excludes "
                "spyres-next-* crates"
            )

    return violations


def _git(
    repo_root: pathlib.Path, *args: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )


def _git_paths_z(repo_root: pathlib.Path, *args: str) -> list[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {err}")
    return [
        _normalize_posix(item.decode("utf-8", errors="surrogateescape"))
        for item in proc.stdout.split(b"\0")
        if item
    ]


def _git_crate_dirs(repo_root: pathlib.Path, rev: str) -> set[str]:
    """Return crate directory names present under ``crates/`` at ``rev``."""
    proc = _git(repo_root, "ls-tree", "--name-only", "-d", rev, "crates/")
    if proc.returncode != 0:
        raise RuntimeError(
            f"git ls-tree --name-only -d {rev} crates/ failed: "
            f"{proc.stderr.strip()}"
        )
    return {
        PurePosixPath(line.strip()).name
        for line in proc.stdout.splitlines()
        if line.strip()
    }


def _blob_sha256(
    repo_root: pathlib.Path,
    head: str,
    relpath: str,
    *,
    check_worktree: bool,
) -> str:
    """Return lowercase SHA-256 of ``relpath``, or ``'deleted'`` if absent."""
    if check_worktree:
        full = repo_root / relpath
        if not full.is_file():
            return "deleted"
        return hashlib.sha256(full.read_bytes()).hexdigest()
    proc = subprocess.run(
        ["git", "show", f"{head}:{relpath}"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return "deleted"
    return hashlib.sha256(proc.stdout).hexdigest()


def check_freeze(
    repo_root: pathlib.Path,
    *,
    base_tag: str = "v0.2.0",
    head: str = "HEAD",
    base_ref: str | None = None,
    allow_frozen_fix: bool = False,
    include_tests: bool = False,
    check_worktree: bool = True,
    manifest_relpath: pathlib.Path = DEFAULT_MANIFEST_RELPATH,
) -> FreezeCheckResult:
    """Verify frozen-crate sources, ``frozen-fix`` authorization, & governance.

    Args:
        repo_root: Path to the git repository root.
        base_tag: Frozen baseline tag (default ``v0.2.0``).
        head: Revision to verify (default ``HEAD``).
        base_ref: Optional pull-request base ref for PR authorization checks.
        allow_frozen_fix: Whether the PR carries the ``frozen-fix`` label.
        include_tests: Also treat ``crates/<frozen>/tests/**`` as frozen.
        check_worktree: Include staged, unstaged, and untracked files.
        manifest_relpath: Repository-relative path to ``frozen_fixes.toml``.

    Returns:
        Structured :class:`FreezeCheckResult`.
    """
    root = repo_root.resolve()
    violations: list[str] = []
    frozen_crates: tuple[str, ...] = ()
    shared_crates: tuple[str, ...] = ()
    changed_frozen: tuple[str, ...] = ()
    modified_frozen_tests: tuple[str, ...] = ()
    registered_count = 0

    def _fail(msgs: Sequence[str]) -> FreezeCheckResult:
        return FreezeCheckResult(
            ok=False,
            base_tag=base_tag,
            head=head,
            frozen_crates=frozen_crates,
            shared_crates=shared_crates,
            changed_frozen_paths=changed_frozen,
            modified_frozen_tests=modified_frozen_tests,
            registered_fix_count=registered_count,
            violations=tuple(msgs),
        )

    use_wt = check_worktree and head == "HEAD"
    if use_wt:
        rules_path = root / RULES_RELPATH
        try:
            rules_text = rules_path.read_text(encoding="utf-8")
        except OSError as exc:
            return _fail([f"Failed to read {RULES_RELPATH}: {exc}"])
    else:
        rules_proc = _git(root, "show", f"{head}:{RULES_RELPATH.as_posix()}")
        if rules_proc.returncode != 0:
            return _fail(
                [
                    f"Failed to read {RULES_RELPATH} at {head!r}: "
                    f"{rules_proc.stderr.strip()}"
                ]
            )
        rules_text = rules_proc.stdout
    try:
        frozen_crates, shared_crates = parse_crate_lists(rules_text)
    except ValueError as exc:
        return _fail([f"Failed to parse {RULES_RELPATH}: {exc}"])

    manifest_path = root / manifest_relpath
    try:
        manifest = load_frozen_fixes(manifest_path, frozen_crates)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        return _fail([f"Invalid frozen-fix manifest: {exc}"])
    registered_count = len(manifest.fixes)
    if manifest.base_tag != base_tag:
        violations.append(
            f"Manifest base_tag {manifest.base_tag!r} does not match "
            f"--base-tag {base_tag!r}"
        )

    tag_check = _git(root, "rev-parse", "--verify", f"{base_tag}^{{commit}}")
    if tag_check.returncode != 0:
        violations.append(
            f"Base tag {base_tag!r} could not be resolved: "
            f"{tag_check.stderr.strip()}"
        )
        return _fail(violations)

    anc = _git(
        root, "merge-base", "--is-ancestor", f"{base_tag}^{{commit}}", head
    )
    if anc.returncode != 0:
        shallow = _git(root, "rev-parse", "--is-shallow-repository")
        if shallow.returncode == 0 and shallow.stdout.strip() == "true":
            violations.append(
                f"Base tag {base_tag!r} could not be verified as an ancestor "
                f"of {head!r} (shallow clone, history missing)"
            )
        else:
            violations.append(
                f"Base tag {base_tag!r} is not an ancestor of {head!r}"
            )
        return _fail(violations)

    try:
        base_tag_crate_dirs = _git_crate_dirs(root, f"{base_tag}^{{commit}}")
    except RuntimeError as exc:
        violations.append(str(exc))
        return _fail(violations)
    if not base_tag_crate_dirs:
        violations.append(
            f"No crate directories found under crates/ at {base_tag!r}"
        )
    else:
        classified = set(frozen_crates) | set(shared_crates)
        unclassified = sorted(base_tag_crate_dirs - classified)
        if unclassified:
            violations.append(
                f"{RULES_RELPATH} omits {base_tag} crate directory(ies) "
                f"from both frozen and shared lists: {unclassified}"
            )

    base_tag_frozen: tuple[str, ...] = ()
    bt_rules_proc = _git(
        root, "show", f"{base_tag}^{{commit}}:{RULES_RELPATH.as_posix()}"
    )
    if bt_rules_proc.returncode != 0:
        violations.append(
            f"Failed to read {RULES_RELPATH} at {base_tag!r}: "
            f"{bt_rules_proc.stderr.strip()}"
        )
    else:
        try:
            base_tag_frozen, _ = parse_crate_lists(bt_rules_proc.stdout)
        except ValueError as exc:
            violations.append(
                f"Failed to parse {RULES_RELPATH} at {base_tag!r}: {exc}"
            )

    merge_base: str | None = None
    merge_base_frozen: tuple[str, ...] = ()
    if base_ref is not None:
        mb = _git(root, "merge-base", base_ref, head)
        if mb.returncode != 0:
            violations.append(
                f"Could not compute merge-base between {base_ref!r} and "
                f"{head!r}: {mb.stderr.strip()}"
            )
        else:
            merge_base = mb.stdout.strip()
            mb_rules_proc = _git(
                root, "show", f"{merge_base}:{RULES_RELPATH.as_posix()}"
            )
            if mb_rules_proc.returncode != 0:
                violations.append(
                    f"Failed to read {RULES_RELPATH} at merge-base "
                    f"{merge_base!r} ({base_ref}): "
                    f"{mb_rules_proc.stderr.strip()}"
                )
            else:
                try:
                    merge_base_frozen, _ = parse_crate_lists(
                        mb_rules_proc.stdout
                    )
                except ValueError as exc:
                    violations.append(
                        f"Failed to parse {RULES_RELPATH} at merge-base "
                        f"{merge_base!r} ({base_ref}): {exc}"
                    )
                else:
                    removed = sorted(
                        set(merge_base_frozen) - set(frozen_crates)
                    )
                    added = sorted(set(frozen_crates) - set(merge_base_frozen))
                    if not allow_frozen_fix and (removed or added):
                        diff_parts: list[str] = []
                        if removed:
                            diff_parts.append(f"removed={removed}")
                        if added:
                            diff_parts.append(f"added={added}")
                        violations.append(
                            f"Pull request modifies the frozen crate list in "
                            f"{RULES_RELPATH} relative to {base_ref} without "
                            f"the 'frozen-fix' label (--allow-frozen-fix): "
                            f"{', '.join(diff_parts)}"
                        )

    guarded_frozen = tuple(
        sorted(
            set(frozen_crates) | set(base_tag_frozen) | set(merge_base_frozen)
        )
    )
    violations.extend(check_crate_governance(root, guarded_frozen))

    frozen_dirs = [f"crates/{c}" for c in guarded_frozen]
    frozen_test_dirs = [f"crates/{c}/tests" for c in guarded_frozen]
    raw_diff: set[str] = set()
    try:
        raw_diff.update(
            _git_paths_z(
                root,
                "diff",
                "--name-only",
                "--no-renames",
                "-z",
                f"{base_tag}^{{commit}}",
                head,
                "--",
                *frozen_dirs,
            )
        )
        if use_wt:
            raw_diff.update(
                _git_paths_z(
                    root,
                    "diff",
                    "--cached",
                    "--name-only",
                    "--no-renames",
                    "-z",
                    "HEAD",
                    "--",
                    *frozen_dirs,
                )
            )
            raw_diff.update(
                _git_paths_z(
                    root,
                    "diff",
                    "--name-only",
                    "--no-renames",
                    "-z",
                    "HEAD",
                    "--",
                    *frozen_dirs,
                )
            )
            raw_diff.update(
                _git_paths_z(
                    root,
                    "ls-files",
                    "--others",
                    "--exclude-standard",
                    "-z",
                    "--",
                    *frozen_dirs,
                )
            )
        test_diff_args = [
            "diff",
            "--name-only",
            "--no-renames",
            "--diff-filter=MD",
            "-z",
            f"{base_tag}^{{commit}}",
        ]
        if not use_wt:
            test_diff_args.append(head)
        test_diff_args.extend(["--", *frozen_test_dirs])
        raw_test_diff = _git_paths_z(root, *test_diff_args)
    except RuntimeError as exc:
        violations.append(str(exc))
        return _fail(violations)

    modified_frozen_tests = tuple(
        sorted(
            p
            for p in raw_test_diff
            if is_frozen_source_path(p, guarded_frozen, include_tests=True)
            and p.split("/")[2] == "tests"
        )
    )
    frozen_diff = sorted(
        p
        for p in raw_diff
        if is_frozen_source_path(p, guarded_frozen, include_tests=include_tests)
    )
    changed_frozen = tuple(frozen_diff)

    for relpath in frozen_diff:
        actual = _blob_sha256(root, head, relpath, check_worktree=use_wt)
        expected = manifest.expected_sha256.get(relpath)
        if expected is None:
            violations.append(
                f"Unregistered frozen-crate change relative to {base_tag}: "
                f"{relpath} (sha256={actual})"
            )
        elif expected != actual:
            violations.append(
                f"Frozen-crate digest mismatch for {relpath}: "
                f"manifest={expected}, actual={actual}"
            )

    diff_set = set(frozen_diff)
    for relpath, expected in sorted(manifest.expected_sha256.items()):
        if relpath in diff_set:
            continue
        actual = _blob_sha256(root, head, relpath, check_worktree=use_wt)
        if actual != expected:
            violations.append(
                f"Stale frozen-fix manifest entry for {relpath}: "
                f"manifest={expected}, actual={actual}"
            )

    if merge_base is not None:
        pr_changed: set[str] = set()
        try:
            pr_changed.update(
                _git_paths_z(
                    root,
                    "diff",
                    "--name-only",
                    "--no-renames",
                    "-z",
                    merge_base,
                    head,
                )
            )
            if use_wt:
                pr_changed.update(
                    _git_paths_z(
                        root,
                        "diff",
                        "--cached",
                        "--name-only",
                        "--no-renames",
                        "-z",
                        "HEAD",
                    )
                )
                pr_changed.update(
                    _git_paths_z(
                        root,
                        "diff",
                        "--name-only",
                        "--no-renames",
                        "-z",
                        "HEAD",
                    )
                )
                pr_changed.update(
                    _git_paths_z(
                        root,
                        "ls-files",
                        "--others",
                        "--exclude-standard",
                        "-z",
                    )
                )
        except RuntimeError as exc:
            violations.append(str(exc))
            return _fail(violations)

        pr_frozen = sorted(
            p
            for p in pr_changed
            if is_frozen_source_path(
                p, guarded_frozen, include_tests=include_tests
            )
        )
        manifest_norm = _normalize_posix(manifest_relpath.as_posix())
        manifest_touched = manifest_norm in pr_changed and bool(manifest.fixes)
        if not allow_frozen_fix and (pr_frozen or manifest_touched):
            details = list(pr_frozen)
            if manifest_touched:
                details.append(f"{manifest_norm} (non-empty fixes)")
            violations.append(
                "Pull request modifies frozen crate source(s) or "
                "registered fixes without the 'frozen-fix' label "
                f"(--allow-frozen-fix): {', '.join(details)}"
            )

    return FreezeCheckResult(
        ok=not violations,
        base_tag=base_tag,
        head=head,
        frozen_crates=frozen_crates,
        shared_crates=shared_crates,
        changed_frozen_paths=changed_frozen,
        modified_frozen_tests=modified_frozen_tests,
        registered_fix_count=registered_count,
        violations=tuple(violations),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify frozen mesa-26.4.1 crate sources against the v0.2.0 tag "
            "plus registered frozen-fix entries (#2209)."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path("."),
        help="Path to the repository root (default: current directory).",
    )
    parser.add_argument(
        "--base-tag",
        default="v0.2.0",
        help="Frozen baseline git tag (default: v0.2.0).",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        help="Target revision to check (default: HEAD).",
    )
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Optional PR base ref requiring --allow-frozen-fix on edits.",
    )
    parser.add_argument(
        "--allow-frozen-fix",
        action="store_true",
        help="Authorize PR edits to frozen sources / frozen_fixes.toml.",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="Also guard crates/<frozen>/tests/** directories.",
    )
    parser.add_argument(
        "--no-worktree",
        action="store_true",
        help="Inspect git objects only (ignore uncommitted worktree edits).",
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=DEFAULT_MANIFEST_RELPATH,
        help=(
            "Repository-relative path to the frozen-fixes manifest "
            f"(default: {DEFAULT_MANIFEST_RELPATH})."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON summary to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on pass and 1 on any violation."""
    args = build_parser().parse_args(argv)
    result = check_freeze(
        args.repo_root,
        base_tag=args.base_tag,
        head=args.head,
        base_ref=args.base_ref,
        allow_frozen_fix=args.allow_frozen_fix,
        include_tests=args.include_tests,
        check_worktree=not args.no_worktree,
        manifest_relpath=args.manifest,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        if result.ok:
            print(
                f"freeze guard: ok ({len(result.frozen_crates)} frozen crates "
                f"checked against {result.base_tag}, "
                f"{len(result.changed_frozen_paths)} registered path(s) "
                f"modified across {result.registered_fix_count} fix(es))"
            )
        else:
            print(
                f"freeze guard: FAILED ({len(result.violations)} "
                "violation(s)):",
                file=sys.stderr,
            )
            for msg in result.violations:
                print(f"  - {msg}", file=sys.stderr)
        if result.modified_frozen_tests:
            print(
                f"freeze guard: note: {len(result.modified_frozen_tests)} "
                f"modified/deleted {result.base_tag} frozen-crate test "
                "file(s):"
            )
            for path in result.modified_frozen_tests:
                print(f"  - {path}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
