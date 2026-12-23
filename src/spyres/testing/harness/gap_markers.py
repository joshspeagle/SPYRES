# SPDX-License-Identifier: GPL-3.0-or-later
"""Test skip/ignore scanners, gap TOML loaders, and upstream input guards."""

from __future__ import annotations

import ast
import dataclasses
import json
import os
import pathlib
import re
import tomllib
import warnings
from collections.abc import Sequence
from typing import Any, Literal

from spyres.testing.dashboard import _github

GapKind = Literal["rust_ignore", "python_xfail", "python_skip"]


GapRole = Literal["physics_gap", "campaign", "benchmark"]


DEFAULT_REPO_SLUG = "joshspeagle/SPYRES"


DEFAULT_TEST_GAPS_REL = pathlib.Path(
    "benchmarks/history_harness/known_gaps.toml"
)


DEFAULT_HISTORY_GAPS_REL = pathlib.Path(
    "benchmarks/history_harness/known_gaps.toml"
)


DEFAULT_GITHUB_SNAPSHOT_REL = pathlib.Path(
    "benchmarks/dashboard/github_snapshot.json"
)


_VALID_KINDS: frozenset[str] = frozenset(
    {"rust_ignore", "python_xfail", "python_skip"}
)


_VALID_ROLES: frozenset[str] = frozenset(
    {"physics_gap", "campaign", "benchmark"}
)


_OPT_OUT_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})


_RUST_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")


_RUST_IGNORE_RE = re.compile(
    r"#\s*\[\s*(?:cfg_attr\s*\([^]]*,\s*)?ignore"
    r'(?:\s*=\s*"([^"]*)")?\s*\)?\s*\]'
)


_RUST_FN_RE = re.compile(
    r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\("
)


_ISSUE_RE = re.compile(r"#([1-9][0-9]*)\b")


_VERDICT_ISSUE_RE = re.compile(r"\((#[1-9][0-9]*)\)\s*$")


_CARGO_OUTCOME_RE = re.compile(
    r"^test\s+([A-Za-z0-9_:<>]+)(?:\s+-\s+should panic)?\s+\.\.\.\s+"
    r"(ok|FAILED|ignored)\s*$"
)


@dataclasses.dataclass(frozen=True)
class DeclaredTestGap:
    """Single declared test-suppression record from ``known_gaps.toml``.

    Attributes:
        kind: Marker type (``rust_ignore``, ``python_xfail``, or
            ``python_skip``).
        file: Repository-relative POSIX path to the test source file.
        test_name: Function or class name carrying the marker.
        issue: Primary owning open issue tag (``#<number>``).
        crate: Cargo package name for Rust tests, or ``None`` for Python.
        role: Functional category (``physics_gap``, ``campaign``, or
            ``benchmark``).
        expect_fail_when_run: Whether passing under ``cargo test -- --ignored``
            must fail the gate as a stale gap; if ``False``, failing under
            ``--ignored`` triggers an unexpected failure violation.
        reason: Human-readable explanation anchored to open work.
    """

    kind: GapKind
    file: str
    test_name: str
    issue: str
    crate: str | None
    role: GapRole
    expect_fail_when_run: bool
    reason: str

    @property
    def key(self) -> tuple[str, str, str]:
        """Unique ``(kind, file, test_name)`` identifier."""
        return (self.kind, self.file, self.test_name)


@dataclasses.dataclass(frozen=True)
class DiscoveredMarker:
    """Test suppression marker extracted from Rust or Python source.

    Attributes:
        kind: Marker type (``rust_ignore``, ``python_xfail``, or
            ``python_skip``).
        file: Repository-relative POSIX path to the source file.
        line: 1-based source line number of the attribute or decorator.
        test_name: Annotated Rust function or Python function/class name.
        issues: Issue tags (``#<number>``) parsed from the marker metadata.
        reason: Extracted attribute or decorator text.
    """

    kind: GapKind
    file: str
    line: int
    test_name: str
    issues: tuple[str, ...]
    reason: str

    @property
    def key(self) -> tuple[str, str, str]:
        """Unique ``(kind, file, test_name)`` identifier."""
        return (self.kind, self.file, self.test_name)


@dataclasses.dataclass(frozen=True)
class KnownGapsAuditResult:
    """Outcome summary of the bijective known-gaps verification gate."""

    declared_count: int
    discovered_count: int
    undeclared_markers: tuple[str, ...]
    stale_declarations: tuple[str, ...]
    duplicate_declarations: tuple[str, ...]
    unlinked_markers: tuple[str, ...]
    issue_mismatches: tuple[str, ...]
    closed_issue_violations: tuple[str, ...]
    unknown_issue_violations: tuple[str, ...]
    unexpected_passes: tuple[str, ...]
    unexpected_failures: tuple[str, ...]
    undeclared_ignored_runs: tuple[str, ...]
    missing_ignored_runs: tuple[str, ...]
    history_gap_issue_violations: tuple[str, ...]
    imperative_python_skips: tuple[str, ...]
    fail_on_imperative_skips: bool = False
    harness_reports_checked: int = 0
    history_passes: tuple[str, ...] = ()
    history_only_passes: tuple[str, ...] = ()
    history_tolerance_passes: tuple[str, ...] = ()
    history_declared_gaps: tuple[str, ...] = ()
    inconclusive_harness_cases: tuple[str, ...] = ()
    undeclared_non_identical_cases: tuple[str, ...] = ()
    stale_history_gaps: tuple[str, ...] = ()
    require_bit_identical_evidence: bool = False
    require_non_empty_harness: bool = False
    require_photo_restart: bool = False
    min_photo_restarts: int | None = None

    @property
    def only_unexpected_passes(self) -> bool:
        """Whether the gate's only finding is gaps that now pass cleanly.

        The nightly campaign reports this improvement with its own exit
        status so that it asks for the ledger to be updated instead of
        raising the regression alert (#682).
        """
        if self.ok or not (self.unexpected_passes or self.stale_history_gaps):
            return False
        return dataclasses.replace(
            self, unexpected_passes=(), stale_history_gaps=()
        ).ok

    @property
    def ok(self) -> bool:
        """Whether all bijective, issue, execution, and harness checks pass."""
        if self.fail_on_imperative_skips and self.imperative_python_skips:
            return False
        return not any(
            (
                self.undeclared_markers,
                self.stale_declarations,
                self.duplicate_declarations,
                self.unlinked_markers,
                self.issue_mismatches,
                self.closed_issue_violations,
                self.unknown_issue_violations,
                self.unexpected_passes,
                self.unexpected_failures,
                self.undeclared_ignored_runs,
                self.missing_ignored_runs,
                self.history_gap_issue_violations,
                self.inconclusive_harness_cases,
                self.undeclared_non_identical_cases,
                self.stale_history_gaps,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit findings into a JSON-compatible dictionary."""
        return {
            "ok": self.ok,
            "declared_count": self.declared_count,
            "discovered_count": self.discovered_count,
            "undeclared_markers": list(self.undeclared_markers),
            "stale_declarations": list(self.stale_declarations),
            "duplicate_declarations": list(self.duplicate_declarations),
            "unlinked_markers": list(self.unlinked_markers),
            "issue_mismatches": list(self.issue_mismatches),
            "closed_issue_violations": list(self.closed_issue_violations),
            "unknown_issue_violations": list(self.unknown_issue_violations),
            "unexpected_passes": list(self.unexpected_passes),
            "unexpected_failures": list(self.unexpected_failures),
            "undeclared_ignored_runs": list(self.undeclared_ignored_runs),
            "missing_ignored_runs": list(self.missing_ignored_runs),
            "history_gap_issue_violations": list(
                self.history_gap_issue_violations
            ),
            "imperative_python_skips": list(self.imperative_python_skips),
            "fail_on_imperative_skips": self.fail_on_imperative_skips,
            "harness_reports_checked": self.harness_reports_checked,
            "history_passes": list(self.history_passes),
            "history_only_passes": list(self.history_only_passes),
            "history_tolerance_passes": list(self.history_tolerance_passes),
            "history_declared_gaps": list(self.history_declared_gaps),
            "inconclusive_harness_cases": list(self.inconclusive_harness_cases),
            "undeclared_non_identical_cases": list(
                self.undeclared_non_identical_cases
            ),
            "stale_history_gaps": list(self.stale_history_gaps),
            "require_bit_identical_evidence": (
                self.require_bit_identical_evidence
            ),
            "require_non_empty_harness": self.require_non_empty_harness,
            "require_photo_restart": self.require_photo_restart,
            "min_photo_restarts": self.min_photo_restarts,
        }


def require_zero_skips_enabled() -> bool:
    """Return whether strict non-vacuous zero-skip enforcement is active.

    Defaults to ``True`` unless ``SPYRES_REQUIRE_ZERO_SKIPS`` is explicitly
    set to ``0``, ``false``, ``no``, or ``off`` for local partial runs.
    """
    raw = os.environ.get("SPYRES_REQUIRE_ZERO_SKIPS", "").strip().lower()
    return raw not in _OPT_OUT_VALUES


def require_upstream_file(
    path: pathlib.Path, *, label: str = "upstream test input"
) -> bool:
    """Verify an upstream MESA test file exists under zero-skip enforcement.

    Args:
        path: Filesystem path expected from ``MESA_DIR`` or bundled inputs.
        label: Descriptive label included in the assertion message.

    Returns:
        ``True`` if ``path`` exists on disk, or ``False`` only when
        ``SPYRES_REQUIRE_ZERO_SKIPS`` is explicitly opted out and ``MESA_DIR``
        is unset.

    Raises:
        AssertionError: If ``path`` is missing while ``MESA_DIR`` is set or
            zero-skip enforcement is enabled.
    """
    if path.is_file():
        return True
    has_mesa_dir = bool(os.environ.get("MESA_DIR", "").strip())
    if has_mesa_dir or require_zero_skips_enabled():
        raise AssertionError(
            f"Missing required {label}: {path}. Set MESA_DIR or run "
            "'python -m spyres.data.fetch fetch --include-test-inputs' "
            "(or set SPYRES_REQUIRE_ZERO_SKIPS=0 to opt out locally)."
        )
    _warn_not_run(f"{label} {path}")
    return False


def _warn_not_run(what: str) -> None:
    """Say on stderr that a test body is not being run for lack of inputs.

    Only reachable with ``SPYRES_REQUIRE_ZERO_SKIPS`` opted out. The
    calling test then returns without checking anything, so it is reported
    as passed; this warning is what makes that visible.
    """
    warnings.warn(
        f"NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out): missing {what}; "
        "the calling test checks nothing and is not evidence of anything",
        RuntimeWarning,
        stacklevel=3,
    )


def require_mesa_test_inputs_dir() -> pathlib.Path | None:
    """Resolve ``MESA_DIR`` or cached ``mesa_test_inputs`` without skipping.

    Returns:
        Resolved directory containing ``star/test_suite``, or ``None`` only
        when ``SPYRES_REQUIRE_ZERO_SKIPS`` is explicitly opted out and the
        directory is absent on disk.

    Raises:
        AssertionError: If ``star/test_suite`` is missing while ``MESA_DIR``
            is set or zero-skip enforcement is enabled.
    """
    from spyres.data import fetch

    env_dir = os.environ.get("MESA_DIR", "").strip()
    root = (
        pathlib.Path(env_dir)
        if env_dir
        else fetch.resolve_mesa_test_inputs_dir()
    )
    if (root / "star" / "test_suite").is_dir():
        return root
    if env_dir or require_zero_skips_enabled():
        raise AssertionError(
            f"Missing required upstream MESA test inputs under {root}. "
            "Set MESA_DIR or run "
            "'python -m spyres.data.fetch fetch --include-test-inputs' "
            "(or set SPYRES_REQUIRE_ZERO_SKIPS=0 to opt out locally)."
        )
    _warn_not_run(f"upstream MESA test inputs under {root}")
    return None


def _skip_rust_attribute(text: str, start: int) -> int:
    """Advance past a ``#[...]`` attribute starting at ``start``."""
    pos = start + 2
    depth = 1
    in_str = False
    escaped = False
    n = len(text)
    while pos < n and depth > 0:
        ch = text[pos]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        pos += 1
    return pos


def _find_following_rust_fn(cleaned: str, start: int) -> str | None:
    """Find the Rust ``fn <name>`` declaration following an attribute."""
    pos = start
    n = len(cleaned)
    while pos < n:
        while pos < n and cleaned[pos].isspace():
            pos += 1
        if cleaned.startswith("#[", pos):
            pos = _skip_rust_attribute(cleaned, pos)
            continue
        match = _RUST_FN_RE.match(cleaned, pos)
        if match is not None:
            return match.group(1)
        return None
    return None


def extract_rust_test_ignores(
    raw_text: str, rel_path: str
) -> list[DiscoveredMarker]:
    """Extract ``#[ignore]`` markers and their test function names from Rust."""
    if "ignore" not in raw_text:
        return []
    cleaned = _RUST_COMMENT_RE.sub(
        lambda m: "\n" * m.group(0).count("\n"), raw_text
    )
    markers: list[DiscoveredMarker] = []
    for match in _RUST_IGNORE_RE.finditer(cleaned):
        line = cleaned.count("\n", 0, match.start()) + 1
        reason = match.group(1) or ""
        test_name = _find_following_rust_fn(cleaned, match.end()) or "<unknown>"
        issues = tuple(
            f"#{num}"
            for num in sorted({int(tok) for tok in _ISSUE_RE.findall(reason)})
        )
        markers.append(
            DiscoveredMarker(
                kind="rust_ignore",
                file=rel_path,
                line=line,
                test_name=test_name,
                issues=issues,
                reason=reason,
            )
        )
    return markers


def _scan_python_file(
    source: str, rel_path: str
) -> tuple[list[DiscoveredMarker], list[str]]:
    """Extract suppression decorators and imperative skips in one AST pass."""
    if "xfail" not in source and "skip" not in source:
        return [], []
    tree = ast.parse(source, filename=rel_path)
    markers: list[DiscoveredMarker] = []
    imp_skips: list[str] = []
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            for dec in node.decorator_list:
                seg = ast.get_source_segment(source, dec) or ""
                mark_match = re.search(r"\bmark\.(xfail|skip|skipif)\b", seg)
                if mark_match is None:
                    continue
                kind: GapKind = (
                    "python_xfail"
                    if mark_match.group(1) == "xfail"
                    else "python_skip"
                )
                issues = tuple(
                    f"#{num}"
                    for num in sorted(
                        {int(tok) for tok in _ISSUE_RE.findall(seg)}
                    )
                )
                markers.append(
                    DiscoveredMarker(
                        kind=kind,
                        file=rel_path,
                        line=int(dec.lineno),
                        test_name=node.name,
                        issues=issues,
                        reason=" ".join(seg.split()),
                    )
                )
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr in {"skip", "xfail", "importorskip"}
                and isinstance(func.value, ast.Name)
                and func.value.id == "pytest"
            ):
                imp_skips.append(f"{rel_path}:{node.lineno}")
    return markers, sorted(imp_skips)


def extract_python_test_markers(
    source: str, rel_path: str
) -> list[DiscoveredMarker]:
    """Extract ``@pytest.mark.{xfail,skip,skipif}`` decorators via AST."""
    return _scan_python_file(source, rel_path)[0]


def scan_imperative_python_skips(root: pathlib.Path) -> list[str]:
    """Return ``file:line`` for runtime skip, xfail and importorskip calls."""
    return _discover_repo_test_state(root)[1]


def _discover_repo_test_state(
    root: pathlib.Path,
) -> tuple[list[DiscoveredMarker], list[str]]:
    """Scan Rust crates once and Python sources in a single AST pass."""
    markers: list[DiscoveredMarker] = []
    imp_skips: list[str] = []
    crates_dir = root / "crates"
    if crates_dir.is_dir():
        for rs_path in sorted(crates_dir.rglob("*.rs")):
            rel = rs_path.relative_to(root).as_posix()
            markers.extend(
                extract_rust_test_ignores(
                    rs_path.read_text(encoding="utf-8"), rel
                )
            )
    for sub in ("tests", "src/spyres"):
        sub_dir = root / sub
        if not sub_dir.is_dir():
            continue
        for py_path in sorted(sub_dir.rglob("*.py")):
            rel = py_path.relative_to(root).as_posix()
            py_markers, py_skips = _scan_python_file(
                py_path.read_text(encoding="utf-8"), rel
            )
            markers.extend(py_markers)
            imp_skips.extend(py_skips)
    return markers, sorted(imp_skips)


def discover_repo_test_markers(root: pathlib.Path) -> list[DiscoveredMarker]:
    """Scan all Rust crates and Python sources for test suppression markers."""
    return _discover_repo_test_state(root)[0]


def _parse_declared_gap_item(
    item: Any, idx: int, toml_path: pathlib.Path
) -> DeclaredTestGap:
    """Validate and construct one :class:`DeclaredTestGap` TOML row."""
    if not isinstance(item, dict):
        raise ValueError(f"gaps[{idx}] must be a table in {toml_path}")
    kind = str(item.get("kind", "")).strip()
    if kind not in _VALID_KINDS:
        raise ValueError(f"gaps[{idx}].kind invalid: {kind!r}")
    file_rel = str(item.get("file", "")).strip().replace("\\", "/")
    test_name = str(item.get("test_name", "")).strip()
    issue = str(item.get("issue", "")).strip()
    if not file_rel or not test_name:
        raise ValueError(f"gaps[{idx}] requires non-empty file/test_name")
    if not re.fullmatch(r"#[1-9][0-9]*", issue):
        raise ValueError(
            f"gaps[{idx}].issue must match '#<number>', got {issue!r}"
        )
    crate_val = item.get("crate")
    crate = str(crate_val).strip() if crate_val is not None else None
    if kind == "rust_ignore" and not crate:
        raise ValueError(f"gaps[{idx}] rust_ignore requires 'crate'")
    role = str(item.get("role", "physics_gap")).strip()
    if role not in _VALID_ROLES:
        raise ValueError(f"gaps[{idx}].role invalid: {role!r}")
    reason = str(item.get("reason", "")).strip()
    if not reason:
        raise ValueError(f"gaps[{idx}].reason must be non-empty")
    return DeclaredTestGap(
        kind=kind,  # type: ignore[arg-type]
        file=file_rel,
        test_name=test_name,
        issue=issue,
        crate=crate,
        role=role,  # type: ignore[arg-type]
        expect_fail_when_run=bool(item.get("expect_fail_when_run", True)),
        reason=reason,
    )


def load_declared_test_gaps(
    toml_path: pathlib.Path,
) -> tuple[list[DeclaredTestGap], list[str]]:
    """Parse ``[[test_gaps]]`` from ``known_gaps.toml`` and validate fields.

    Args:
        toml_path: Path to the TOML declaration file.

    Returns:
        Tuple ``(gaps, duplicate_keys)``.

    Raises:
        FileNotFoundError: If ``toml_path`` does not exist.
        ValueError: If any record violates required schema constraints.
    """
    if not toml_path.is_file():
        raise FileNotFoundError(
            f"Declared test-gaps file not found: {toml_path}"
        )
    raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    if "test_gaps" in raw:
        entries = raw["test_gaps"]
        if not isinstance(entries, list):
            raise ValueError(
                f"'test_gaps' must be an array of tables in {toml_path}"
            )
    else:
        raw_gaps = raw.get("gaps", [])
        if not isinstance(raw_gaps, list):
            raise ValueError(
                f"'gaps' must be an array of tables in {toml_path}"
            )
        entries = [
            item
            for item in raw_gaps
            if isinstance(item, dict) and "kind" in item
        ]

    seen: set[tuple[str, str, str]] = set()
    duplicates: list[str] = []
    gaps: list[DeclaredTestGap] = []
    for idx, item in enumerate(entries):
        gap = _parse_declared_gap_item(item, idx, toml_path)
        if gap.key in seen:
            duplicates.append(f"{gap.kind}:{gap.file}::{gap.test_name}")
        else:
            seen.add(gap.key)
            gaps.append(gap)
    return gaps, duplicates


def _record_issue_state(
    states: dict[int, str], number: object, state: object, source: str
) -> None:
    """Store one snapshot issue state; two different states are an error.

    Raises:
        ValueError: If ``number`` is not an integer, ``state`` is not a
            string, or the snapshot gives the issue two different states.
    """
    if isinstance(number, bool) or not isinstance(number, int):
        raise ValueError(
            f"GitHub snapshot {source}: issue number {number!r} is not an "
            "integer"
        )
    if not isinstance(state, str):
        raise ValueError(
            f"GitHub snapshot {source}: issue #{number} state {state!r} is "
            "not a string"
        )
    new = state.lower()
    if states.get(number, new) != new:
        raise ValueError(
            f"GitHub snapshot gives issue #{number} two states: "
            f"{states[number]!r} and {new!r} ({source})"
        )
    states[number] = new


def _snapshot_issue_list(snap: dict[str, Any], key: str) -> list[Any]:
    """The list ``snap[key]``, or an error naming the malformed key."""
    items = snap.get(key, [])
    if not isinstance(items, list) or not all(
        isinstance(item, dict) and "number" in item and "state" in item
        for item in items
    ):
        raise ValueError(
            f"GitHub snapshot key {key!r} must be a list of objects with "
            "'number' and 'state'"
        )
    return items


def load_issue_states(
    root: pathlib.Path,
    *,
    extra_issue_numbers: Sequence[int] = (),
    fetch_github_api: bool = False,
    repo_slug: str = DEFAULT_REPO_SLUG,
) -> dict[int, str]:
    """Load issue open/closed states from snapshot and optionally GitHub API."""
    states: dict[int, str] = {}
    snap_path = root / DEFAULT_GITHUB_SNAPSHOT_REL
    if snap_path.is_file():
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        for key in ("tracker_issue", "backlog_issue"):
            if isinstance(snap.get(key), int):
                _record_issue_state(states, snap[key], "open", key)
        for phase in snap.get("phases_140", []):
            for item in phase.get("issues", []):
                _record_issue_state(
                    states, int(item["number"]), item["state"], "phases_140"
                )
        for key in ("deferred_169", "parity_726", "known_gaps_issues"):
            for item in _snapshot_issue_list(snap, key):
                number = item["number"]
                _record_issue_state(
                    states,
                    number if key == "known_gaps_issues" else int(number),
                    item["state"],
                    key,
                )

    if fetch_github_api:
        del extra_issue_numbers
        for item in _github._gh_api_paged(
            f"repos/{repo_slug}/issues?state=all"
        ):
            if "pull_request" not in item:
                states[int(item["number"])] = str(
                    item.get("state", "unknown")
                ).lower()
    return states
