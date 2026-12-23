#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fail-closed CI check for the ``Map-Impact:`` pull-request trailer (#1837).

Validates that pull requests touching migration-map files, routine-map
dashboard inputs, library crate sources, or Python package sources declare an
accurate ``Map-Impact:`` trailer consistent with the changed file list.

Usage:
    python3 scripts/ci/check_map_impact.py --paths-file changed.txt \\
        --body-env PR_BODY
    python3 scripts/ci/check_map_impact.py --paths-file - \\
        --body-file pr_body.md --repo-root . --event pull_request
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import os
import pathlib
import re
import sys
from collections.abc import Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MAP_DIR_REL = "benchmarks/migration_map"
ALLOWLIST_REL = "benchmarks/migration_map_evidence_allowlist.toml"
RATCHET_REL = "benchmarks/migration_map_unevidenced_ratchet.toml"
ROUTINE_INVENTORY_REL = "benchmarks/dashboard/routine_inventory.json"
PORT_STATUS_NA_PREFIX = "benchmarks/dashboard/port_status_na/"
PORT_MANIFEST_PREFIX = "benchmarks/dashboard/port_manifest/"
ROUTINES_MAP_REL = "benchmarks/migration_map/routines.toml"
MIGRATE_DIR_PREFIX = "src/spyres/migrate/"
SPYRES_PY_PREFIX = "src/spyres/"
AGGREGATE_TARGETS: frozenset[str] = frozenset(
    {"benchmarks/migration_map", "migration_map"}
)
CONVERTER_TARGETS: frozenset[str] = frozenset({"converter", "extras"})

_CRATE_SRC_RE = re.compile(r"^crates/[^/]+/src/")
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")
_FENCE_CLOSE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})[ \t]*$")
_TRAILER_LINE_RE = re.compile(r"^[ \t]*Map-Impact:(.*)$")
_NONE_FORM_RE = re.compile(
    r"^none(?:\s*\((.*)\)|\s*:\s*(.*)|\s+-\s*(.*))?$",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"\s*;\s*|\s*,\s*(?=[^:,;]+:)")
_ANGLE_PLACEHOLDER_RE = re.compile(r"<[^<>]+>")
_WORD_PLACEHOLDER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:TBD|TODO|N/A)(?![A-Za-z0-9_])", re.IGNORECASE
)
_GLOB_CHARS = frozenset({"*", "?", "["})


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """Outcome of checking a pull-request body against changed paths."""

    ok: bool
    triggered: bool
    message: str
    errors: tuple[str, ...] = ()


def normalize_repo_path(raw: str) -> str:
    """Normalize a changed-file path to repo-relative POSIX form."""
    path = raw.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def is_map_path(path: str) -> bool:
    """Return ``True`` for map dir, ratchet, or legacy allowlist paths."""
    norm = normalize_repo_path(path)
    return norm.startswith(f"{MAP_DIR_REL}/") or norm in {
        ALLOWLIST_REL,
        RATCHET_REL,
    }


def is_map_fragment_or_allowlist(path: str) -> bool:
    """Return ``True`` for map ``*.toml``, ratchet, or legacy allowlist."""
    norm = normalize_repo_path(path)
    return (
        norm.startswith(f"{MAP_DIR_REL}/") and norm.endswith(".toml")
    ) or norm in {ALLOWLIST_REL, RATCHET_REL}


def is_routine_map_input(path: str) -> bool:
    """Return ``True`` for routine-map dashboard input files.

    Matches ``benchmarks/dashboard/routine_inventory.json``,
    ``benchmarks/dashboard/port_status_na/**``, and
    ``benchmarks/dashboard/port_manifest/**``.
    """
    norm = normalize_repo_path(path)
    return norm == ROUTINE_INVENTORY_REL or norm.startswith(
        (PORT_STATUS_NA_PREFIX, PORT_MANIFEST_PREFIX)
    )


def is_map_impact_trigger(path: str) -> bool:
    """Return ``True`` when a changed path requires a ``Map-Impact:`` trailer.

    Triggers on ``benchmarks/migration_map/**``,
    ``benchmarks/migration_map_unevidenced_ratchet.toml``,
    ``benchmarks/migration_map_evidence_allowlist.toml``,
    ``benchmarks/dashboard/routine_inventory.json``,
    ``benchmarks/dashboard/port_status_na/**``,
    ``benchmarks/dashboard/port_manifest/**``,
    ``crates/<crate>/src/**`` (excluding ``crates/<crate>/tests/**``), and
    ``src/spyres/**``.
    """
    norm = normalize_repo_path(path)
    if is_map_path(norm) or is_routine_map_input(norm):
        return True
    if norm.startswith(SPYRES_PY_PREFIX):
        return True
    return _CRATE_SRC_RE.match(norm) is not None


def _strip_html_comments_from_line(line: str) -> tuple[str, bool]:
    """Remove HTML comments from one line and report unclosed comment state."""
    out: list[str] = []
    pos = 0
    while pos < len(line):
        start = line.find("<!--", pos)
        if start == -1:
            out.append(line[pos:])
            return "".join(out), False
        out.append(line[pos:start])
        end = line.find("-->", start + 4)
        if end == -1:
            return "".join(out), True
        pos = end + 3
    return "".join(out), False


def extract_map_impact_values(body: str) -> list[str]:
    """Extract canonical ``Map-Impact:`` values outside fences and comments."""
    values: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    in_comment = False

    for raw_line in body.splitlines():
        if fence_char is not None:
            close_m = _FENCE_CLOSE_RE.match(raw_line)
            if (
                close_m is not None
                and close_m.group(1)[0] == fence_char
                and len(close_m.group(1)) >= fence_len
            ):
                fence_char = None
                fence_len = 0
            continue

        line = raw_line
        if in_comment:
            end_idx = line.find("-->")
            if end_idx == -1:
                continue
            line = line[end_idx + 3 :]
            in_comment = False

        open_m = _FENCE_OPEN_RE.match(line)
        if open_m is not None:
            fence_char = open_m.group(1)[0]
            fence_len = len(open_m.group(1))
            continue

        cleaned, in_comment = _strip_html_comments_from_line(line)
        match = _TRAILER_LINE_RE.match(cleaned)
        if match is not None:
            values.append(match.group(1).strip())
    return values


def has_placeholder(text: str) -> bool:
    """Return ``True`` when text contains a template placeholder token."""
    stripped = text.strip()
    if not stripped:
        return True
    if "..." in stripped:
        return True
    if _ANGLE_PLACEHOLDER_RE.search(stripped) is not None:
        return True
    if _WORD_PLACEHOLDER_RE.search(stripped) is not None:
        return True
    return False


def _discover_existing_map_files(
    repo_root: pathlib.Path,
) -> tuple[set[str], set[str]]:
    """Return ``(toml_and_allowlist, all_map_files)`` repo-relative sets."""
    map_dir = repo_root / MAP_DIR_REL
    toml_files: set[str] = set()
    all_files: set[str] = set()
    if map_dir.is_dir():
        for entry in sorted(map_dir.iterdir()):
            if not entry.is_file():
                continue
            rel = f"{MAP_DIR_REL}/{entry.name}"
            all_files.add(rel)
            if entry.suffix == ".toml":
                toml_files.add(rel)
    for special_rel in (ALLOWLIST_REL, RATCHET_REL):
        special_path = repo_root / special_rel
        if special_path.is_file():
            toml_files.add(special_rel)
            all_files.add(special_rel)
    return toml_files, all_files


def _resolve_explicit_target(
    target: str,
    all_map_files: set[str],
    toml_files: set[str],
    changed_map_all: set[str] | None = None,
) -> str | None:
    """Resolve one non-glob target to a canonical repo-relative map path."""
    norm = normalize_repo_path(target)
    known = all_map_files | (changed_map_all or set())
    if norm.lower() == "allowlist" or norm == ALLOWLIST_REL:
        return ALLOWLIST_REL if ALLOWLIST_REL in known else None
    if (
        norm.lower() in {"ratchet", "unevidenced_ratchet"}
        or norm == RATCHET_REL
    ):
        return RATCHET_REL if RATCHET_REL in known else None
    if norm in all_map_files:
        return norm
    prefixed = f"{MAP_DIR_REL}/{norm}"
    if prefixed in all_map_files:
        return prefixed
    if not norm.endswith(".toml") and "/" not in norm:
        with_ext = f"{MAP_DIR_REL}/{norm}.toml"
        if with_ext in toml_files:
            return with_ext
    return None


def _match_glob_target(
    target: str,
    changed_map_files: Sequence[str],
    all_map_files: set[str],
) -> list[str]:
    """Match a glob target against changed map files (path or basename)."""
    norm = normalize_repo_path(target)
    candidates = sorted(all_map_files | set(changed_map_files))
    matched_changed: list[str] = []
    changed_set = set(changed_map_files)
    for cand in candidates:
        base = pathlib.PurePosixPath(cand).name
        if fnmatch.fnmatchcase(cand, norm) or (
            "/" not in norm and fnmatch.fnmatchcase(base, norm)
        ):
            if cand in changed_set:
                matched_changed.append(cand)
    return matched_changed


def _split_clauses(value: str) -> tuple[list[str], str | None]:
    """Split a target/summary trailer into non-empty clauses."""
    trimmed = value.strip()
    if trimmed.startswith((";", ",")) or trimmed.endswith((";", ",")):
        return [], f"empty clause in Map-Impact trailer: {value!r}"
    clauses = _CLAUSE_SPLIT_RE.split(trimmed)
    if any(not clause.strip() for clause in clauses):
        return [], f"empty clause in Map-Impact trailer: {value!r}"
    return [c.strip() for c in clauses], None


def check_map_impact(
    changed_paths: Sequence[str],
    body: str,
    *,
    repo_root: pathlib.Path = REPO_ROOT,
) -> CheckResult:
    """Validate ``Map-Impact:`` trailer semantics for a pull request.

    Args:
        changed_paths: Repo-relative paths modified by the pull request.
        body: Pull-request description markdown text.
        repo_root: Repository checkout root containing
            ``benchmarks/migration_map/``.

    Returns:
        :class:`CheckResult` describing pass/fail outcome and diagnostics.
    """
    norm_paths = [normalize_repo_path(p) for p in changed_paths if p.strip()]
    if not norm_paths:
        return CheckResult(
            ok=False,
            triggered=False,
            message="Empty changed-paths list.",
            errors=("changed paths list is empty (failing closed)",),
        )

    map_dir = repo_root / MAP_DIR_REL
    if not map_dir.is_dir():
        return CheckResult(
            ok=False,
            triggered=False,
            message="Migration map directory missing.",
            errors=(f"missing directory: {MAP_DIR_REL}",),
        )

    triggers = [p for p in norm_paths if is_map_impact_trigger(p)]
    triggered = bool(triggers)
    values = extract_map_impact_values(body)

    if not triggered:
        if not values:
            return CheckResult(
                ok=True,
                triggered=False,
                message=(
                    "Map-Impact trailer not required "
                    "(no triggering paths changed)."
                ),
            )
        if len(values) > 1:
            return CheckResult(
                ok=False,
                triggered=False,
                message="Duplicate Map-Impact trailers.",
                errors=(
                    f"expected at most 1 Map-Impact: line, found {len(values)}",
                ),
            )
        if has_placeholder(values[0]):
            return CheckResult(
                ok=False,
                triggered=False,
                message="Invalid Map-Impact trailer.",
                errors=(
                    "Map-Impact: value is empty or contains a template "
                    f"placeholder: {values[0]!r}",
                ),
            )
        return CheckResult(
            ok=True,
            triggered=False,
            message="Map-Impact trailer present and valid (non-triggering PR).",
        )

    if len(values) == 0:
        return CheckResult(
            ok=False,
            triggered=True,
            message="Missing Map-Impact trailer.",
            errors=(
                "PR touches triggering path(s) "
                f"({', '.join(triggers[:5])}"
                f"{'...' if len(triggers) > 5 else ''}) "
                "but has no Map-Impact: line outside code fences/comments",
            ),
        )
    if len(values) > 1:
        return CheckResult(
            ok=False,
            triggered=True,
            message="Duplicate Map-Impact trailers.",
            errors=(
                f"expected exactly 1 Map-Impact: line, found {len(values)}",
            ),
        )

    value = values[0]
    if not value or has_placeholder(value):
        return CheckResult(
            ok=False,
            triggered=True,
            message="Invalid Map-Impact trailer.",
            errors=(
                "Map-Impact: value is empty or contains a template "
                f"placeholder: {value!r}",
            ),
        )

    changed_map_all = sorted({p for p in norm_paths if is_map_path(p)})
    changed_map_toml = sorted(
        {p for p in norm_paths if is_map_fragment_or_allowlist(p)}
    )
    changed_routine_inputs = sorted(
        {p for p in norm_paths if is_routine_map_input(p)}
    )
    changed_none_blockers = sorted(
        set(changed_map_all) | set(changed_routine_inputs)
    )
    has_migrate_change = any(
        p.startswith(MIGRATE_DIR_PREFIX) for p in norm_paths
    )

    none_match = _NONE_FORM_RE.match(value)
    if none_match is not None:
        reason_groups = [g for g in none_match.groups() if g is not None]
        if reason_groups:
            reason = reason_groups[0].strip()
            if has_placeholder(reason):
                return CheckResult(
                    ok=False,
                    triggered=True,
                    message="Invalid Map-Impact 'none' reason.",
                    errors=(
                        "Map-Impact: none reason is empty or placeholder: "
                        f"{value!r}",
                    ),
                )
        if changed_none_blockers:
            return CheckResult(
                ok=False,
                triggered=True,
                message="Map-Impact 'none' contradicts changed map files.",
                errors=(
                    "Map-Impact: declares 'none' but migration-map or "
                    "routine-map input file(s) changed: "
                    f"{', '.join(changed_none_blockers)}",
                ),
            )
        return CheckResult(
            ok=True,
            triggered=True,
            message=(
                "Map-Impact: none accepted (no migration-map or routine-map "
                "input files changed)."
            ),
        )

    clauses, split_err = _split_clauses(value)
    if split_err is not None:
        return CheckResult(
            ok=False,
            triggered=True,
            message="Malformed Map-Impact trailer.",
            errors=(split_err,),
        )

    toml_files, all_map_files = _discover_existing_map_files(repo_root)
    covered_map_files: set[str] = set()
    errors: list[str] = []

    for clause in clauses:
        raw_target, sep, raw_summary = clause.partition(":")
        if not sep:
            errors.append(
                f"Map-Impact clause missing '<target>: <summary>' colon: "
                f"{clause!r}"
            )
            continue
        target = raw_target.strip()
        if len(target) >= 2 and target[0] == "`" and target[-1] == "`":
            target = target[1:-1].strip()
        summary = raw_summary.strip()
        if not target or has_placeholder(target):
            errors.append(f"Map-Impact clause has invalid target: {clause!r}")
            continue
        if has_placeholder(summary):
            errors.append(
                f"Map-Impact clause for {target!r} has empty or placeholder "
                f"summary: {summary!r}"
            )
            continue

        target_norm = normalize_repo_path(target).rstrip("/")
        target_lower = target_norm.lower()

        if target_lower in CONVERTER_TARGETS:
            if not has_migrate_change:
                errors.append(
                    f"Map-Impact claims {target_lower!r} but no file under "
                    f"{MIGRATE_DIR_PREFIX} changed"
                )
            continue

        if target_norm in AGGREGATE_TARGETS:
            if not changed_map_all:
                errors.append(
                    f"Map-Impact claims {target!r} but no migration-map "
                    "file changed"
                )
            else:
                covered_map_files.update(changed_map_toml)
            continue

        if target_lower == "routines":
            matched_routines = [
                p
                for p in (ROUTINES_MAP_REL, *changed_routine_inputs)
                if p in changed_map_all or p in changed_routine_inputs
            ]
            if not matched_routines:
                errors.append(
                    f"Map-Impact names {ROUTINES_MAP_REL} but neither it nor "
                    "any routine-map input changed in this PR"
                )
            else:
                covered_map_files.update(matched_routines)
            continue

        if any(ch in _GLOB_CHARS for ch in target_norm):
            matched_changed = _match_glob_target(
                target_norm, changed_map_all, all_map_files
            )
            if not matched_changed:
                errors.append(
                    f"Map-Impact glob {target!r} matches zero changed "
                    "migration-map files"
                )
            else:
                covered_map_files.update(
                    p
                    for p in matched_changed
                    if is_map_fragment_or_allowlist(p)
                )
            continue

        resolved = _resolve_explicit_target(
            target_norm,
            all_map_files,
            toml_files,
            changed_map_all=set(changed_map_all),
        )
        if resolved is None:
            errors.append(
                f"Map-Impact target {target!r} does not match any existing "
                f"fragment under {MAP_DIR_REL}/, ratchet, allowlist, "
                "aggregate target, or converter/extras"
            )
            continue
        if resolved not in changed_map_all:
            errors.append(
                f"Map-Impact names {resolved} but that file did not change "
                "in this PR"
            )
            continue
        if is_map_fragment_or_allowlist(resolved):
            covered_map_files.add(resolved)

    required_map_files = set(changed_map_toml) | set(changed_routine_inputs)
    uncovered = sorted(required_map_files - covered_map_files)
    if uncovered:
        errors.append(
            "Changed migration-map or routine-map input file(s) not covered "
            f"by Map-Impact: {', '.join(uncovered)}"
        )

    if errors:
        return CheckResult(
            ok=False,
            triggered=True,
            message="Map-Impact trailer check failed.",
            errors=tuple(errors),
        )
    return CheckResult(
        ok=True,
        triggered=True,
        message=(
            f"Map-Impact trailer OK ({len(clauses)} clause(s), "
            f"{len(covered_map_files)} map file(s) covered)."
        ),
    )


def _read_paths_file(paths_arg: str) -> tuple[list[str] | None, str | None]:
    if paths_arg == "-":
        raw = sys.stdin.read()
    else:
        path = pathlib.Path(paths_arg)
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            return None, f"cannot read --paths-file {paths_arg!r}: {exc}"
    paths = [ln for ln in raw.splitlines() if ln.strip()]
    return paths, None


def _read_body(
    body_env: str | None,
    body_file: str | None,
) -> tuple[str | None, str | None]:
    if body_env is not None:
        return os.environ.get(body_env, ""), None
    assert body_file is not None
    path = pathlib.Path(body_file)
    try:
        return path.read_text(encoding="utf-8"), None
    except OSError as exc:
        return None, f"cannot read --body-file {body_file!r}: {exc}"


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for ``check_map_impact.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate the pull-request Map-Impact: trailer against changed "
            "paths."
        )
    )
    parser.add_argument(
        "--paths-file",
        required=True,
        help="File listing changed repo-relative paths (one per line), or '-'.",
    )
    body_group = parser.add_mutually_exclusive_group(required=True)
    body_group.add_argument(
        "--body-env",
        help="Environment variable containing the PR body markdown.",
    )
    body_group.add_argument(
        "--body-file",
        help="Path to a UTF-8 file containing the PR body markdown.",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root containing benchmarks/migration_map/.",
    )
    parser.add_argument(
        "--event",
        default="pull_request",
        help="GitHub Actions event name (default: pull_request).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning ``0`` on pass and ``1`` on failure."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.event != "pull_request":
        print(f"Map-Impact check skipped for event '{args.event}'.")
        return 0

    paths, paths_err = _read_paths_file(args.paths_file)
    if paths_err is not None or paths is None:
        print(f"ERROR: {paths_err}", file=sys.stderr)
        return 1

    body, body_err = _read_body(args.body_env, args.body_file)
    if body_err is not None or body is None:
        print(f"ERROR: {body_err}", file=sys.stderr)
        return 1

    result = check_map_impact(paths, body, repo_root=args.repo_root.resolve())
    if not result.ok:
        for err in result.errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(result.message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
