#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Classify MESA 26.4.1 engine callers for ``*_unwired`` routine_table rows.

Checks every ``level == "full"`` routine in ``routine_table`` whose
``rust_target`` references an ``unwired`` module against non-test, non-builder
MESA ``26.4.1`` Fortran sources using fixed-point call-graph reachability.
Routines reached from outside the unwired set are classified
``engine_called`` (requiring ``status = "partial"`` and an owning open issue);
remaining routines are classified ``library_only`` (retaining
``status = "ported"``).
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT: pathlib.Path = (
    REPO_ROOT / "benchmarks" / "migration_map_unwired_audit.toml"
)

_EXCLUDED_DIR_PARTS: frozenset[str] = frozenset(
    {
        "test",
        "test_suite",
        "work",
        "make",
        "build",
        "preprocessor",
        "plotter",
        "adiajobs",
        "include",
        "sample",
        "doc",
        "docs",
        "scripts",
    }
)
_FORTRAN_SUFFIXES: frozenset[str] = frozenset(
    {".f90", ".f", ".inc", ".dek", ".fypp", ".fpp"}
)
_WORD_RE: re.Pattern[str] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DECL_RE: re.Pattern[str] = re.compile(
    r"^\s*(?:(?:pure|elemental|recursive|impure|integer|real|logical|"
    r"character|type|class|double\s+precision)\b[^!]*\b)?"
    r"(?:subroutine|function|end\s+subroutine|end\s+function|public|private|"
    r"module\s+procedure|procedure\b|interface|end\s+interface|use\b|"
    r"external\b|intrinsic\b|parameter\b|common\b|dimension\b|data\b)",
    re.IGNORECASE,
)

DEFAULT_UNWIRED_ISSUE = "#2011"
_FILE_ISSUE_OVERRIDES: Mapping[str, str] = {
    "crates/spyres-star/src/diffusion/unwired.rs": "#2000",
    "crates/spyres-star/src/hydro/tdc_hydro_unwired.rs": "#2000",
}
_ROUTINE_ISSUE_OVERRIDES: Mapping[str, str] = {
    "star/other/other_rsp_build_model.f90::null_other_rsp_build_model": "#2010",
    "star/other/other_rsp_linear_analysis.f90::"
    "null_other_rsp_linear_analysis": "#2010",
    "astero/private/extras_support.f90::"
    "astero_how_many_extra_profile_columns": "#2009",
    "astero/private/extras_support.f90::"
    "astero_data_for_extra_profile_columns": "#2009",
}


def _owning_issue(mesa_name: str, rust_target: str) -> str:
    if mesa_name in _ROUTINE_ISSUE_OVERRIDES:
        return _ROUTINE_ISSUE_OVERRIDES[mesa_name]
    rust_file = rust_target.split("::", 1)[0]
    return _FILE_ISSUE_OVERRIDES.get(rust_file, DEFAULT_UNWIRED_ISSUE)


def _is_excluded_relpath(rel_posix: str) -> bool:
    for part in rel_posix.split("/"):
        if (
            part in _EXCLUDED_DIR_PARTS
            or part.startswith("dev_cases")
            or part.endswith("_builder")
        ):
            return True
    return False


def _index_mesa_code_lines(
    mesa_dir: pathlib.Path,
    bare_names: frozenset[str],
) -> dict[str, list[tuple[str, int, str]]]:
    occurrences: dict[str, list[tuple[str, int, str]]] = (
        collections.defaultdict(list)
    )
    for path in sorted(mesa_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _FORTRAN_SUFFIXES:
            continue
        rel = path.relative_to(mesa_dir).as_posix()
        if _is_excluded_relpath(rel):
            continue
        is_fixed = path.suffix.lower() == ".f"
        raw_lines = path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        idx = 0
        while idx < len(raw_lines):
            raw = raw_lines[idx]
            start_lno = idx + 1
            if is_fixed and raw and raw[0] in "cC*!":
                idx += 1
                continue
            code = raw.split("!", 1)[0].rstrip()
            if not is_fixed:
                while code.endswith("&") and idx + 1 < len(raw_lines):
                    idx += 1
                    nxt = raw_lines[idx].split("!", 1)[0].strip()
                    if nxt.startswith("&"):
                        nxt = nxt[1:].strip()
                    code = f"{code[:-1].rstrip()} {nxt}"
            idx += 1
            if not code.strip() or _DECL_RE.match(code):
                continue
            seen: set[str] = set()
            for match in _WORD_RE.finditer(code):
                word = match.group(0).lower()
                if word in bare_names and word not in seen:
                    seen.add(word)
                    occurrences[word].append((rel, start_lno, code))
    return occurrences


def _call_regex(bare_name: str) -> re.Pattern[str]:
    esc = re.escape(bare_name)
    return re.compile(
        rf"(?:\bcall\s+{esc}\b|(?<![%.\w]){esc}\s*\(|"
        rf"=>\s*{esc}\b|[(,]\s*{esc}\s*[,)])",
        re.IGNORECASE,
    )


def classify_unwired_routines(
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Classify all ``full`` unwired routine_table rows against ``mesa_dir``.

    Args:
        repo_root: Repository root containing ``benchmarks/dashboard/``.
        mesa_dir: MESA ``26.4.1`` source root or cached ``mesa_test_inputs``.

    Returns:
        Tuple ``(entries, summary)`` sorted deterministically by ``mesa_name``.
    """
    from spyres.testing.inventory import (
        port_manifest,
        routine_inventory,
        routine_table,
    )

    manifest = port_manifest.load_port_manifest_from_repo(repo_root)
    inv_path = repo_root / "benchmarks" / "dashboard" / "routine_inventory.json"
    inventory = routine_inventory.load_inventory(inv_path)
    records = routine_table.collect_routine_records(
        repo_root, manifest=manifest, inventory=inventory
    )

    inv_files = inventory.get("files", {})
    parent_spans: dict[tuple[str, str], tuple[int, int]] = {}
    for up_path, fdata in inv_files.items():
        for raw_rec in fdata.get("routines", ()):
            if not raw_rec[2]:
                parent_spans[(up_path, str(raw_rec[0]).lower())] = (
                    int(raw_rec[3]),
                    int(raw_rec[4]),
                )

    full_count = sum(1 for rec in records if rec.level == "full")
    all_unwired = [
        rec for rec in records if "unwired" in rec.rust_target.lower()
    ]
    full_unwired = [rec for rec in all_unwired if rec.level == "full"]

    unwired_meta: dict[str, tuple[str, str, str, int, int, str]] = {}
    spans_by_file: dict[str, list[tuple[int, int, str]]] = (
        collections.defaultdict(list)
    )
    for rec in all_unwired:
        mesa_name = f"{rec.upstream_path}::{rec.canonical_id}"
        parts = rec.canonical_id.split("::")
        bare = parts[-1]
        parent = parts[0] if len(parts) > 1 else ""
        unwired_meta[mesa_name] = (
            rec.upstream_path,
            bare,
            parent,
            rec.first,
            rec.last,
            rec.rust_target,
        )
        spans_by_file[rec.upstream_path].append(
            (rec.first, rec.last, mesa_name)
        )
    for span_list in spans_by_file.values():
        span_list.sort(key=lambda item: (item[1] - item[0], item[0]))

    def _enclosing_unwired(rel: str, lno: int) -> str | None:
        for lo, hi, mname in spans_by_file.get(rel, ()):
            if lo <= lno <= hi:
                return mname
        return None

    bare_names = frozenset(info[1].lower() for info in unwired_meta.values())
    occ = _index_mesa_code_lines(mesa_dir, bare_names)

    direct_engine: dict[str, str] = {}
    intra_callers: dict[str, list[tuple[str, str]]] = collections.defaultdict(
        list
    )
    for mesa_name in sorted(unwired_meta):
        up_path, bare, parent, lo, hi, _ = unwired_meta[mesa_name]
        call_re = _call_regex(bare)
        p_lo, p_hi = (
            parent_spans.get((up_path, parent.lower()), (1, 10**9))
            if parent
            else (0, 0)
        )
        for rel, lno, code in occ.get(bare.lower(), ()):
            if rel == up_path and lo <= lno <= hi:
                continue
            if parent and not (rel == up_path and p_lo <= lno <= p_hi):
                continue
            if not call_re.search(code):
                continue
            enc = _enclosing_unwired(rel, lno)
            if enc is None:
                direct_engine.setdefault(mesa_name, f"{rel}:{lno}")
            elif enc != mesa_name:
                intra_callers[mesa_name].append((enc, f"{rel}:{lno}"))

    engine_called = dict(direct_engine)
    changed = True
    while changed:
        changed = False
        for mesa_name in sorted(intra_callers):
            if mesa_name in engine_called:
                continue
            for src_name, loc in sorted(intra_callers[mesa_name]):
                if src_name in engine_called:
                    engine_called[mesa_name] = (
                        f"{loc} (via {engine_called[src_name]})"
                    )
                    changed = True
                    break

    entries: list[dict[str, str]] = []
    by_issue: dict[str, int] = {}
    engine_count = 0
    library_count = 0
    full_unwired_names = sorted(
        f"{rec.upstream_path}::{rec.canonical_id}" for rec in full_unwired
    )
    for mesa_name in full_unwired_names:
        rust_target = unwired_meta[mesa_name][5]
        call_path = engine_called.get(mesa_name)
        if call_path is not None:
            issue = _owning_issue(mesa_name, rust_target)
            entries.append(
                {
                    "mesa_name": mesa_name,
                    "classification": "engine_called",
                    "call_path": call_path,
                    "issue": issue,
                }
            )
            by_issue[issue] = by_issue.get(issue, 0) + 1
            engine_count += 1
        else:
            entries.append(
                {
                    "mesa_name": mesa_name,
                    "classification": "library_only",
                    "call_path": "",
                    "issue": "",
                }
            )
            library_count += 1

    summary: dict[str, Any] = {
        "unwired_total": len(full_unwired_names),
        "engine_called_partial": engine_count,
        "library_only_ported": library_count,
        "by_issue": dict(sorted(by_issue.items())),
        "routine_table_full_before_unwired_demotion": full_count,
        "routine_table_ported_rust_path_only": full_count - engine_count,
    }
    return entries, summary


def _toml_quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def render_audit_toml(entries: Sequence[Mapping[str, str]]) -> str:
    """Render deterministic TOML text for ``migration_map_unwired_audit``."""
    lines: list[str] = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        "# Generated by scripts/audit/classify_unwired_routines.py --write.",
        "# Do not edit by hand; rerun the script against MESA 26.4.1 sources.",
        "",
        "schema_version = 1",
    ]
    for entry in entries:
        lines.extend(
            [
                "",
                "[[entries]]",
                f"mesa_name = {_toml_quote(entry['mesa_name'])}",
                f"classification = {_toml_quote(entry['classification'])}",
                f"call_path = {_toml_quote(entry['call_path'])}",
                f"issue = {_toml_quote(entry['issue'])}",
            ]
        )
    return "\n".join(lines) + "\n"


def _load_existing_entries(path: pathlib.Path) -> list[dict[str, str]]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("entries", [])
    if not isinstance(rows, list):
        raise ValueError(f"{path}: 'entries' must be a list of tables")
    out: list[dict[str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: each entry must be a TOML table")
        out.append(
            {
                "mesa_name": str(row.get("mesa_name", "")),
                "classification": str(row.get("classification", "")),
                "call_path": str(row.get("call_path", "")),
                "issue": str(row.get("issue", "")),
            }
        )
    return out


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for ``classify_unwired_routines.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Classify MESA 26.4.1 engine callers for routine_table rows "
            "mapped to *_unwired Rust modules."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Path to MESA 26.4.1 source tree or cached mesa_test_inputs.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help=(
            "Output TOML path (defaults to "
            "<repo-root>/benchmarks/migration_map_unwired_audit.toml)."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write",
        action="store_true",
        help="Write the classified audit TOML to --output.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Compare computed classification against --output and exit 1 on "
        "drift.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit deterministic summary JSON on stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the unwired-routine classifier CLI."""
    args = build_parser().parse_args(argv)
    if args.mesa_dir is None:
        print("ERROR: --mesa-dir is required", file=sys.stderr)
        return 1
    mesa_dir = args.mesa_dir.resolve()
    if not mesa_dir.is_dir():
        print(
            f"ERROR: MESA directory does not exist: {mesa_dir}",
            file=sys.stderr,
        )
        return 1
    repo_root = args.repo_root.resolve()
    out_path = (
        args.output.resolve()
        if args.output is not None
        else repo_root / "benchmarks" / "migration_map_unwired_audit.toml"
    )

    try:
        entries, summary = classify_unwired_routines(repo_root, mesa_dir)
        rendered = render_audit_toml(entries)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    drift = False
    if args.write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    elif args.check:
        if not out_path.is_file():
            print(f"ERROR: missing audit file: {out_path}", file=sys.stderr)
            return 1
        try:
            existing_entries = _load_existing_entries(out_path)
        except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if existing_entries != entries:
            drift = True
            print(
                f"DRIFT: {out_path} differs from computed classification",
                file=sys.stderr,
            )

    if args.json:
        payload = {**summary, "drift": drift}
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Unwired routines: total={summary['unwired_total']}, "
            f"engine_called_partial={summary['engine_called_partial']}, "
            f"library_only_ported={summary['library_only_ported']}, "
            "routine_table_ported_rust_path_only="
            f"{summary['routine_table_ported_rust_path_only']}, "
            f"by_issue={summary['by_issue']}"
        )
    return 1 if drift else 0


if __name__ == "__main__":
    raise SystemExit(main())
