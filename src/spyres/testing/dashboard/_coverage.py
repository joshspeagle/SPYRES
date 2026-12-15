# SPDX-License-Identifier: GPL-3.0-or-later
"""Rust (``cargo llvm-cov``) and Python (``pytest --cov``) parsers (`#174`)."""

from __future__ import annotations

import datetime
import json
import pathlib
from typing import Any


def _is_rust_test_file(src_rel_parts: list[str]) -> bool:
    """Return ``True`` for test-only Rust modules under ``crates/*/src/``."""
    name = src_rel_parts[-1] if src_rel_parts else ""
    return (
        "unit_tests" in src_rel_parts
        or "tests" in src_rel_parts
        or name == "tests.rs"
        or name.endswith("_tests.rs")
    )


def parse_llvm_cov_summary(
    llvm_cov_json: dict[str, Any],
) -> dict[str, Any]:
    """Extract workspace and per-crate line coverage from ``cargo llvm-cov``.

    Excludes test-only Rust modules (``unit_tests/``, ``tests/``, ``tests.rs``,
    ``*_tests.rs``) so the headline measures non-test engine source (`#345`).

    Args:
        llvm_cov_json: Parsed JSON payload from
            ``cargo llvm-cov --json --summary-only``.

    Returns:
        Dictionary with ``overall`` and ``by_crate`` line-coverage records.
    """
    data_list = llvm_cov_json.get("data", [])
    if not data_list:
        raise ValueError("Empty data array in cargo llvm-cov JSON")
    entry = data_list[0]

    by_crate_accum: dict[str, list[int]] = {}
    for fitem in entry.get("files", []):
        fname = str(fitem.get("filename", "")).replace("\\", "/")
        marker = "/crates/"
        idx = fname.find(marker)
        if idx < 0:
            continue
        rest = fname[idx + len(marker) :]
        parts = rest.split("/")
        if len(parts) < 2 or parts[1] != "src":
            continue
        crate_name = parts[0]
        if crate_name == "spyres-py":
            continue
        if len(parts) > 2 and _is_rust_test_file(parts[2:]):
            continue
        lines_summary = fitem.get("summary", {}).get("lines", {})
        count = int(lines_summary.get("count", 0))
        covered = int(lines_summary.get("covered", 0))
        acc = by_crate_accum.setdefault(crate_name, [0, 0])
        acc[0] += count
        acc[1] += covered

    total_lines = sum(v[0] for v in by_crate_accum.values())
    total_covered = sum(v[1] for v in by_crate_accum.values())
    by_crate_rows: list[dict[str, Any]] = []
    for crate_name in sorted(by_crate_accum):
        cnt, cov = by_crate_accum[crate_name]
        pct = round(100.0 * cov / cnt, 1) if cnt else 0.0
        by_crate_rows.append(
            {
                "crate": crate_name,
                "lines": cnt,
                "covered": cov,
                "percent": pct,
            }
        )

    return {
        "tool": "cargo llvm-cov",
        "overall": {
            "lines": total_lines,
            "covered": total_covered,
            "percent": (
                round(100.0 * total_covered / total_lines, 1)
                if total_lines
                else 0.0
            ),
        },
        "by_crate": by_crate_rows,
    }


def parse_pytest_cov_json(
    pytest_cov_json: dict[str, Any],
) -> dict[str, Any]:
    """Extract package and subpackage statement coverage from ``coverage.py``.

    Args:
        pytest_cov_json: Parsed JSON payload from ``pytest --cov-report=json``.

    Returns:
        Dictionary with ``overall`` and ``by_subpackage`` statement coverage.
    """
    by_pkg_accum: dict[str, list[int]] = {}
    for raw_path, fdata in pytest_cov_json.get("files", {}).items():
        norm = str(raw_path).replace("\\", "/")
        marker = "src/spyres/"
        idx = norm.find(marker)
        if idx >= 0:
            rest = norm[idx + len(marker) :]
        elif norm.startswith("spyres/"):
            rest = norm[len("spyres/") :]
        else:
            continue
        parts = rest.split("/")
        subpkg = parts[0] if len(parts) > 1 else "(top-level)"
        summary = fdata.get("summary", {})
        stmts = int(summary.get("num_statements", 0))
        covered = int(summary.get("covered_lines", 0))
        acc = by_pkg_accum.setdefault(subpkg, [0, 0])
        acc[0] += stmts
        acc[1] += covered

    tot_stmts = sum(v[0] for v in by_pkg_accum.values())
    tot_cov = sum(v[1] for v in by_pkg_accum.values())
    rows: list[dict[str, Any]] = []
    for subpkg in sorted(by_pkg_accum):
        cnt, cov = by_pkg_accum[subpkg]
        pct = round(100.0 * cov / cnt, 1) if cnt else 0.0
        rows.append(
            {
                "subpackage": (
                    "spyres" if subpkg == "(top-level)" else f"spyres.{subpkg}"
                ),
                "statements": cnt,
                "covered": cov,
                "percent": pct,
            }
        )

    return {
        "tool": "pytest --cov",
        "overall": {
            "statements": tot_stmts,
            "covered": tot_cov,
            "percent": (
                round(100.0 * tot_cov / tot_stmts, 1) if tot_stmts else 0.0
            ),
        },
        "by_subpackage": rows,
    }


def write_coverage_summary(
    rust_json_path: pathlib.Path,
    python_json_path: pathlib.Path,
    out_path: pathlib.Path,
    *,
    measured_at_utc: str | None = None,
    measured_commit: str | None = None,
    rust_with_cases_json_path: pathlib.Path | None = None,
    case_mode: str | None = None,
    cases_measured: int | None = None,
) -> dict[str, Any]:
    """Combine Rust and Python JSON reports into ``coverage_summary.json``."""
    rust_raw = json.loads(rust_json_path.read_text(encoding="utf-8"))
    py_raw = json.loads(python_json_path.read_text(encoding="utf-8"))
    stamp = (
        measured_at_utc
        if measured_at_utc is not None
        else datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    summary: dict[str, Any] = {
        "measured_at_utc": stamp,
        "rust": parse_llvm_cov_summary(rust_raw),
        "python": parse_pytest_cov_json(py_raw),
    }
    if rust_with_cases_json_path is not None:
        rust_cases_raw = json.loads(
            rust_with_cases_json_path.read_text(encoding="utf-8")
        )
        rust_cases = parse_llvm_cov_summary(rust_cases_raw)
        if case_mode:
            rust_cases["case_mode"] = case_mode
        if cases_measured is not None:
            rust_cases["cases_measured"] = int(cases_measured)
        summary["rust_with_cases"] = rust_cases
    if measured_commit:
        summary["measured_commit"] = measured_commit
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
