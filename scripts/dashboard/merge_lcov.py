#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Merge per-shard LCOV reports into a ``cargo llvm-cov`` summary JSON (`#345`).

The dashboard's Rust coverage runs as one job per test shard. Each shard writes
an LCOV report with ``cargo llvm-cov report --lcov``. This script takes the
union of those reports, line by line: a line is instrumented if any shard
reports it, and covered if any shard hit it. Test-only Rust sources under
``unit_tests/`` or ``tests/`` and ``tests.rs`` / ``*_tests.rs`` modules are
excluded by default (`#345`) so the headline gate measures non-test engine
code (pass ``--include-tests`` to retain them). It writes the result in the
shape of ``cargo llvm-cov --json --summary-only`` (``data[0].files[].filename``
and ``.summary.lines.{count,covered}``), which is what
``spyres.testing.dashboard._coverage.parse_llvm_cov_summary`` reads.

Usage::

    python scripts/dashboard/merge_lcov.py --out rust_cov.json shard*.lcov
"""

from __future__ import annotations

import argparse
import json
import pathlib


def is_test_only_rust_source(filename: str) -> bool:
    """Return ``True`` for test-only Rust sources excluded from coverage."""
    parts = [p for p in filename.replace("\\", "/").split("/") if p]
    name = parts[-1] if parts else ""
    return (
        "unit_tests" in parts
        or "tests" in parts
        or name == "tests.rs"
        or name.endswith("_tests.rs")
    )


def read_lcov(
    path: pathlib.Path,
    lines: dict[str, dict[int, int]],
    *,
    exclude_tests: bool = True,
) -> None:
    """Add the ``DA`` records of one LCOV file to ``lines``.

    Args:
        path: LCOV file.
        lines: Mapping of source file to line number to hit count, updated in
            place with the maximum hit count seen for each line.
        exclude_tests: When ``True`` (default), skip test-only Rust source
            records matched by :func:`is_test_only_rust_source`.
    """
    current: dict[int, int] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("SF:"):
            sf = raw[3:]
            if exclude_tests and is_test_only_rust_source(sf):
                current = None
            else:
                current = lines.setdefault(sf, {})
        elif raw.startswith("DA:") and current is not None:
            fields = raw[3:].split(",")
            line_no, hits = int(fields[0]), int(fields[1])
            current[line_no] = max(current.get(line_no, 0), hits)
        elif raw == "end_of_record":
            current = None


def summary_json(lines: dict[str, dict[int, int]]) -> dict[str, object]:
    """Return the merged report in ``cargo llvm-cov`` summary shape."""
    files = []
    for filename in sorted(lines):
        hits = lines[filename]
        files.append(
            {
                "filename": filename,
                "summary": {
                    "lines": {
                        "count": len(hits),
                        "covered": sum(1 for h in hits.values() if h > 0),
                    }
                },
            }
        )
    return {"type": "llvm.coverage.json.export", "data": [{"files": files}]}


def write_lcov(
    lines: dict[str, dict[int, int]], out_path: pathlib.Path
) -> None:
    """Write merged LCOV ``SF``/``DA`` records sorted by file and line."""
    with out_path.open("w", encoding="utf-8") as fh:
        for filename in sorted(lines):
            hits = lines[filename]
            fh.write(f"TN:\nSF:{filename}\n")
            covered = 0
            for line_no in sorted(hits):
                count = hits[line_no]
                if count > 0:
                    covered += 1
                fh.write(f"DA:{line_no},{count}\n")
            fh.write(f"LF:{len(hits)}\nLH:{covered}\nend_of_record\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument(
        "--lcov-out",
        type=pathlib.Path,
        default=None,
        help="Optional merged LCOV output path.",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help=(
            "Include test-only Rust sources "
            "(unit_tests/, tests.rs, *_tests.rs)."
        ),
    )
    parser.add_argument("lcov", type=pathlib.Path, nargs="+")
    ns = parser.parse_args(argv)
    lines: dict[str, dict[int, int]] = {}
    for path in ns.lcov:
        read_lcov(path, lines, exclude_tests=not ns.include_tests)
    if not lines:
        parser.error("no DA records found in the LCOV inputs")
    ns.out.parent.mkdir(parents=True, exist_ok=True)
    ns.out.write_text(json.dumps(summary_json(lines)) + "\n", encoding="utf-8")
    if ns.lcov_out is not None:
        ns.lcov_out.parent.mkdir(parents=True, exist_ok=True)
        write_lcov(lines, ns.lcov_out)
    total = sum(len(v) for v in lines.values())
    covered = sum(1 for v in lines.values() for h in v.values() if h > 0)
    print(f"merged {len(ns.lcov)} reports: {covered}/{total} lines covered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
