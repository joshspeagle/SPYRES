#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Extract MESA 26.4.1 internal runtime control writes and diff catalogue.

Scans Fortran source files under ``star/``, ``binary/``, and ``astero/`` for
assignments to namespace-qualified control fields outside namelist I/O and
test/example trees, and optionally diffs the extracted ``(file, start_line,
namelist, mesa_name)`` set against
``benchmarks/migration_map/internal_writes.toml``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import re
import sys
import tomllib
from collections.abc import Sequence
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_KEYS_FILE: pathlib.Path = (
    REPO_ROOT
    / "crates"
    / "spyres-schema"
    / "data"
    / "mesa_26_4_1_namelist_keys.txt"
)
DEFAULT_CATALOGUE: pathlib.Path = (
    REPO_ROOT / "benchmarks" / "migration_map" / "internal_writes.toml"
)

SCAN_SUBDIRS: tuple[str, ...] = ("star", "binary", "astero")
FORTRAN_SUFFIXES: frozenset[str] = frozenset({".f90", ".f", ".inc"})
EXCLUDED_DIR_PARTS: frozenset[str] = frozenset({"test_suite", "test", "work"})
# ``astero_def.f90`` is astero's namelist-I/O equivalent of ``*_ctrls_io.f90``.
EXCLUDED_PATH_SUBSTRS: tuple[str, ...] = (
    "ctrls_io",
    "astero_def.f90",
    "pgstar",
    "pgbinary",
    "dev_cases",
)

_LHS_RE: re.Pattern[str] = re.compile(
    r"^(?:"
    r"(?P<s_eos>s\s*%\s*eos_rq\s*%\s*(?P<eos_k>[A-Za-z_]\w*))"
    r"|(?P<s_job>(?:b\s*%\s*s_(?:donor|accretor)\s*%\s*|s\s*%\s*)"
    r"job\s*%\s*(?P<sj_k>[A-Za-z_]\w*))"
    r"|(?P<b_job>b\s*%\s*job\s*%\s*(?P<bj_k>[A-Za-z_]\w*))"
    r"|(?P<s_ctrl>(?:b\s*%\s*s_(?:donor|accretor)\s*%\s*|s\s*%\s*)"
    r"(?P<sc_k>[A-Za-z_]\w*))"
    r"|(?P<b_ctrl>b\s*%\s*(?P<bc_k>[A-Za-z_]\w*))"
    r"|(?P<bare>(?P<bare_k>[A-Za-z_]\w*))"
    r")\s*(?:\([^)]*\)\s*)?=(?![=>])",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True, order=True, slots=True)
class WriteSite:
    """Single extracted MESA internal runtime control write site.

    Attributes:
        path: POSIX path relative to the MESA root directory.
        start_line: 1-based starting line of the logical Fortran statement.
        end_line: 1-based inclusive ending line of the logical statement.
        namelist: Qualified namelist owning ``mesa_name``.
        mesa_name: Lowercase MESA control key name.
    """

    path: str
    start_line: int
    end_line: int
    namelist: str
    mesa_name: str

    @property
    def key(self) -> tuple[str, int, str, str]:
        """Return comparison key ``(path, start_line, namelist, name)``."""
        return (self.path, self.start_line, self.namelist, self.mesa_name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this write site as a JSON-compatible dictionary."""
        return {
            "path": self.path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "namelist": self.namelist,
            "mesa_name": self.mesa_name,
        }


def load_namelist_keys(keys_file: pathlib.Path) -> dict[str, frozenset[str]]:
    """Load lowercase MESA namelist keys grouped by namelist section."""
    grouped: dict[str, set[str]] = {}
    current_nl: str | None = None
    for raw_line in keys_file.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            current_nl = stripped[1:-1].strip()
            grouped.setdefault(current_nl, set())
        elif current_nl is not None:
            grouped[current_nl].add(stripped.lower())
    return {nl: frozenset(keys) for nl, keys in grouped.items()}


def _strip_fortran_comment(line: str) -> str:
    """Strip ``!`` comments occurring outside single or double quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "!" and not in_single and not in_double:
            return line[:idx]
    return line


def _iter_logical_statements(
    path: pathlib.Path,
) -> list[tuple[int, int, str]]:
    """Join ``&``-continued Fortran lines into logical statements."""
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    statements: list[tuple[int, int, str]] = []
    buf = ""
    start_line = 0
    end_line = 0
    for idx, raw in enumerate(raw_lines, start=1):
        code = _strip_fortran_comment(raw).rstrip()
        if not buf:
            if not code.strip():
                continue
            start_line = idx
            end_line = idx
            if code.endswith("&"):
                buf = code[:-1]
            else:
                statements.append((start_line, end_line, code))
        else:
            end_line = idx
            cont = code.lstrip()
            if cont.startswith("&"):
                cont = cont[1:]
            if cont.endswith("&"):
                buf = f"{buf} {cont[:-1]}"
            else:
                statements.append((start_line, end_line, f"{buf} {cont}"))
                buf = ""
    if buf:
        statements.append((start_line, end_line, buf))
    return statements


def _split_statement_actions(stmt: str) -> list[str]:
    """Split top-level ``;`` statements and unwrap single-line ``if`` bodies."""
    text = stmt.strip()
    parts: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    last = 0
    for idx, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == ";" and depth == 0:
                parts.append(text[last:idx].strip())
                last = idx + 1
    parts.append(text[last:].strip())

    actions: list[str] = []
    for part in parts:
        match = re.match(r"^if\s*\(", part, re.IGNORECASE)
        if match is None:
            if part:
                actions.append(part)
            continue
        depth = 0
        in_single = False
        in_double = False
        for pos in range(match.end() - 1, len(part)):
            ch = part[pos]
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif not in_single and not in_double:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        rest = part[pos + 1 :].strip()
                        if rest and not re.match(
                            r"^then\b", rest, re.IGNORECASE
                        ):
                            actions.append(rest)
                        break
    return actions


def extract_internal_writes(
    mesa_dir: pathlib.Path,
    nl_keys: dict[str, frozenset[str]],
) -> list[WriteSite]:
    """Scan a MESA source tree and return sorted unique internal write sites.

    Args:
        mesa_dir: Path to MESA root containing ``star/``, ``binary/``, and/or
            ``astero/``.
        nl_keys: Namelist key inventory loaded by :func:`load_namelist_keys`.

    Returns:
        Sorted list of unique :class:`WriteSite` records.
    """
    seen: dict[tuple[str, int, str, str], WriteSite] = {}
    for subdir in SCAN_SUBDIRS:
        base = mesa_dir / subdir
        if not base.is_dir():
            continue
        for fp in sorted(base.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in FORTRAN_SUFFIXES:
                continue
            rel_parts = set(fp.relative_to(mesa_dir).parts[:-1])
            if rel_parts & EXCLUDED_DIR_PARTS:
                continue
            rel = fp.relative_to(mesa_dir).as_posix()
            rel_low = rel.lower()
            if any(tok in rel_low for tok in EXCLUDED_PATH_SUBSTRS):
                continue
            for start_line, end_line, stmt in _iter_logical_statements(fp):
                for action in _split_statement_actions(stmt):
                    match = _LHS_RE.match(action)
                    if match is None:
                        continue
                    if match.group("s_eos"):
                        nl, key_name = "eos", match.group("eos_k").lower()
                    elif match.group("s_job"):
                        nl, key_name = "star_job", match.group("sj_k").lower()
                    elif match.group("b_job"):
                        nl, key_name = (
                            "binary_job",
                            match.group("bj_k").lower(),
                        )
                    elif match.group("s_ctrl"):
                        nl, key_name = "controls", match.group("sc_k").lower()
                    elif match.group("b_ctrl"):
                        nl, key_name = (
                            "binary_controls",
                            match.group("bc_k").lower(),
                        )
                    elif match.group("bare") and subdir == "astero":
                        nl = "astero_search_controls"
                        key_name = match.group("bare_k").lower()
                    else:
                        continue
                    if key_name not in nl_keys.get(nl, frozenset()):
                        continue
                    site = WriteSite(
                        path=rel,
                        start_line=start_line,
                        end_line=end_line,
                        namelist=nl,
                        mesa_name=key_name,
                    )
                    seen[site.key] = site
    return [seen[key] for key in sorted(seen)]


def load_catalogue_keys(
    catalogue_path: pathlib.Path,
) -> list[tuple[str, int, str, str]]:
    """Load sorted ``(path, start_line, namelist, mesa_name)`` keys."""
    payload = tomllib.loads(catalogue_path.read_text(encoding="utf-8"))
    raw_writes = payload.get("internal_writes", [])
    if not isinstance(raw_writes, list):
        raise ValueError(
            f"{catalogue_path.name}: 'internal_writes' must be a list"
        )
    keys: set[tuple[str, int, str, str]] = set()
    for idx, item in enumerate(raw_writes):
        if not isinstance(item, dict):
            raise ValueError(
                f"{catalogue_path.name}: internal_writes[{idx}] must be a table"
            )
        mesa_source = item.get("mesa_source")
        namelist = item.get("namelist")
        mesa_name = item.get("mesa_name")
        if (
            not isinstance(mesa_source, str)
            or ":" not in mesa_source
            or not isinstance(namelist, str)
            or not isinstance(mesa_name, str)
        ):
            raise ValueError(
                f"{catalogue_path.name}: internal_writes[{idx}] missing "
                "mesa_source, namelist, or mesa_name"
            )
        fpath, lspec = mesa_source.split(":", 1)
        start_line = int(lspec.split("-", 1)[0])
        keys.add((fpath, start_line, namelist, mesa_name.lower()))
    return sorted(keys)


def _format_key(key: tuple[str, int, str, str]) -> dict[str, Any]:
    path, start_line, namelist, mesa_name = key
    return {
        "path": path,
        "start_line": start_line,
        "namelist": namelist,
        "mesa_name": mesa_name,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``extract_internal_writes.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Extract MESA internal runtime control writes and optionally diff "
            "against internal_writes.toml."
        )
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Path to MESA 26.4.1 source tree (defaults to $MESA_DIR).",
    )
    parser.add_argument(
        "--keys-file",
        type=pathlib.Path,
        default=DEFAULT_KEYS_FILE,
        help="Path to mesa_26_4_1_namelist_keys.txt inventory file.",
    )
    parser.add_argument(
        "--catalogue",
        type=pathlib.Path,
        default=DEFAULT_CATALOGUE,
        help="Path to internal_writes.toml catalogue file.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Diff extracted sites against --catalogue and exit 1 on any "
            "missing or spurious entry."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit deterministic JSON report on stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the MESA internal-write extractor CLI."""
    args = build_parser().parse_args(argv)
    mesa_raw = args.mesa_dir
    if mesa_raw is None:
        env_mesa = os.environ.get("MESA_DIR")
        if not env_mesa:
            print(
                "ERROR: provide --mesa-dir or set MESA_DIR",
                file=sys.stderr,
            )
            return 1
        mesa_raw = pathlib.Path(env_mesa)
    mesa_dir = mesa_raw.resolve()
    if not mesa_dir.is_dir():
        print(
            f"ERROR: MESA directory does not exist: {mesa_dir}",
            file=sys.stderr,
        )
        return 1

    try:
        nl_keys = load_namelist_keys(args.keys_file)
        sites = extract_internal_writes(mesa_dir, nl_keys)
        ext_keys = {site.key for site in sites}
        cat_keys: list[tuple[str, int, str, str]] = []
        missing: list[tuple[str, int, str, str]] = []
        spurious: list[tuple[str, int, str, str]] = []
        if args.check or args.catalogue.is_file():
            cat_keys = load_catalogue_keys(args.catalogue)
            cat_set = set(cat_keys)
            missing = sorted(ext_keys - cat_set)
            spurious = sorted(cat_set - ext_keys)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    report: dict[str, Any] = {
        "extracted_count": len(sites),
        "catalogue_count": len(cat_keys),
        "missing": [_format_key(k) for k in missing],
        "spurious": [_format_key(k) for k in spurious],
        "sites": [site.to_dict() for site in sites],
    }

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"Extracted {len(sites)} internal write site(s); "
            f"catalogue has {len(cat_keys)}; "
            f"missing={len(missing)}, spurious={len(spurious)}."
        )
        for item in missing:
            print(f"  MISSING: {item}", file=sys.stderr)
        for item in spurious:
            print(f"  SPURIOUS: {item}", file=sys.stderr)

    if args.check and (missing or spurious):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
