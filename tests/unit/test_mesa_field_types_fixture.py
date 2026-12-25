# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate ``mesa_field_types_26_4_1.tsv`` provenance and map agreement."""

from __future__ import annotations

import pathlib
import re
import tomllib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURE_TSV = REPO_ROOT / "tests" / "fixtures" / "mesa_field_types_26_4_1.tsv"
STAR_MAP = REPO_ROOT / "benchmarks" / "migration_map" / "fields_star.toml"
BINARY_MAP = REPO_ROOT / "benchmarks" / "migration_map" / "fields.toml"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EXPECTED_INC_FILES = frozenset(
    {
        "binary/public/binary_controls.inc",
        "binary/public/binary_data.inc",
        "binary/public/pgbinary_controls.inc",
        "star_data/public/star_data.inc",
        "star_data/public/star_data_def.inc",
        "star_data/public/star_data_procedures.inc",
        "star_data/public/star_data_step_input.inc",
        "star_data/public/star_data_step_work.inc",
    }
)


def _parse_fixture(
    path: pathlib.Path,
) -> tuple[
    list[str],
    dict[str, str],
    dict[tuple[str, str], list[tuple[str, int, str, str]]],
]:
    headers: list[str] = []
    sources: dict[str, str] = {}
    rows: dict[tuple[str, str], list[tuple[str, int, str, str]]] = {}
    saw_cols = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("#"):
            headers.append(raw)
            if raw.startswith("# source: "):
                rel, digest = raw.removeprefix("# source: ").split(" sha256=")
                sources[rel] = digest
            continue
        if not saw_cols:
            assert raw == "scope\tname\tfortran_type\trank\tshape\tfile_line"
            saw_cols = True
            continue
        scope, name, ftype, rank_s, shape, file_line = raw.split("\t")
        rows.setdefault((scope, name.lower()), []).append(
            (ftype, int(rank_s), shape, file_line)
        )
    assert saw_cols, "missing TSV column header"
    return headers, sources, rows


def _parse_source_range(src: str) -> tuple[str, int, int]:
    path, rng = src.split(":", 1)
    if "-" in rng:
        lo_s, hi_s = rng.split("-", 1)
        return path, int(lo_s), int(hi_s)
    line = int(rng)
    return path, line, line


def test_fixture_header_provenance_and_all_inc_hashes() -> None:
    """Header pins MESA 26.4.1, commit c8c2026, and valid SHA-256 per .inc."""
    headers, sources, rows = _parse_fixture(FIXTURE_TSV)
    joined = "\n".join(headers)
    assert "MESA 26.4.1" in joined
    assert "c8c2026" in joined
    assert set(sources) == _EXPECTED_INC_FILES
    for rel, digest in sources.items():
        assert _SHA256_RE.match(digest), (rel, digest)
    assert any(scope == "star" for scope, _ in rows)
    assert any(scope == "binary" for scope, _ in rows)


def test_migration_map_inc_sources_match_fixture_file_lines() -> None:
    """Every fields*.toml row pointing at a parsed .inc matches the TSV."""
    _headers, sources, rows = _parse_fixture(FIXTURE_TSV)
    parsed_files = {
        file_line.split(":", 1)[0]
        for entries in rows.values()
        for _ftype, _rank, _shape, file_line in entries
    }
    assert parsed_files <= set(sources)

    mismatches: list[str] = []
    checked = 0
    for map_path, default_scope in (
        (STAR_MAP, "star"),
        (BINARY_MAP, "binary"),
    ):
        data = tomllib.loads(map_path.read_text(encoding="utf-8"))
        for row in data["rows"]:
            mesa_name = str(row["mesa_name"])
            src = str(row["mesa_source"])
            src_path, lo, hi = _parse_source_range(src)
            if src_path not in parsed_files:
                continue
            name = mesa_name.split(":", 1)[1] if ":" in mesa_name else mesa_name
            eff_scope = (
                "star" if src_path.startswith("star_data/") else default_scope
            )
            hits = rows.get((eff_scope, name.lower()), [])
            if not hits:
                mismatches.append(f"{mesa_name}: missing from TSV ({src})")
                continue
            if not any(
                fl.split(":", 1)[0] == src_path
                and lo <= int(fl.split(":", 1)[1]) <= hi
                for _ft, _rk, _sh, fl in hits
            ):
                mismatches.append(
                    f"{mesa_name}: map={src}, tsv={[h[3] for h in hits]}"
                )
            checked += 1

    assert checked == 1_201, f"expected 1201 .inc rows checked, got {checked}"
    assert not mismatches, "TSV vs map mismatches:\n" + "\n".join(mismatches)
