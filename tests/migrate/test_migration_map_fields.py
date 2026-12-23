# SPDX-License-Identifier: GPL-3.0-or-later
"""Invariant tests for MESA 26.4.1 s% and b% state-field migration rows."""

from __future__ import annotations

import os
import pathlib
import re

import pytest

from spyres.migrate import check as migrate_check
from spyres.migrate import schema as migrate_schema
from spyres.migrate import store as migrate_store
from spyres.testing.harness import gap_markers

pytestmark = pytest.mark.invariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_MAP_DIR = _REPO_ROOT / "benchmarks" / "migration_map"
_GENERATED_RS = (
    _REPO_ROOT / "crates" / "spyres-replay-state" / "src" / "generated.rs"
)

_EXPECTED_STAR_COUNT = 1079
_EXPECTED_BINARY_COUNT = 168

_FIELD_MAP_RE = re.compile(
    r'FieldMap\s*\{\s*mesa:\s*"([^"]+)",\s*rust:\s*"([^"]+)",'
    r'\s*how:\s*"([^"]+)"',
    re.MULTILINE | re.DOTALL,
)


def _resolve_mesa_dir() -> pathlib.Path | None:
    """Return MESA root from ``MESA_DIR`` or fetched ``mesa_test_inputs``."""
    raw = os.environ.get("MESA_DIR", "").strip()
    if raw:
        candidate = pathlib.Path(raw)
    else:
        resolved = gap_markers.require_mesa_test_inputs_dir()
        if resolved is None:
            return None
        candidate = resolved
    required = (
        candidate / "star_data" / "public" / "star_data_step_input.inc",
        candidate / "star_data" / "public" / "star_data_step_work.inc",
        candidate / "star_data" / "public" / "star_data_def.f90",
        candidate / "binary" / "public" / "binary_data.inc",
        candidate / "binary" / "public" / "binary_def.f90",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise AssertionError(
            f"Missing required upstream MESA struct headers: {missing}"
        )
    return candidate


def _strip_fortran_comment(line: str) -> str:
    """Strip trailing Fortran comments while respecting quoted strings."""
    in_sq = False
    in_dq = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "!" and not in_sq and not in_dq:
            return line[:idx]
    return line


def _split_top_level_commas(text: str) -> list[str]:
    """Split Fortran declarator lists on top-level commas."""
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    in_sq = False
    in_dq = False
    for ch in text:
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch in "([":
                depth += 1
            elif ch in ")]" and depth > 0:
                depth -= 1
            elif ch == "," and depth == 0:
                out.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def _extract_type_block(
    path: pathlib.Path,
    type_name: str,
) -> list[str]:
    """Extract lines inside a named Fortran ``type`` definition."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start_pat = re.compile(rf"^\s*type\s+{re.escape(type_name)}\b", re.I)
    end_pat = re.compile(
        rf"^\s*end\s+type(?:\s+{re.escape(type_name)})?\b", re.I
    )
    inside = False
    block: list[str] = []
    for line in lines:
        if not inside and start_pat.match(line):
            inside = True
            continue
        if inside:
            if end_pat.match(line):
                break
            block.append(line)
    return block


def _parse_data_fields_from_lines(lines: list[str]) -> set[str]:
    """Parse lowercase data-field names, skipping procedure pointers."""
    statements: list[str] = []
    buf: list[str] = []
    for raw in lines:
        code = _strip_fortran_comment(raw).strip()
        if not code:
            continue
        if buf and code.startswith("&"):
            code = code[1:].lstrip()
        has_cont = code.endswith("&")
        if has_cont:
            code = code[:-1].rstrip()
        buf.append(code)
        if not has_cont:
            joined = " ".join(part for part in buf if part).strip()
            for sub in joined.split(";"):
                sub_s = sub.strip()
                if sub_s:
                    statements.append(sub_s)
            buf = []
    if buf:
        joined = " ".join(part for part in buf if part).strip()
        if joined:
            statements.append(joined)

    names: set[str] = set()
    for stmt in statements:
        if "::" not in stmt:
            continue
        lhs, rhs = stmt.split("::", 1)
        if lhs.strip().lower().startswith("procedure"):
            continue
        for decl in _split_top_level_commas(rhs):
            match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", decl)
            if match:
                names.add(match.group(1).lower())
    return names


def _load_field_entries() -> list[migrate_schema.MigrationEntry]:
    """Load all ``kind = 'field'`` rows from the repository migration map."""
    loaded = migrate_store.load_migration_map(_MAP_DIR)
    return [
        row
        for row in loaded.entries
        if row.kind == migrate_schema.EntryKind.FIELD
    ]


def test_field_rows_pass_map_check() -> None:
    """Validate all field rows and Rust targets with ``check_migration_map``."""
    report = migrate_check.check_migration_map(
        _MAP_DIR,
        _REPO_ROOT,
        mesa_dir=_resolve_mesa_dir(),
    )
    assert report.ok, "\n".join(report.errors)
    assert not report.errors
    assert report.counts_by_kind.get("field") == (
        _EXPECTED_STAR_COUNT + _EXPECTED_BINARY_COUNT + 1
    )


def test_field_rows_have_disjoint_scopes_and_unique_names() -> None:
    """Require ``star:`` / ``binary:`` scopes and valid per-row metadata."""
    rows = _load_field_entries()
    seed_rows = [
        row
        for row in rows
        if row.identity_key in migrate_check.M0_SEED_IDENTITY_KEYS
    ]
    assert len(seed_rows) == 1
    assert seed_rows[0].mesa_name == "star_age"

    scoped_rows = [
        row
        for row in rows
        if row.identity_key not in migrate_check.M0_SEED_IDENTITY_KEYS
    ]
    seen_by_scope: dict[str, set[str]] = {"star": set(), "binary": set()}
    by_name: dict[str, migrate_schema.MigrationEntry] = {}

    for row in scoped_rows:
        assert ":" in row.mesa_name, f"missing scope prefix: {row.mesa_name}"
        scope, bare = row.mesa_name.split(":", 1)
        assert scope in seen_by_scope, f"bad scope: {row.mesa_name}"
        assert bare and not any(ch.isspace() for ch in bare), row.mesa_name
        bare_low = bare.lower()
        assert bare_low not in seen_by_scope[scope], (
            f"duplicate {scope} field: {row.mesa_name}"
        )
        seen_by_scope[scope].add(bare_low)
        by_name[row.mesa_name.lower()] = row

        assert not any(ch.isspace() for ch in row.python_name), row.mesa_name
        if row.status in {
            migrate_schema.MigrationStatus.PARTIAL,
            migrate_schema.MigrationStatus.UNIMPLEMENTED,
            migrate_schema.MigrationStatus.DEFERRED,
        }:
            assert row.issues, f"{row.mesa_name} needs open issue reference"

    assert len(seen_by_scope["star"]) == _EXPECTED_STAR_COUNT
    assert len(seen_by_scope["binary"]) == _EXPECTED_BINARY_COUNT

    assert "star_age" not in by_name
    age_row = by_name["star:star_age"]
    assert age_row.status == migrate_schema.MigrationStatus.PORTED
    assert (
        age_row.rust_target
        == "crates/spyres-star/src/state/model.rs::StarModel::star_age"
    )


def _parse_upstream_mesa_field_sets(
    mesa_dir: pathlib.Path,
) -> tuple[set[str], set[str]]:
    """Parse expected lowercase star_info and binary_info field names."""
    star_root = mesa_dir / "star_data" / "public"
    bin_root = mesa_dir / "binary" / "public"
    expected_star = (
        _parse_data_fields_from_lines(
            (star_root / "star_data_step_input.inc")
            .read_text(encoding="utf-8", errors="replace")
            .splitlines()
        )
        | _parse_data_fields_from_lines(
            (star_root / "star_data_step_work.inc")
            .read_text(encoding="utf-8", errors="replace")
            .splitlines()
        )
        | _parse_data_fields_from_lines(
            _extract_type_block(
                star_root / "star_data_def.f90",
                "star_info",
            )
        )
    )
    expected_bin = _parse_data_fields_from_lines(
        (bin_root / "binary_data.inc")
        .read_text(encoding="utf-8", errors="replace")
        .splitlines()
    ) | _parse_data_fields_from_lines(
        _extract_type_block(bin_root / "binary_def.f90", "binary_info")
    )
    return expected_star, expected_bin


def test_field_rows_cover_all_upstream_mesa_struct_fields() -> None:
    """Check full MESA star_info and binary_info coverage when present."""
    rows = _load_field_entries()
    actual_star = {
        row.mesa_name.split(":", 1)[1].lower()
        for row in rows
        if row.mesa_name.startswith("star:")
    }
    actual_bin = {
        row.mesa_name.split(":", 1)[1].lower()
        for row in rows
        if row.mesa_name.startswith("binary:")
    }

    mesa_dir = _resolve_mesa_dir()
    if mesa_dir is None:
        assert len(actual_star) == _EXPECTED_STAR_COUNT
        assert len(actual_bin) == _EXPECTED_BINARY_COUNT
        return

    expected_star, expected_bin = _parse_upstream_mesa_field_sets(mesa_dir)
    assert expected_star - actual_star == set()
    assert actual_star - expected_star == set()
    assert expected_bin - actual_bin == set()
    assert actual_bin - expected_bin == set()


def test_field_rows_align_with_replay_field_map() -> None:
    """Check every s% FIELD_MAP entry aligns with its star: migration row."""
    rows_by_name = {
        row.mesa_name.lower(): row
        for row in _load_field_entries()
        if row.mesa_name.startswith("star:")
    }
    text = _GENERATED_RS.read_text(encoding="utf-8")
    fm_block = text[
        text.index("pub static FIELD_MAP") : text.index("pub static UNMAPPED")
    ]
    checked = 0
    for match in _FIELD_MAP_RE.finditer(fm_block):
        mesa_field, rust_expr, _how = (
            match.group(1),
            match.group(2),
            match.group(3),
        )
        key = f"star:{mesa_field.lower()}"
        if key not in rows_by_name:
            continue
        checked += 1
        row = rows_by_name[key]
        assert row.status == migrate_schema.MigrationStatus.PORTED, key
        assert row.rust_target, key
        primary_expr = rust_expr.split("+")[0].split("[")[0].split("#")[0]
        primary_expr = primary_expr.split("^")[0]
        leaf = primary_expr.split(".")[-1]
        if primary_expr.startswith("ln_peos_ad."):
            leaf = "ln_peos_ad"
        assert leaf in row.rust_target, (key, rust_expr, row.rust_target)

    assert checked >= 240


def test_field_rows_reflect_spyres_py_exposure() -> None:
    """Check Python read/write exposure tags on representative s%/b% rows."""
    by_name = {row.mesa_name.lower(): row for row in _load_field_entries()}
    exposed_rw = (
        "star:dt",
        "star:mstar",
        "star:star_age",
        "star:model_number",
        "star:xa",
        "star:xh",
        "star:lnd",
        "binary:point_mass_i",
        "binary:ignore_rlof_flag",
        "binary:eq_initial_bh_mass",
    )
    for key in exposed_rw:
        row = by_name[key]
        assert row.python_name, key
        assert row.evidence, key

    exposed_r = (
        "star:teff",
        "star:time",
        "star:nz",
        "binary:separation",
        "binary:eccentricity",
        "binary:mtransfer_rate",
    )
    for key in exposed_r:
        row = by_name[key]
        assert row.python_name, key
        assert row.evidence, key

    unexposed = ("star:op_mono_nptot", "star:mlt_gamma_ad")
    for key in unexposed:
        row = by_name[key]
        assert not row.python_name, key
        assert row.status == migrate_schema.MigrationStatus.PORTED, key

    r7_landed = (
        "star:prev_mesh_species_or_nvar_hydro_changed",
        "star:num_extra_profile_cols",
        "star:extra_profile_col_names",
        "star:extra_profile_col_vals",
    )
    for key in r7_landed:
        row = by_name[key]
        assert row.status == migrate_schema.MigrationStatus.PORTED, key
        assert "StepHistoryScalars::" in row.rust_target, (key, row.rust_target)
        assert not row.issues, (key, row.issues)

    profile_extra_ported = (
        "star:profile_extra",
        "star:profile_extra_name",
    )
    for key in profile_extra_ported:
        row = by_name[key]
        assert row.status == migrate_schema.MigrationStatus.PORTED, key
        assert "HydroAuxState::" in row.rust_target, (key, row.rust_target)
        assert not row.issues, (key, row.issues)
