# SPDX-License-Identifier: GPL-3.0-or-later
"""Invariant tests for ``benchmarks/migration_map/columns.toml`` (#1819)."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import tomllib

import pytest

from spyres.migrate import check, cli, schema, store

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
REAL_MAP_DIR = REPO_ROOT / "benchmarks" / "migration_map"
COLUMNS_TOML = REAL_MAP_DIR / "columns.toml"
BASELINE_JSON = (
    REPO_ROOT / "benchmarks" / "history_harness" / "baseline_run_26_4_1.json"
)

NAMESPACES: tuple[str, ...] = (
    "history",
    "profile",
    "binary_history",
    "astero_track",
)

EXPECTED_MIN_COUNTS: dict[str, int] = {
    "history": 610,
    "profile": 700,
    "binary_history": 75,
    "astero_track": 35,
}

# Constants present in ``profile/columns.rs`` (`SUPPORTED_PROFILE_SCALARS`)
# that do not exist as upstream MESA ``26.4.1`` profile column names.
NON_UPSTREAM_PROFILE_SCALARS: frozenset[str] = frozenset(
    {"etamid_rti", "sig_rti", "sigmid_rti"}
)

CASE_NAME_RE = re.compile(r"\b(?:star|binary|astero)/[A-Za-z0-9._+-]+\b")


def _load_columns_rows() -> list[schema.MigrationEntry]:
    raw = tomllib.loads(COLUMNS_TOML.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    entries: list[schema.MigrationEntry] = []
    for idx, item in enumerate(raw["rows"]):
        entry, errs = schema.parse_row_mapping(
            item, origin=f"columns.toml:rows[{idx}]"
        )
        assert not errs, f"Row {idx} parse errors: {errs}"
        assert entry is not None
        entries.append(entry)
    return entries


def _extract_rust_quoted_strings(
    path: pathlib.Path, const_name: str
) -> list[str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(rf"{const_name}.*?=\s*&?\[(.*?)\];", text, re.S)
    assert match is not None, f"Could not find {const_name} in {path}"
    return re.findall(r'"([^"]+)"', match.group(1))


def _column_names_by_namespace() -> dict[str, set[str]]:
    loaded = store.load_migration_map(REAL_MAP_DIR)
    by_ns: dict[str, set[str]] = {ns: set() for ns in NAMESPACES}
    for entry in loaded.by_kind(schema.EntryKind.COLUMN):
        if entry.identity_key in check.M0_SEED_IDENTITY_KEYS:
            continue
        ns, bare = entry.mesa_name.split(":", 1)
        by_ns[ns].add(bare.lower())
    return by_ns


def test_columns_toml_passes_full_migration_map_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``spyres map check`` validates ``columns.toml`` and Rust targets."""
    report = check.check_migration_map(REAL_MAP_DIR, REPO_ROOT)
    assert report.ok, f"Unexpected check failures: {report.errors}"
    assert not report.errors
    assert report.counts_by_kind["column"] >= sum(EXPECTED_MIN_COUNTS.values())

    rc = cli.main(
        [
            "check",
            "--map-dir",
            str(REAL_MAP_DIR),
            "--repo-root",
            str(REPO_ROOT),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert not payload["errors"]
    assert payload["counts_by_kind"]["column"] == len(_load_columns_rows())


def test_columns_namespaces_order_minimums_and_uniqueness() -> None:
    """All four namespaces appear in canonical order without duplicates."""
    entries = _load_columns_rows()
    seed_entries = [
        entry
        for entry in entries
        if entry.identity_key in check.M0_SEED_IDENTITY_KEYS
    ]
    assert len(seed_entries) == 1
    seed = seed_entries[0]
    assert seed.identity_key == ("column", "model_number")
    assert seed.status is schema.MigrationStatus.PORTED
    assert seed.evidence == "case:star/1M_pre_ms_to_wd"

    scoped_entries = [
        entry
        for entry in entries
        if entry.identity_key not in check.M0_SEED_IDENTITY_KEYS
    ]
    rank_map = {ns: idx for idx, ns in enumerate(NAMESPACES)}

    seen_per_ns: dict[str, set[str]] = {ns: set() for ns in NAMESPACES}
    counts: dict[str, int] = {ns: 0 for ns in NAMESPACES}
    prev_sort_key: tuple[int, str] | None = None

    for entry in scoped_entries:
        assert entry.kind is schema.EntryKind.COLUMN
        assert ":" in entry.mesa_name
        ns, bare = entry.mesa_name.split(":", 1)
        assert ns in rank_map
        assert bare
        low = bare.lower()
        assert low not in seen_per_ns[ns], (
            f"Duplicate bare name {bare!r} inside namespace {ns!r}"
        )
        seen_per_ns[ns].add(low)
        counts[ns] += 1

        sort_key = (rank_map[ns], low)
        if prev_sort_key is not None:
            assert sort_key >= prev_sort_key, (
                f"Out-of-order row {entry.mesa_name!r} after {prev_sort_key!r}"
            )
        prev_sort_key = sort_key

    for ns, minimum in EXPECTED_MIN_COUNTS.items():
        assert counts[ns] >= minimum, (
            f"Namespace {ns!r} has {counts[ns]} rows, expected >= {minimum}"
        )


def test_columns_cover_star_history_registries() -> None:
    """Every canonical star history column in SPYRES is mapped."""
    by_ns = _column_names_by_namespace()

    hist_defs = _extract_rust_quoted_strings(
        REPO_ROOT
        / "crates"
        / "spyres-star"
        / "src"
        / "io"
        / "star_history_def.rs",
        "HISTORY_COLUMNS",
    )
    for col in hist_defs:
        assert col.lower() in by_ns["history"], f"Missing history {col!r}"

    hist_scalars = _extract_rust_quoted_strings(
        REPO_ROOT
        / "crates"
        / "spyres-star"
        / "src"
        / "io"
        / "history"
        / "specs.rs",
        "SUPPORTED_SCALAR_COLUMNS",
    )
    for col in hist_scalars:
        assert col.lower() in by_ns["history"], (
            f"Missing history scalar {col!r}"
        )


def test_columns_cover_star_profile_registries() -> None:
    """Every canonical star profile column in SPYRES is mapped."""
    by_ns = _column_names_by_namespace()

    prof_defs = _extract_rust_quoted_strings(
        REPO_ROOT
        / "crates"
        / "spyres-star"
        / "src"
        / "io"
        / "star_profile_def.rs",
        "PROFILE_COLUMNS",
    )
    for col in prof_defs:
        assert col.lower() in by_ns["profile"], f"Missing profile {col!r}"

    prof_scalars = _extract_rust_quoted_strings(
        REPO_ROOT
        / "crates"
        / "spyres-star"
        / "src"
        / "io"
        / "profile"
        / "columns.rs",
        "SUPPORTED_PROFILE_SCALARS",
    )
    for col in prof_scalars:
        if col.lower() in NON_UPSTREAM_PROFILE_SCALARS:
            continue
        assert col.lower() in by_ns["profile"], (
            f"Missing profile scalar {col!r}"
        )


def test_columns_cover_categories_colors_binary_and_astero() -> None:
    """Every reaction category, colors, binary, and astero column is mapped."""
    by_ns = _column_names_by_namespace()

    bin_cols = _extract_rust_quoted_strings(
        REPO_ROOT
        / "crates"
        / "spyres-binary"
        / "src"
        / "history"
        / "columns.rs",
        "CANONICAL_BINARY_HISTORY_COLUMNS",
    )
    for col in bin_cols:
        assert col.lower() in by_ns["binary_history"], (
            f"Missing binary_history column {col!r}"
        )

    categories = _extract_rust_quoted_strings(
        REPO_ROOT / "crates" / "spyres-chem" / "src" / "elements.rs",
        "CATEGORY_NAME",
    )
    for cat in categories:
        assert cat.lower() in by_ns["history"]
        assert cat.lower() in by_ns["profile"]

    color_cols = _extract_rust_quoted_strings(
        REPO_ROOT / "crates" / "spyres-colors" / "src" / "filters_data.rs",
        "COLOR_COLUMN_NAMES",
    )
    for col in color_cols:
        assert col.lower() in by_ns["history"]

    for ast_col in (
        "chi2",
        "delta_nu",
        "delta_nu_model",
        "a_div_r",
        "correction_r",
    ):
        assert ast_col.lower() in by_ns["astero_track"]


def test_columns_evidence_cites_passing_strict_cases_or_not_exercised() -> None:
    """Every row records passing strict case coverage or not exercised."""
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    passing_cases = {
        f"{c['suite']}/{c['case']}"
        for c in baseline["cases"]
        if c["verdict"] == "pass" and c["bit_identical"]
    }
    assert len(passing_cases) == 106

    entries = [
        entry
        for entry in _load_columns_rows()
        if entry.identity_key not in check.M0_SEED_IDENTITY_KEYS
    ]
    exercised_count = 0
    not_exercised_count = 0

    for entry in entries:
        ev = entry.evidence.strip()
        assert ev
        has_ex = "exercised bit-identically" in ev or "exercised via" in ev
        has_not = "not exercised" in ev
        assert has_ex ^ has_not, (
            f"Row {entry.mesa_name!r} has ambiguous evidence: {ev!r}"
        )
        if has_ex:
            exercised_count += 1
            assert "strict case(s): " in ev, (
                f"Row {entry.mesa_name!r} missing case citation suffix: {ev!r}"
            )
            tail = ev.split("strict case(s): ", 1)[1]
            cited = CASE_NAME_RE.findall(tail)
            assert cited, (
                f"Row {entry.mesa_name!r} claims exercised without case names"
            )
            for sc in cited:
                assert sc in passing_cases, (
                    f"Unknown/non-passing case {sc!r} in {entry.mesa_name!r}"
                )
        else:
            not_exercised_count += 1

    assert exercised_count > 700
    assert not_exercised_count > 600


def test_count_migration_map_script_matches_columns_toml() -> None:
    """Committed row-counting script matches ``columns.toml`` exactly."""
    script = REPO_ROOT / "scripts" / "audit" / "count_migration_map.py"
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(COLUMNS_TOML), "--json"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, f"Script failed: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert len(payload["fragments"]) == 1
    frag = payload["fragments"][0]

    entries = _load_columns_rows()
    assert frag["fragment"] == "columns.toml"
    assert frag["total_rows"] == len(entries) == 1434
    assert frag["m0_seed_rows"] == 1
    assert frag["non_seed_rows"] == 1433
    assert sum(frag["by_status"].values()) == frag["total_rows"] == 1434
    assert (
        sum(frag["non_seed_by_status"].values())
        == frag["non_seed_rows"]
        == 1433
    )
    expected_prefix_totals = {
        "astero_track": 36,
        "binary_history": 76,
        "history": 615,
        "profile": 706,
    }
    assert {
        prefix: info["total"] for prefix, info in frag["by_prefix"].items()
    } == expected_prefix_totals
