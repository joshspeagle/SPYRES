# SPDX-License-Identifier: GPL-3.0-or-later
"""Invariant tests for ``benchmarks/migration_map/internal_writes.toml``."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

from spyres import cli
from spyres.migrate import check, schema, store

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
REAL_MAP_DIR: pathlib.Path = REPO_ROOT / "benchmarks" / "migration_map"
KEYS_FILE: pathlib.Path = (
    REPO_ROOT
    / "crates"
    / "spyres-schema"
    / "data"
    / "mesa_26_4_1_namelist_keys.txt"
)
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "ctrls_io",
    "test_suite",
    "pgstar",
    "pgbinary",
)


def _load_namelist_keys() -> dict[str, frozenset[str]]:
    """Load lowercase MESA 26.4.1 namelist keys grouped by namelist name."""
    grouped: dict[str, set[str]] = {}
    current_nl: str | None = None
    for line in KEYS_FILE.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            current_nl = stripped[1:-1].strip()
            grouped.setdefault(current_nl, set())
        elif current_nl is not None:
            grouped[current_nl].add(stripped.lower())
    return {nl: frozenset(keys) for nl, keys in grouped.items()}


def test_internal_writes_catalogue_loads_and_passes_map_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify internal_writes.toml loads and passes ``spyres map check``."""
    toml_path = REAL_MAP_DIR / "internal_writes.toml"
    assert toml_path.is_file()

    loaded = store.load_migration_map(REAL_MAP_DIR)
    assert len(loaded.internal_writes) >= 100

    report = check.check_migration_map(REAL_MAP_DIR, REPO_ROOT)
    assert report.ok, f"migration map check failed: {report.errors}"
    assert report.errors == ()

    capsys.readouterr()
    rc = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(REAL_MAP_DIR),
            "--repo-root",
            str(REPO_ROOT),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["internal_write_count"] == len(loaded.internal_writes)


def test_internal_writes_keys_exist_in_mesa_namelist_inventory() -> None:
    """Verify every (namelist, mesa_name) exists in MESA namelist keys."""
    nl_keys = _load_namelist_keys()
    loaded = store.load_migration_map(REAL_MAP_DIR)

    for entry in loaded.internal_writes:
        assert entry.namelist in nl_keys, (
            f"{entry.site_id}: unknown namelist {entry.namelist!r}"
        )
        assert entry.mesa_name.lower() in nl_keys[entry.namelist], (
            f"{entry.site_id}: {entry.mesa_name!r} not in "
            f"[{entry.namelist}] inventory"
        )


def test_internal_writes_invariants_and_exclusions() -> None:
    """Check uniqueness, triggers, evidence, ordering, and path exclusions."""
    loaded = store.load_migration_map(REAL_MAP_DIR)
    entries = loaded.internal_writes
    assert len(entries) >= 100

    seen_ids: set[str] = set()
    prefixes: set[str] = set()
    for entry in entries:
        assert entry.trigger.strip(), f"{entry.site_id}: empty trigger"
        assert entry.evidence.strip(), f"{entry.site_id}: empty evidence"

        key = entry.site_id.lower()
        assert key not in seen_ids, f"duplicate site_id: {entry.site_id}"
        seen_ids.add(key)

        src = schema.parse_mesa_source(entry.mesa_source)
        low_path = src.path.lower()
        for tok in FORBIDDEN_PATH_TOKENS:
            assert tok not in low_path, (
                f"{entry.site_id}: excluded source path {entry.mesa_source}"
            )
        prefixes.add(src.path.split("/", 1)[0])

        if entry.status in schema.ISSUES_REQUIRED_STATUSES:
            assert entry.issues, (
                f"{entry.site_id}: status {entry.status.value!r} needs issues"
            )

    assert "star" in prefixes
    assert "binary" in prefixes
    assert "astero" in prefixes
    assert list(entries) == sorted(
        entries, key=lambda item: (item.mesa_source, item.mesa_name)
    )


def test_internal_writes_r7_landed_sites_are_ported_and_no_closed_issues() -> (
    None
):
    """Check R7-landed sites, closed-issue absence, and no-mutation tags.

    The ``#1704`` (``fill_arrays_with_nans``) and 11 R7 ``site_id`` pins below
    are intentional snapshots meant to be updated when ``#1704`` or
    runtime-write wiring (``#1815``) lands.
    """
    r7_sites = {
        "astero_run_support:max_years_for_timestep:l231",
        "astero_support:delta_nu:l641",
        "astero_support:delta_nu_sigma:l642",
        "astero_support:l0_n_obs:l658",
        "astero_support:l0_n_obs:l661",
        "binary_evolve:initial_bh_spin:l145",
        "binary_evolve:initial_bh_spin:l148",
        "binary_mdot:solver_type:l347",
        "run_star_support:save_photo_number:l789",
        "run_star_support:save_model_number:l791",
        "run_star_support:save_pulse_data_for_model_number:l793",
    }
    no_mutation_sites = {
        "adipls_support:save_mode_filename:l183",
        "gyre_support:save_mode_filename:l288",
        "astero_run_support:vary_param:l173",
    }
    closed_issues = {"#1915", "#1918", "#1919", "#1920"}
    loaded = store.load_migration_map(REAL_MAP_DIR)
    entries = loaded.internal_writes
    assert len(entries) >= 100

    by_id = {entry.site_id: entry for entry in entries}
    for site_id in r7_sites:
        row = by_id[site_id]
        assert row.status is schema.MigrationStatus.PORTED, site_id
        assert row.rust_target, site_id
        assert all(tok.startswith("test:") for tok in row.evidence.split()), (
            site_id,
            row.evidence,
        )

    tagged_no_mut = {
        entry.site_id
        for entry in entries
        if "no-mutation-equivalent" in entry.notes
    }
    assert tagged_no_mut == no_mutation_sites
    for site_id in no_mutation_sites:
        assert by_id[site_id].status is schema.MigrationStatus.PORTED, site_id

    for entry in entries:
        assert not (set(entry.issues) & closed_issues), (
            entry.site_id,
            entry.issues,
        )
        assert entry.status is not schema.MigrationStatus.PARTIAL, entry.site_id

    unimpl = [
        entry
        for entry in entries
        if entry.status is schema.MigrationStatus.UNIMPLEMENTED
    ]
    assert len(unimpl) == 1
    assert unimpl[0].site_id == "run_star_support:fill_arrays_with_nans:l3629"
    assert "#1704" in unimpl[0].issues


def _write_text(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _run_extract_script(
    *args: str,
) -> subprocess.CompletedProcess[str]:
    script = REPO_ROOT / "scripts" / "audit" / "extract_internal_writes.py"
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path
    )
    return subprocess.run(
        [sys.executable, str(script), *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def test_extract_internal_writes_script_diffs_catalogue(
    tmp_path: pathlib.Path,
) -> None:
    """Extraction script matches synthetic rules and real MESA when present."""
    mesa = tmp_path / "mesa"
    _write_text(
        mesa / "star" / "private" / "demo_star.f90",
        "subroutine demo(s)\n"
        "  ! s% abs_diff_lg_lh_lg_ls_limit = 9d0\n"
        "  s% abs_diff_lg_lh_lg_ls_limit = 1d0\n"
        "  s% job% adjust_abundances_for_new_isos = .true.\n"
        "  s% eos_rq% cms_use_fixed_composition = .false.\n"
        "  s% &\n"
        "    absolute_cumulative_energy_err = &\n"
        "    2d0\n"
        "  if (s% abs_diff_lg_lh_lg_ls_limit == 1d0) &\n"
        "    s% abs_diff_lg_lh_lg_ls_limit = 3d0\n"
        "  p => s% abs_diff_lg_lh_lg_ls_limit\n"
        "end subroutine demo\n",
    )
    _write_text(
        mesa / "binary" / "private" / "demo_bin.f90",
        "subroutine demo_b(b)\n"
        "  b% accretion_powered_irradiation = .true.\n"
        "  b% job% change_ignore_rlof_flag = .true.\n"
        "  b% s_donor% absolute_cumulative_energy_err = 0d0\n"
        "  b% s_accretor% accrete_given_mass_fractions = .false.\n"
        "end subroutine demo_b\n",
    )
    _write_text(
        mesa / "astero" / "private" / "demo_ast.f90",
        "subroutine demo_a()\n"
        "  add_atmosphere = .true.\n"
        "end subroutine demo_a\n",
    )
    for excluded in (
        "star/private/star_ctrls_io.f90",
        "astero/public/astero_def.f90",
        "star/test_suite/x/src/run.f90",
        "star/private/pgstar_x.f90",
        "binary/private/pgbinary_x.f90",
        "star/test/x.f90",
        "star/work/x.f90",
        "star/dev_cases_sample/x.f90",
    ):
        _write_text(
            mesa / excluded,
            "s% abs_diff_lg_lh_lg_ls_limit = 1d0\nadd_atmosphere = .true.\n",
        )

    expected_rows = [
        (
            "astero/private/demo_ast.f90:2",
            "astero_search_controls",
            "add_atmosphere",
        ),
        (
            "binary/private/demo_bin.f90:2",
            "binary_controls",
            "accretion_powered_irradiation",
        ),
        (
            "binary/private/demo_bin.f90:3",
            "binary_job",
            "change_ignore_rlof_flag",
        ),
        (
            "binary/private/demo_bin.f90:4",
            "controls",
            "absolute_cumulative_energy_err",
        ),
        (
            "binary/private/demo_bin.f90:5",
            "controls",
            "accrete_given_mass_fractions",
        ),
        (
            "star/private/demo_star.f90:3",
            "controls",
            "abs_diff_lg_lh_lg_ls_limit",
        ),
        (
            "star/private/demo_star.f90:4",
            "star_job",
            "adjust_abundances_for_new_isos",
        ),
        ("star/private/demo_star.f90:5", "eos", "cms_use_fixed_composition"),
        (
            "star/private/demo_star.f90:6-8",
            "controls",
            "absolute_cumulative_energy_err",
        ),
        (
            "star/private/demo_star.f90:9-10",
            "controls",
            "abs_diff_lg_lh_lg_ls_limit",
        ),
    ]

    def _make_cat(
        rows: list[tuple[str, str, str]], out_path: pathlib.Path
    ) -> pathlib.Path:
        blocks = ["schema_version = 1\n"]
        for idx, (src, nl, name) in enumerate(rows):
            blocks.append(
                "[[internal_writes]]\n"
                f'site_id = "s{idx}"\n'
                f'namelist = "{nl}"\n'
                f'mesa_name = "{name}"\n'
                f'mesa_source = "{src}"\n'
            )
        out_path.write_text("\n".join(blocks), encoding="utf-8")
        return out_path

    ok_cat = _make_cat(expected_rows, tmp_path / "ok.toml")
    ok_proc = _run_extract_script(
        "--mesa-dir", str(mesa), "--catalogue", str(ok_cat), "--check", "--json"
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    ok_payload = json.loads(ok_proc.stdout)
    assert ok_payload["missing"] == []
    assert ok_payload["spurious"] == []
    assert ok_payload["extracted_count"] == len(expected_rows)

    miss_cat = _make_cat(expected_rows[1:], tmp_path / "miss.toml")
    miss_proc = _run_extract_script(
        "--mesa-dir",
        str(mesa),
        "--catalogue",
        str(miss_cat),
        "--check",
        "--json",
    )
    assert miss_proc.returncode == 1
    assert len(json.loads(miss_proc.stdout)["missing"]) == 1

    extra_cat = _make_cat(
        [
            *expected_rows,
            (
                "star/private/demo_star.f90:99",
                "controls",
                "abs_diff_lg_lh_lg_ls_limit",
            ),
        ],
        tmp_path / "extra.toml",
    )
    extra_proc = _run_extract_script(
        "--mesa-dir",
        str(mesa),
        "--catalogue",
        str(extra_cat),
        "--check",
        "--json",
    )
    assert extra_proc.returncode == 1
    assert len(json.loads(extra_proc.stdout)["spurious"]) == 1

    mesa_env = os.environ.get("MESA_DIR")
    if mesa_env and pathlib.Path(mesa_env).is_dir():
        real_proc = _run_extract_script(
            "--mesa-dir",
            mesa_env,
            "--catalogue",
            str(REAL_MAP_DIR / "internal_writes.toml"),
            "--check",
            "--json",
        )
        assert real_proc.returncode == 0, real_proc.stderr
        real_payload = json.loads(real_proc.stdout)
        assert real_payload["missing"] == []
        assert real_payload["spurious"] == []
        assert (
            real_payload["extracted_count"] == real_payload["catalogue_count"]
        )


def test_count_migration_map_script_matches_internal_writes_toml() -> None:
    """Committed row-counting script matches ``internal_writes.toml``."""
    script = REPO_ROOT / "scripts" / "audit" / "count_migration_map.py"
    toml_path = REAL_MAP_DIR / "internal_writes.toml"
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(toml_path), "--json"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, f"Script failed: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert len(payload["fragments"]) == 1
    frag = payload["fragments"][0]

    entries = store.load_migration_map(REAL_MAP_DIR).internal_writes
    expected_total = len(entries)
    expected_unique_keys = len(
        {(entry.namelist.lower(), entry.mesa_name.lower()) for entry in entries}
    )
    expected_by_status: dict[str, int] = {}
    for entry in entries:
        key = entry.status.value
        expected_by_status[key] = expected_by_status.get(key, 0) + 1

    assert frag["fragment"] == "internal_writes.toml"
    assert frag["internal_writes_total"] == expected_total
    assert frag["internal_writes_unique_keys"] == expected_unique_keys
    assert frag["internal_writes_by_status"] == expected_by_status
    assert "column_evidence_summary" not in frag
