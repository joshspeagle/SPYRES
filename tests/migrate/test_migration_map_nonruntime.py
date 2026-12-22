# SPDX-License-Identifier: GPL-3.0-or-later
"""Non-runtime migration-map row acceptance checks (#2004).

Covers ``headless_plotting``, ``unused``, and ``not_applicable`` entries in
``benchmarks/migration_map/`` so each status carries direct executable
evidence that rows are accepted without runtime Python API exposure and, for
``headless_plotting`` / ``unused`` controls, classify under ``CFG-INERT-004``.
"""

from __future__ import annotations

import importlib.util
import io
import pathlib
import sys
import tomllib
import types
from contextlib import redirect_stderr, redirect_stdout
from typing import Any

import pytest

from spyres.migrate import convert, schema

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
MAP_DIR: pathlib.Path = REPO_ROOT / "benchmarks" / "migration_map"


def _load_rows_by_status(status: str) -> list[tuple[str, dict[str, Any]]]:
    matched: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(MAP_DIR.glob("*.toml")):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        for key in ("rows", "internal_writes"):
            for row in data.get(key, []):
                if row.get("status") == status:
                    matched.append((path.name, row))
    return matched


def _assert_non_runtime_contract(status: schema.MigrationStatus) -> None:
    rows = _load_rows_by_status(status.value)
    assert rows, f"expected {status.value} rows in benchmarks/migration_map"
    for fname, row in rows:
        ident = row.get("mesa_name", row.get("site_id", ""))
        assert schema.MigrationStatus(row["status"]) is status
        assert row.get("python_name", "") == "", (
            f"{fname}:{ident}: {status.value} row must not expose a runtime "
            f"python_name ({row.get('python_name')!r})"
        )
        if row.get("kind") == "control":
            namelist = str(row.get("namelist", ""))
            assert namelist, f"{fname}:{ident}: control row missing namelist"
        assert row.get("mesa_source", ""), (
            f"{fname}:{ident}: {status.value} row missing mesa_source"
        )


def test_headless_plotting_rows_accepted_with_no_runtime_effect() -> None:
    """Every headless_plotting row keeps empty python_name and metadata."""
    _assert_non_runtime_contract(schema.MigrationStatus.HEADLESS_PLOTTING)
    rows = _load_rows_by_status(schema.MigrationStatus.HEADLESS_PLOTTING.value)
    valid_ps = {p.value for p in schema.PlotSupport}
    nonruntime_ev = (
        "test:tests/migrate/test_migration_map_nonruntime.py::"
        "test_headless_plotting_rows_accepted_with_no_runtime_effect"
    )
    for fname, row in rows:
        ident = row.get("mesa_name", row.get("site_id", ""))
        nl = str(row.get("namelist", ""))
        ps = str(row.get("plot_support", ""))
        po = str(row.get("plot_option", ""))
        ev = str(row.get("evidence", ""))
        issues = row.get("issues", [])
        if nl not in schema.PLOT_SUPPORT_NAMELISTS:
            assert ps == "", f"{fname}:{ident}: unexpected plot_support {ps!r}"
            assert po == "", f"{fname}:{ident}: unexpected plot_option {po!r}"
            assert ev == nonruntime_ev, f"{fname}:{ident}: {ev!r}"
            continue
        assert ps in valid_ps, f"{fname}:{ident}: invalid plot_support {ps!r}"
        if ps in {"honoured", "approximated"}:
            assert po.startswith("spyres.plotting."), (
                f"{fname}:{ident}: expected spyres.plotting.* plot_option, "
                f"got {po!r}"
            )
            expected_ev = (
                "test:tests/plotting/test_plotting_controls_map.py::"
                "test_every_mapped_plotting_control_affects_parsed_spec"
                f"[{nl}:{ident}]"
            )
            assert ev == expected_ev, (
                f"{fname}:{ident}: expected {expected_ev!r}, got {ev!r}"
            )
        else:
            assert po == "", f"{fname}:{ident}: ignored row has plot_option"
            assert schema.IGNORED_PLOTTING_ISSUE in issues, (
                f"{fname}:{ident}: ignored row missing #804"
            )
            assert ev == nonruntime_ev, (
                f"{fname}:{ident}: ignored row must not carry plotting test "
                f"evidence ({ev!r})"
            )


def test_unused_rows_accepted_with_no_runtime_effect() -> None:
    """Every unused row is accepted with no runtime Python API."""
    _assert_non_runtime_contract(schema.MigrationStatus.UNUSED)


def test_not_applicable_rows_accepted_with_no_runtime_effect() -> None:
    """Every not_applicable row is accepted with no runtime Python API."""
    _assert_non_runtime_contract(schema.MigrationStatus.NOT_APPLICABLE)


def _load_generator() -> types.ModuleType:
    path = REPO_ROOT / "scripts" / "audit" / "generate_plotting_controls_map.py"
    spec = importlib.util.spec_from_file_location(
        "generate_plotting_controls_map_test", path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_plotting_controls_generator_check_and_drift_detection(
    tmp_path: pathlib.Path,
) -> None:
    """Generator ``--check`` passes on repo and fails on drifted rows."""
    gen = _load_generator()
    rc, counts, diffs = gen.run_generator(REPO_ROOT, check_only=True)
    assert rc == 0, diffs
    assert diffs == []
    assert counts["honoured"] == 497
    assert counts["approximated"] == 242
    assert counts["ignored"] == 3620

    # Mirror just the inputs the generator reads and drift one row.
    src_plot = REPO_ROOT / "src" / "spyres" / "plotting" / "pgstar"
    dst_plot = tmp_path / "src" / "spyres" / "plotting" / "pgstar"
    dst_plot.mkdir(parents=True)
    for fn in (
        "case.py",
        "_grid_namelist.py",
        "_grid_dispatch.py",
        "text.py",
        "cmd.py",
    ):
        (dst_plot / fn).write_bytes((src_plot / fn).read_bytes())
    dst_tests = tmp_path / "tests"
    for rel in (
        "plotting/test_plotting_controls_map.py",
        "migrate/test_migration_map_nonruntime.py",
    ):
        p = dst_tests / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((REPO_ROOT / "tests" / rel).read_bytes())
    dst_mm = tmp_path / "benchmarks" / "migration_map"
    dst_mm.mkdir(parents=True)
    for fn in (
        "controls_pgstar.toml",
        "controls_pgbinary.toml",
        "controls_astero.toml",
    ):
        txt = (MAP_DIR / fn).read_text(encoding="utf-8")
        if fn == "controls_astero.toml":
            txt = txt.replace(
                'plot_support = "ignored"', 'plot_support = "honoured"', 1
            )
        (dst_mm / fn).write_text(txt, encoding="utf-8")
    rc_bad, _c, bad_diffs = gen.run_generator(tmp_path, check_only=True)
    assert rc_bad == 1
    assert any("controls_astero.toml" in d for d in bad_diffs)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"plot_support": ""}, "plot_support"),
        ({"plot_support": "bogus"}, "plot_support"),
        (
            {
                "plot_support": "honoured",
                "plot_option": "",
                "evidence": (
                    "test:tests/plotting/test_plotting_pgstar_case.py::"
                    "test_grid_namelist_and_panel_specs_parse_all_reader_keys"
                ),
            },
            "plot_option",
        ),
        (
            {
                "plot_support": "approximated",
                "plot_option": "spyres.plotting.pgstar.case:enabled_panels:x",
                "evidence": (
                    "test:tests/migrate/test_migration_map_nonruntime.py::"
                    "test_headless_plotting_rows_accepted_with_no_runtime_effect"
                ),
            },
            "test:",
        ),
        (
            {
                "plot_support": "ignored",
                "plot_option": "spyres.plotting.pgstar.case:enabled_panels:x",
                "issues": ["#804"],
            },
            "plot_option",
        ),
        (
            {"plot_support": "ignored", "issues": []},
            "#804",
        ),
        (
            {"namelist": "star_job", "plot_support": "ignored"},
            "only allowed",
        ),
    ],
)
def test_schema_validates_plot_support_and_plot_option(
    overrides: dict[str, Any], match: str
) -> None:
    """Schema enforces ``plot_support`` and ``plot_option`` invariants."""
    base: dict[str, Any] = {
        "kind": "control",
        "namelist": "pgstar",
        "mesa_name": "Abundance_file_aspect_ratio",
        "mesa_source": "star/defaults/pgstar.defaults:576",
        "rust_target": "",
        "python_name": "",
        "status": "headless_plotting",
        "transform": "",
        "evidence": (
            "test:tests/migrate/test_migration_map_nonruntime.py::"
            "test_headless_plotting_rows_accepted_with_no_runtime_effect"
        ),
        "issues": ["#804"],
    }
    if overrides.get("plot_support") == "approximated":
        base["evidence"] = "case:star/1.3M_ms_high_Z"
    base.update(overrides)
    if base.get("plot_support") == "":
        base.pop("plot_support", None)
    entry, errors = schema.parse_row_mapping(
        base, origin="test.toml#rows[0]", expected_kind=schema.EntryKind.CONTROL
    )
    assert entry is None
    assert any(match in e for e in errors), errors


def test_convert_reports_grouped_non_default_ignored_plotting_controls(
    tmp_path: pathlib.Path,
) -> None:
    """Converter emits one provenance note per namelist and one stderr line."""
    mesa = tmp_path / "mesa"
    for rel, text in (
        (
            "star/defaults/pgstar.defaults",
            "Grid1_win_flag = .false.\n"
            "Grid1_title = ''\n"
            "History_Panels1_win_width = 6\n"
            "Abundance_xmin = -101d0\n"
            "Abundance_xmax = -101d0\n",
        ),
        (
            "star/defaults/star_job.defaults",
            "create_pre_main_sequence_model = .false.\n",
        ),
        ("star/defaults/controls.defaults", "initial_mass = 1d0\n"),
        ("eos/defaults/eos.defaults", ""),
        ("kap/defaults/kap.defaults", ""),
        ("colors/defaults/colors.defaults", ""),
        ("binary/defaults/binary_job.defaults", ""),
        ("binary/defaults/binary_controls.defaults", ""),
        (
            "binary/defaults/pgbinary.defaults",
            "Orbit_win_flag = .false.\nOrbit_win_width = 6\n",
        ),
        ("astero/defaults/astero_search.defaults", ""),
        ("astero/defaults/astero_pgstar.defaults", ""),
    ):
        p = mesa / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    # Case 1: default-valued ignored + honoured/approximated -> silent stderr.
    silent_dir = tmp_path / "silent_case"
    silent_dir.mkdir()
    (silent_dir / "inlist").write_text(
        "&star_job\n"
        "  create_pre_main_sequence_model = .true.\n"
        "/\n"
        "&pgstar\n"
        "  Grid1_win_flag = .true.\n"
        "  Grid1_title = 'Custom'\n"
        "  History_Panels1_win_width = 6\n"
        "/\n",
        encoding="utf-8",
    )
    out_silent = tmp_path / "out_silent"
    err_silent = io.StringIO()
    with redirect_stdout(io.StringIO()), redirect_stderr(err_silent):
        rc_s = convert.main(
            [
                "resolve",
                str(silent_dir),
                "--mesa-dir",
                str(mesa),
                "--repo-root",
                str(REPO_ROOT),
                "--out",
                str(out_silent),
            ]
        )
    assert rc_s == 0
    assert err_silent.getvalue() == ""
    prov_s = tomllib.loads(
        (out_silent / "spyres.provenance.toml").read_text(encoding="utf-8")
    )
    assert "notes" not in prov_s

    # Case 2: non-default ignored controls in pgstar (2) and pgbinary (1).
    noisy_dir = tmp_path / "noisy_case"
    noisy_dir.mkdir()
    (noisy_dir / "inlist").write_text(
        "&star_job\n"
        "  create_pre_main_sequence_model = .true.\n"
        "/\n"
        "&pgstar\n"
        "  Grid1_win_flag = .true.\n"
        "  History_Panels1_win_width = 6\n"
        "  Abundance_xmin = 0.0\n"
        "  Abundance_xmax = 1.0\n"
        "/\n"
        "&pgbinary\n"
        "  Orbit_win_flag = .true.\n"
        "  Orbit_win_width = 9\n"
        "/\n",
        encoding="utf-8",
    )
    out_noisy = tmp_path / "out_noisy"
    err_noisy = io.StringIO()
    with redirect_stdout(io.StringIO()), redirect_stderr(err_noisy):
        rc_n = convert.main(
            [
                "resolve",
                str(noisy_dir),
                "--mesa-dir",
                str(mesa),
                "--repo-root",
                str(REPO_ROOT),
                "--out",
                str(out_noisy),
            ]
        )
    assert rc_n == 0
    err_lines = err_noisy.getvalue().splitlines()
    assert len(err_lines) == 1, err_lines
    assert err_lines[0].startswith(
        "note: ignored 3 non-default plotting control(s) (deferred to #804): "
    )
    assert "pgbinary (1): orbit_win_width" in err_lines[0]
    assert "pgstar (2): abundance_xmax, abundance_xmin" in err_lines[0]

    prov_n = tomllib.loads(
        (out_noisy / "spyres.provenance.toml").read_text(encoding="utf-8")
    )
    notes = prov_n["notes"]
    assert len(notes) == 2
    assert notes[0]["namelist"] == "pgbinary"
    assert notes[0]["count"] == 1
    assert notes[0]["names"] == ["orbit_win_width"]
    assert notes[0]["issue"] == "#804"
    assert notes[1]["namelist"] == "pgstar"
    assert notes[1]["count"] == 2
    assert notes[1]["names"] == ["abundance_xmax", "abundance_xmin"]
    assert notes[1]["issue"] == "#804"
