# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``spyres.migrate.convert`` and ``spyres convert`` CLI."""

from __future__ import annotations

import hashlib
import json
import pathlib
import tomllib

import pytest

from spyres import cli
from spyres.migrate import convert, resolver
from spyres.testing.harness import gap_markers

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip("\n"), encoding="utf-8")
    return path


def _make_minimal_mesa_defaults(root: pathlib.Path) -> pathlib.Path:
    """Create minimal .defaults files covering synthetic test controls."""
    _write(
        root / "star/defaults/star_job.defaults",
        """
        read_extra_star_job_inlist(1) = .false.
        extra_star_job_inlist_name(1) = 'undefined'
        load_saved_model = .false.
        load_model_filename = ''
        load_saved_photo = .false.
        load_photo_filename = ''
        create_pre_main_sequence_model = .false.
        file_for_uniform_xa = ''
        history_columns_file = ''
        profile_columns_file = ''
        pgstar_flag = .false.
        """,
    )
    _write(
        root / "star/defaults/controls.defaults",
        """
        read_extra_controls_inlist(1) = .false.
        extra_controls_inlist_name(1) = 'undefined'
        initial_mass = 1.0d0
        initial_z = 0.02d0
        mesh_delta_coeff = 1.0d0
        max_model_number = 100
        overshoot_f(:) = 0.0d0
        zams_filename = ''
        history_columns_file = ''
        profile_columns_file = ''
        """,
    )
    _write(
        root / "eos/defaults/eos.defaults",
        """
        read_extra_eos_inlist(1) = .false.
        extra_eos_inlist_name(1) = 'undefined'
        """,
    )
    _write(
        root / "kap/defaults/kap.defaults",
        """
        read_extra_kap_inlist(1) = .false.
        extra_kap_inlist_name(1) = 'undefined'
        Zbase = -1d0
        """,
    )
    _write(
        root / "colors/defaults/colors.defaults",
        """
        read_extra_colors_inlist(1) = .false.
        extra_colors_inlist_name(1) = 'undefined'
        """,
    )
    _write(
        root / "star/defaults/pgstar.defaults",
        """
        read_extra_pgstar_inlist(1) = .false.
        extra_pgstar_inlist_name(1) = 'undefined'
        HR_win_flag = .false.
        """,
    )
    _write(
        root / "binary/defaults/binary_job.defaults",
        """
        read_extra_binary_job_inlist(1) = .false.
        extra_binary_job_inlist_name(1) = 'undefined'
        inlist_names(1) = ''
        inlist_names(2) = ''
        evolve_both_stars = .true.
        """,
    )
    _write(
        root / "binary/defaults/binary_controls.defaults",
        """
        read_extra_binary_controls_inlist(1) = .false.
        extra_binary_controls_inlist_name(1) = 'undefined'
        m1 = 1.0d0
        m2 = 0.8d0
        binary_history_columns_file = ''
        """,
    )
    _write(
        root / "binary/defaults/pgbinary.defaults",
        """
        read_extra_pgbinary_inlist(1) = .false.
        extra_pgbinary_inlist_name(1) = 'undefined'
        Grid1_win_flag = .false.
        """,
    )
    _write(
        root / "astero/defaults/astero_search.defaults",
        """
        read_extra_astero_search_inlist(1) = .false.
        extra_astero_search_inlist_name(1) = 'undefined'
        nl(0:3) = 0
        freq_target(0:3,1:5) = -1d0
        freq_sigma(0:3,1:5) = -1d0
        """,
    )
    _write(
        root / "astero/defaults/astero_pgstar.defaults",
        """
        read_extra_astero_pgstar_inlist(1) = .false.
        extra_astero_pgstar_inlist_name(1) = 'undefined'
        echelle_win_flag = .false.
        """,
    )
    return root


def test_convert_star_includes_case_folding_subscripts_and_provenance(
    tmp_path: pathlib.Path,
) -> None:
    """Convert star case with nested include, case folding, and inputs."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "star_case"
    _write(cdir / "start.mod", "dummy mod content\n")
    _write(cdir / "comp.dat", "h1 0.7\n")
    _write(cdir / "history_columns.list", "model_number\nstar_age\n")
    _write(cdir / "profile_columns.list", "zone\nmass\n")
    _write(
        cdir / "inlist_common",
        """
        &controls
            MESH_delta_coeff = 1.2d0
            overshoot_f(1) = 0.016d0
            overshoot_f(2) = -0.0d0
        /
        """,
    )
    _write(
        cdir / "inlist",
        """
        &star_job
            load_saved_model = .true.
            load_model_filename = 'start.mod'
            file_for_uniform_xa = 'comp.dat'
            pgstar_flag = .true.
        /
        &kap
            Zbase = 0.014d0
        /
        &controls
            read_extra_controls_inlist(1) = .true.
            extra_controls_inlist_name(1) = 'inlist_common'
            initial_mass = 1.5d0
            MESH_delta_coeff = 0.5d0
        /
        &pgstar
            HR_win_flag = .true.
        /
        """,
    )

    r1 = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, validate=True
    )
    r2 = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, validate=True
    )
    assert r1.config_toml == r2.config_toml
    assert r1.provenance_toml == r2.provenance_toml
    assert r1.suite == "star"
    assert (
        r1.config_sha256
        == hashlib.sha256(r1.config_toml.encode("utf-8")).hexdigest()
    )

    cfg = tomllib.loads(r1.config_toml)
    assert cfg["schema"] == convert.CONFIG_SCHEMA_TAG
    assert cfg["mesa_release"] == "26.4.1"
    assert "pgstar" not in cfg
    assert r1.omitted_pgstar_counts == {"pgstar": 1}
    assert cfg["inputs"]["initial_state"] == "model_file"
    assert cfg["inputs"]["load_model"] == "start.mod"
    assert cfg["inputs"]["uniform_xa_file"] == "comp.dat"
    assert cfg["inputs"]["history_columns_file"] == "history_columns.list"
    assert cfg["inputs"]["profile_columns_file"] == "profile_columns.list"
    assert "load_model" in cfg["inputs"]["sha256"]
    assert "load_saved_model" not in cfg.get("star_job", {})
    assert "read_extra_controls_inlist" not in cfg["controls"]
    assert cfg["kap"]["zbase"] == 0.014
    # In MESA DFS order, the child include runs after the parent block ends.
    assert cfg["controls"]["mesh_delta_coeff"] == 1.2
    assert cfg["controls"]["overshoot_f(1)"] == 0.016
    assert cfg["controls"]["overshoot_f(2)"] == 0.0
    assert "-0.0" in r1.config_toml
    assert "(orig: Zbase)" in r1.config_toml

    prov = tomllib.loads(r1.provenance_toml)
    assert prov["schema"] == convert.PROVENANCE_SCHEMA_TAG
    assert prov["config_sha256"] == r1.config_sha256
    by_key = {(e["namelist"], e["key"]): e for e in prov["entries"]}
    assert by_key[("kap", "zbase")]["original_key"] == "Zbase"
    mesh_hist = by_key[("controls", "mesh_delta_coeff")]["history"]
    assert len(mesh_hist) == 2
    assert any(ev["include_chain"] for ev in mesh_hist)
    assert by_key[("pgstar", "hr_win_flag")]["effective_value"] is True


def test_convert_binary_inlines_components_and_pgstar_opt_in(
    tmp_path: pathlib.Path,
) -> None:
    """Binary conversion emits [binary.star1/star2.*] and handles pgbinary."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "bin_case"
    _write(cdir / "binary_history_columns.list", "age\nperiod_days\n")
    _write(
        cdir / "inlist1",
        """
        &controls
            initial_mass = 5.0d0
        /
        &pgstar
            HR_win_flag = .true.
        /
        """,
    )
    _write(
        cdir / "inlist2",
        """
        &controls
            initial_mass = 2.0d0
        /
        """,
    )
    _write(
        cdir / "inlist",
        """
        &binary_job
            inlist_names(1) = 'inlist1'
            inlist_names(2) = 'inlist2'
            evolve_both_stars = .true.
        /
        &binary_controls
            m1 = 5.0d0
            m2 = 2.0d0
        /
        &pgbinary
            Grid1_win_flag = .true.
        /
        """,
    )

    res_default = convert.convert_case(cdir, mesa_dir=mesa, repo_root=REPO_ROOT)
    assert res_default.suite == "binary"
    cfg = res_default.parsed_config
    assert "controls" not in cfg
    assert "pgbinary" not in cfg
    assert "inlist_names" not in cfg["binary_job"]
    assert cfg["inputs"]["binary_history_columns_file"] == (
        "binary_history_columns.list"
    )
    assert cfg["binary"]["star1"]["controls"]["initial_mass"] == 5.0
    assert cfg["binary"]["star2"]["controls"]["initial_mass"] == 2.0
    assert "pgstar" not in cfg["binary"]["star1"]
    assert res_default.omitted_pgstar_counts == {"pgbinary": 1, "pgstar": 1}

    res_keep = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, keep_pgstar=True
    )
    cfg_keep = res_keep.parsed_config
    assert cfg_keep["pgbinary"]["grid1_win_flag"] is True
    assert cfg_keep["binary"]["star1"]["pgstar"]["hr_win_flag"] is True


def test_convert_astero_zero_based_arrays_and_float_coercion(
    tmp_path: pathlib.Path,
) -> None:
    """Astero keeps 0-based keys, coerces float defaults, and gates pgstar."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "astero_case"
    _write(
        cdir / "inlist",
        """
        &astero_search_controls
            nl(0) = 4
            freq_target(0,1) = 0
            freq_sigma(0,1) = 0.35d0
        /
        &astero_pgstar_controls
            echelle_win_flag = .true.
        /
        """,
    )

    res = convert.convert_case(cdir, mesa_dir=mesa, repo_root=REPO_ROOT)
    assert res.suite == "astero"
    ast_tbl = res.parsed_config["astero_search_controls"]
    assert ast_tbl["nl(0)"] == 4
    assert isinstance(ast_tbl["freq_target(0,1)"], float)
    assert ast_tbl["freq_target(0,1)"] == 0.0
    assert ast_tbl["freq_sigma(0,1)"] == 0.35
    assert "astero_pgstar_controls" not in res.parsed_config
    assert res.omitted_pgstar_counts == {"astero_pgstar_controls": 1}

    res_keep = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, keep_pgstar=True
    )
    assert (
        res_keep.parsed_config["astero_pgstar_controls"]["echelle_win_flag"]
        is True
    )


def test_convert_multi_stage_rn_re_and_env_vars(
    tmp_path: pathlib.Path,
) -> None:
    """Multi-stage rn script emits non-bleeding [[stages]] and env vars."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "multi_case"
    _write(
        cdir / "rn",
        """
        #!/usr/bin/env bash
        source "${MESA_DIR}/star/test_suite/test_suite_helpers"
        do_one inlist_p1 p1.mod LOGS_1
        if [[ "${MESA_SKIP_OPTIONAL:-f}" != "t" ]]; then
            do_one inlist_opt opt.mod LOGS_OPT
        fi
        do_one inlist_p2 p2.mod LOGS_2
        """,
    )
    _write(
        cdir / "re",
        """
        #!/usr/bin/env bash
        export OMP_NUM_THREADS=2
        ./star
        """,
    )
    _write(
        cdir / "inlist_p1",
        """
        &star_job
            create_pre_main_sequence_model = .true.
        /
        &controls
            max_model_number = 25
        /
        """,
    )
    _write(
        cdir / "inlist_opt",
        """
        &star_job
            load_saved_model = .true.
            load_model_filename = 'p1.mod'
        /
        &controls
            max_model_number = 50
        /
        """,
    )
    _write(
        cdir / "inlist_p2",
        """
        &star_job
            load_saved_model = .true.
            load_model_filename = 'p1.mod'
        /
        &controls
            mesh_delta_coeff = 0.8d0
        /
        """,
    )

    res_skip = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, skip_optional=True
    )
    assert res_skip.stage_count == 2
    st_list = res_skip.parsed_config["stages"]
    assert [s["handoff"] for s in st_list] == ["fresh", "saved_model"]
    assert all(s["handoff"] != "in_memory" for s in st_list)
    assert st_list[0]["output_model"] == "p1.mod"
    assert st_list[0]["logs_dir"] == "LOGS_1"
    assert "max_model_number" not in st_list[1]["controls"]
    assert res_skip.env_vars == (
        "MESA_DIR",
        "MESA_SKIP_OPTIONAL",
        "OMP_NUM_THREADS",
    )

    res_all = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, skip_optional=False
    )
    assert res_all.stage_count == 3
    assert any(
        s.get("optional") is True for s in res_all.parsed_config["stages"]
    )


def test_validate_config_rejects_schema_violations() -> None:
    """Validator rejects unknown keys, includes, inline provenance, slices."""
    inv = convert.load_namelist_key_inventory(REPO_ROOT)

    bad_cases: list[tuple[str, str]] = [
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            'extra_root = 1\n[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n',
            "unknown top-level",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\nbogus = 1\n',
            "run: unknown key",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[provenance]\nschema = "spyres-provenance/1"\n',
            "inline [provenance]",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            "[kap]\nZbase = 0.02\n",
            "canonical lowercase",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[controls]\n"read_extra_controls_inlist(1)" = true\n',
            "unexpanded include",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            "[controls]\novershoot_f = { index = 1, value = 0.016 }\n",
            "nested slot objects",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[controls]\n"overshoot_f(1:3)" = 0.01\n"overshoot_f(1)" = 0.02\n',
            "overlapping subscript",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[controls]\n"overshoot_f(3:1)" = 0.01\n',
            "slice bound 3 > 1",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[controls]\n"overshoot_f(0)" = 0.01\n',
            "below minimum 1",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[[stages]]\nname = "s1"\nhandoff = "in_memory"\n',
            "stages[0].handoff",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "binary"\nphysics = "mesa-26.4.1"\n'
            "[controls]\ninitial_mass = 1.0\n",
            "forbidden for suite='binary'",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            "[binary_controls]\nm1 = 1.0\n",
            "only allowed when run.suite='binary'",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[policy]\nacknowledge = ["CFG-*"]\n',
            "blanket wildcard",
        ),
    ]
    for toml_text, needle in bad_cases:
        with pytest.raises(convert.ConversionConfigError) as exc_info:
            convert.validate_config_toml(toml_text, key_inventory=inv)
        assert needle in str(exc_info.value)


def test_spyres_convert_cli_resolve_and_shorthand(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise ``spyres convert resolve`` and shorthand CLI forms."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "cli_case"
    _write(
        cdir / "inlist",
        """
        &controls
            initial_mass = 1.2d0
        /
        &pgstar
            HR_win_flag = .true.
        /
        """,
    )

    out_dir = tmp_path / "out_dir"
    rc = cli.main(
        [
            "convert",
            "resolve",
            str(cdir),
            "--mesa-dir",
            str(mesa),
            "--out",
            str(out_dir),
            "--json",
            "--keep-pgstar",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == convert.CONFIG_SCHEMA_TAG
    assert (out_dir / "spyres.toml").is_file()
    assert (out_dir / "spyres.provenance.toml").is_file()
    cfg_text = (out_dir / "spyres.toml").read_text(encoding="utf-8")
    assert "[pgstar]" in cfg_text
    assert (
        hashlib.sha256(cfg_text.encode("utf-8")).hexdigest()
        == payload["config_sha256"]
    )

    out_toml = tmp_path / "custom.toml"
    rc2 = cli.main(
        ["convert", str(cdir), "--mesa-dir", str(mesa), "--out", str(out_toml)]
    )
    assert rc2 == 0
    assert out_toml.is_file()
    assert (tmp_path / "custom.provenance.toml").is_file()
    assert "[pgstar]" not in out_toml.read_text(encoding="utf-8")

    rc_bad = cli.main(["convert", "resolve", str(tmp_path / "does_not_exist")])
    assert rc_bad == 1
    assert "Traceback" not in capsys.readouterr().err


def test_convert_manifest_106_cases_round_trip() -> None:
    """Convert and validate all 106 MESA 26.4.1 manifest cases."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return

    cases = list(resolver.iter_case_manifest_dirs(REPO_ROOT, mesa_dir))
    assert len(cases) == 106
    omitted_total = 0
    for suite, case, cdir in cases:
        r1 = convert.convert_case(
            cdir, mesa_dir=mesa_dir, repo_root=REPO_ROOT, validate=True
        )
        r2 = convert.convert_case(
            cdir, mesa_dir=mesa_dir, repo_root=REPO_ROOT, validate=True
        )
        assert r1.config_toml == r2.config_toml, f"{suite}/{case}"
        assert r1.provenance_toml == r2.provenance_toml, f"{suite}/{case}"
        assert not r1.resolver_errors, f"{suite}/{case}: {r1.resolver_errors}"
        assert not r1.validation_errors, (
            f"{suite}/{case}: {r1.validation_errors}"
        )
        prov = tomllib.loads(r1.provenance_toml)
        assert prov["schema"] == convert.PROVENANCE_SCHEMA_TAG
        assert prov["config_sha256"] == r1.config_sha256
        omitted_total += sum(r1.omitted_pgstar_counts.values())

    assert omitted_total > 0
