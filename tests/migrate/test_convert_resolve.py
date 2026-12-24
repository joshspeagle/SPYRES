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


def test_convert_astero_zero_based_arrays_and_untyped_emission(
    tmp_path: pathlib.Path,
) -> None:
    """Astero keeps 0-based keys, emits untyped values as resolved, gates pg."""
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
    # freq_target is declared real(dp) :: freq_target(0:3,max_nl) in
    # astero/public/astero_def.f90:123 (#2024), so 0 coerces to float 0.0.
    assert type(ast_tbl["freq_target(0,1)"]) is float
    assert ast_tbl["freq_target(0,1)"] == 0.0
    assert ast_tbl["freq_sigma(0,1)"] == 0.35
    untyped = [
        i
        for i in res.items
        if i.category == "type_unknown" and i.key == "freq_target(0,1)"
    ]
    assert untyped == []
    assert "astero_pgstar_controls" not in res.parsed_config
    assert res.omitted_pgstar_counts == {"astero_pgstar_controls": 1}

    res_keep = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, keep_pgstar=True
    )
    assert (
        res_keep.parsed_config["astero_pgstar_controls"]["echelle_win_flag"]
        is True
    )


def test_convert_coerces_array_declared_types_and_preserves_untyped() -> None:
    """Array attrs after a top-level comma strip cleanly; untyped stays raw."""
    real_val, real_known = convert._coerce_value_for_declared_type(
        1, "real, dimension(max_num_history_panels)"
    )
    assert type(real_val) is float
    assert real_val == 1.0
    assert real_known is True

    real_dp_val, real_dp_known = convert._coerce_value_for_declared_type(
        -1, "real(dp), dimension(0:3,max_nl), parameter"
    )
    assert type(real_dp_val) is float
    assert real_dp_val == -1.0
    assert real_dp_known is True

    int_val, int_known = convert._coerce_value_for_declared_type(
        2.0, "integer, dimension(0:3)"
    )
    assert type(int_val) is int
    assert int_val == 2
    assert int_known is True

    raw_val, raw_known = convert._coerce_value_for_declared_type(0, None)
    assert type(raw_val) is int
    assert raw_val == 0
    assert raw_known is False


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
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[[stages]]\nname = "s1"\nhandoff = "fresh"\n'
            'pre_copy = [{ src = "a.mod", dst = "b.mod", extra = "x" }]\n',
            "expected exact keys",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[[stages]]\nname = "s1"\nhandoff = "fresh"\n'
            'pre_copy = [{ src = "a.mod" }]\n',
            "expected exact keys",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[[stages]]\nname = "s1"\nhandoff = "fresh"\n'
            'pre_copy = [{ src = "   ", dst = "b.mod" }]\n',
            "required non-empty string",
        ),
        (
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            '[[stages]]\nname = "s1"\nhandoff = "fresh"\n'
            'pre_copy = [{ src = "a.mod", dst = "" }]\n',
            "required non-empty string",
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


def _assert_section_values_match_resolved(
    label: str,
    resolved_map: dict[tuple[str, str], resolver.ControlProvenance],
    table: dict[str, object],
    consumed: set[tuple[str, str]],
    declared_type_map: dict[tuple[str, str], str],
) -> None:
    """Assert every emitted control matches its resolved effective value."""
    for (sec, key), cp in resolved_map.items():
        if cp.is_default_only:
            continue
        if key.startswith("read_extra_") or key.startswith("extra_"):
            continue
        if sec in convert.GUI_SECTIONS:
            continue
        if (sec, key) in consumed:
            continue
        if sec == "binary_job" and key == "inlist_names":
            continue
        non_def = [
            ev
            for ev in cp.history
            if ev.kind != resolver.WriteKind.MESA_DEFAULT
        ]
        raw_sec_tbl = table.get(sec, {})
        assert isinstance(raw_sec_tbl, dict)
        dtype = declared_type_map.get((sec, key))
        if cp.element_values:
            slots = sorted(
                {
                    ev.subscript
                    for ev in non_def
                    if ev.subscript is not None
                    and ev.value is not None
                    and ev.subscript in cp.element_values
                }
            )
            for slot in slots:
                rkey = f"{key}({slot})"
                exp, _ = convert._coerce_value_for_declared_type(
                    cp.element_values[slot], dtype
                )
                assert rkey in raw_sec_tbl, f"{label}: missing {sec}.{rkey}"
                got = raw_sec_tbl[rkey]
                assert got == exp and type(got) is type(exp), (
                    f"{label}: {sec}.{rkey} got {got!r} != {exp!r}"
                )
            for tk in raw_sec_tbl:
                if tk.startswith(f"{key}(") and tk.endswith(")"):
                    slot = tk[len(key) + 1 : -1]
                    assert slot in slots, (
                        f"{label}: unexpected default slot {sec}.{tk}"
                    )
        else:
            raw_val = cp.effective_value
            assert not isinstance(raw_val, dict)
            exp, _ = convert._coerce_value_for_declared_type(raw_val, dtype)
            assert key in raw_sec_tbl, f"{label}: missing {sec}.{key}"
            got = raw_sec_tbl[key]
            assert got == exp and type(got) is type(exp), (
                f"{label}: {sec}.{key} got {got!r} != {exp!r}"
            )


def test_convert_missing_include_fails_and_writes_no_output(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing include (CFG-INC-001) fails CLI exit 1 with no output files."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "bad_inc"
    _write(
        cdir / "inlist",
        """
        &controls
            read_extra_controls_inlist(1) = .true.
            extra_controls_inlist_name(1) = 'does_not_exist'
        /
        """,
    )
    with pytest.raises(convert.ConversionConfigError, match="CFG-INC-001"):
        convert.convert_case(cdir, mesa_dir=mesa, repo_root=REPO_ROOT)

    out_dir = tmp_path / "out_bad"
    rc = cli.main(
        [
            "convert",
            "resolve",
            str(cdir),
            "--mesa-dir",
            str(mesa),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "CFG-INC-001" in err
    assert "Traceback" not in err
    assert not (out_dir / "spyres.toml").exists()
    assert not (out_dir / "spyres.provenance.toml").exists()


def test_convert_emits_unported_extras_stub_only_for_non_stock(
    tmp_path: pathlib.Path,
) -> None:
    """Non-stock run_star_extras.f90 emits unported_extras_stub; stock none."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    stock_src = """
    module run_star_extras
      implicit none
      contains
      subroutine extras_controls(id, ierr)
        integer, intent(in) :: id
        integer, intent(out) :: ierr
        ierr = 0
      end subroutine extras_controls
    end module run_star_extras
    """
    _write(mesa / "star/work/src/run_star_extras.f90", stock_src)
    _write(
        mesa / "star/test_suite/tmpl_a/src/run_star_extras.f90",
        stock_src,
    )
    _write(
        mesa / "star/test_suite/tmpl_b/src/run_star_extras.f90",
        stock_src,
    )

    inlist_text = "&controls\n  initial_mass = 1.0d0\n/\n"
    stock_case = tmp_path / "stock_case"
    _write(stock_case / "inlist", inlist_text)
    _write(stock_case / "src/run_star_extras.f90", stock_src)
    r_stock = convert.convert_case(
        stock_case, mesa_dir=mesa, repo_root=REPO_ROOT
    )
    assert r_stock.category_counts.get("unported_extras_stub", 0) == 0

    custom_case = tmp_path / "custom_case"
    _write(custom_case / "inlist", inlist_text)
    _write(
        custom_case / "src/run_star_extras.f90",
        """
        module run_star_extras
          implicit none
          contains
          subroutine extras_controls(id, ierr)
            integer, intent(in) :: id
            integer, intent(out) :: ierr
            ierr = 0
            s% other_mlt => my_custom_mlt
          end subroutine extras_controls
          subroutine my_custom_mlt(id, ierr)
            integer, intent(in) :: id
            integer, intent(out) :: ierr
            ierr = 0
          end subroutine my_custom_mlt
        end module run_star_extras
        """,
    )
    r_custom = convert.convert_case(
        custom_case, mesa_dir=mesa, repo_root=REPO_ROOT
    )
    assert r_custom.category_counts.get("unported_extras_stub") == 1
    stubs = [i for i in r_custom.items if i.category == "unported_extras_stub"]
    assert stubs[0].source_file == "src/run_star_extras.f90"
    assert "my_custom_mlt" in stubs[0].detail
    assert "other_mlt" in stubs[0].detail


def test_convert_emits_optional_stages_with_fallback_model(
    tmp_path: pathlib.Path,
) -> None:
    """Default conversion emits optional stages with fallback_model."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "opt_case"
    _write(
        cdir / "rn",
        """
        #!/usr/bin/env bash
        source "${MESA_DIR}/star/test_suite/test_suite_helpers"
        do_one inlist_p1 p1.mod LOGS_1
        if [ -n "$MESA_SKIP_OPTIONAL" ]; then
           cp standard_mid.mod mid.mod
        else
           do_one inlist_mid mid.mod LOGS_MID
           cp mid.mod standard_mid.mod
        fi
        do_one inlist_p2 final.mod LOGS_2
        """,
    )
    _write(
        cdir / "inlist_p1",
        "&star_job\n  create_pre_main_sequence_model = .true.\n/\n",
    )
    _write(
        cdir / "inlist_mid",
        "&star_job\n  load_saved_model = .true.\n"
        "  load_model_filename = 'p1.mod'\n/\n",
    )
    _write(
        cdir / "inlist_p2",
        "&star_job\n  load_saved_model = .true.\n"
        "  load_model_filename = 'mid.mod'\n/\n",
    )

    r_default = convert.convert_case(cdir, mesa_dir=mesa, repo_root=REPO_ROOT)
    assert r_default.stage_count == 3
    mid = r_default.parsed_config["stages"][1]
    assert mid["optional"] is True
    assert mid["fallback_model"] == "standard_mid.mod"
    assert mid["output_model"] == "mid.mod"
    assert "pre_copy" not in r_default.parsed_config["stages"][2]

    r_skip = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, skip_optional=True
    )
    assert r_skip.stage_count == 2
    assert r_skip.parsed_config["stages"][1]["pre_copy"] == [
        {"src": "standard_mid.mod", "dst": "mid.mod"}
    ]


def test_convert_single_stage_skip_optional_cp_and_writeback(
    tmp_path: pathlib.Path,
) -> None:
    """Single optional-skip cp emits 1-element [[stages]] with pre_copy."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "single_opt_cp"
    _write(
        cdir / "rn",
        """
        #!/usr/bin/env bash
        source "${MESA_DIR}/star/test_suite/test_suite_helpers"
        if [ -n "$MESA_SKIP_OPTIONAL" ]; then
           cp standard_zams.mod zams.mod
        else
           do_one inlist_zams zams.mod
           cp zams.mod standard_zams.mod
        fi
        do_one inlist_main final.mod
        """,
    )
    _write(
        cdir / "inlist_zams",
        "&star_job\n  create_pre_main_sequence_model = .true.\n/\n",
    )
    _write(
        cdir / "inlist_main",
        "&star_job\n  load_saved_model = .true.\n"
        "  load_model_filename = 'zams.mod'\n/\n",
    )

    r_skip = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, skip_optional=True
    )
    assert r_skip.stage_count == 1
    assert len(r_skip.parsed_config["stages"]) == 1
    st0 = r_skip.parsed_config["stages"][0]
    assert st0["pre_copy"] == [{"src": "standard_zams.mod", "dst": "zams.mod"}]
    convert.validate_config_toml(r_skip.config_toml, repo_root=REPO_ROOT)

    r_full = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, skip_optional=False
    )
    assert r_full.stage_count == 2
    s1, s2 = r_full.parsed_config["stages"]
    assert s1["optional"] is True
    assert s1["fallback_model"] == "standard_zams.mod"
    assert "pre_copy" not in s2


def test_convert_unconditional_pre_copy_both_modes(
    tmp_path: pathlib.Path,
) -> None:
    """Unconditional cp emits pre_copy regardless of skip_optional."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "uncond_cp"
    _write(
        cdir / "rn",
        """
        #!/usr/bin/env bash
        source "${MESA_DIR}/star/test_suite/test_suite_helpers"
        cp standard_start.mod start.mod
        do_one inlist_main final.mod
        """,
    )
    _write(
        cdir / "inlist_main",
        "&star_job\n  load_saved_model = .true.\n"
        "  load_model_filename = 'start.mod'\n/\n",
    )
    for skip_opt in (True, False):
        res = convert.convert_case(
            cdir, mesa_dir=mesa, repo_root=REPO_ROOT, skip_optional=skip_opt
        )
        assert len(res.parsed_config["stages"]) == 1
        assert res.parsed_config["stages"][0]["pre_copy"] == [
            {"src": "standard_start.mod", "dst": "start.mod"}
        ]
        convert.validate_config_toml(res.config_toml, repo_root=REPO_ROOT)


def test_convert_single_stage_logs_dir_emits_stages_array(
    tmp_path: pathlib.Path,
) -> None:
    """Single-stage rn script with logs_dir keeps it in [[stages]]."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "single_logs"
    _write(
        cdir / "rn",
        """
        #!/usr/bin/env bash
        source "${MESA_DIR}/star/test_suite/test_suite_helpers"
        do_one inlist_main final.mod LOGS_custom
        """,
    )
    _write(
        cdir / "inlist_main",
        "&star_job\n  create_pre_main_sequence_model = .true.\n/\n",
    )
    res = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, skip_optional=True
    )
    assert len(res.parsed_config["stages"]) == 1
    st0 = res.parsed_config["stages"][0]
    assert st0["logs_dir"] == "LOGS_custom"
    assert st0["output_model"] == "final.mod"
    convert.validate_config_toml(res.config_toml, repo_root=REPO_ROOT)


def test_convert_omits_untouched_default_array_slots(
    tmp_path: pathlib.Path,
) -> None:
    """Only written array slots appear in TOML, provenance, and counts."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    _write(
        mesa / "star/defaults/controls.defaults",
        """
        read_extra_controls_inlist(1) = .false.
        extra_controls_inlist_name(1) = 'undefined'
        overshoot_f(1:3) = 0.0d0
        """,
    )
    cdir = tmp_path / "arr_case"
    _write(
        cdir / "inlist",
        """
        &controls
            overshoot_f(1) = 0.005d0
            overshoot_f(2) = 0.016d0
            overshoot_f(2) = 0.020d0
        /
        """,
    )
    res = convert.convert_case(cdir, mesa_dir=mesa, repo_root=REPO_ROOT)
    ctrl = res.parsed_config["controls"]
    assert ctrl == {"overshoot_f(1)": 0.005, "overshoot_f(2)": 0.02}
    assert "overshoot_f(3)" not in ctrl

    prov = tomllib.loads(res.provenance_toml)
    entries = {e["key"]: e for e in prov["entries"]}
    assert set(entries) == {"overshoot_f(1)", "overshoot_f(2)"}
    assert [h["value"] for h in entries["overshoot_f(1)"]["history"]] == [0.005]
    assert [h["value"] for h in entries["overshoot_f(2)"]["history"]] == [
        0.016,
        0.02,
    ]
    assert res.category_counts["converted"] == 2
    assert res.category_counts["flattened_override"] == 1


def test_convert_multi_stars_no_root_duplicates_and_job_provenance(
    tmp_path: pathlib.Path,
) -> None:
    """multi_stars_job omits duplicate root star tables and tracks lines."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "twin_case"
    _write(cdir / "rn", "#!/usr/bin/env bash\ndo_one\n")
    _write(
        cdir / "inlist_multi_stars_job",
        """
        &multi_stars_job
           num_stars = 2
           inlist_names(1) = 'inlist_s1'
           inlist_names(2) = 'inlist_s2'
           stopping_age = 1.0d7
           stop_when_1st_finishes = .false.
        /
        """,
    )
    _write(
        cdir / "inlist_s1",
        "&star_job\n  create_pre_main_sequence_model = .true.\n/\n"
        "&controls\n  initial_mass = 0.5d0\n/\n",
    )
    _write(
        cdir / "inlist_s2",
        "&star_job\n  create_pre_main_sequence_model = .true.\n/\n"
        "&controls\n  initial_mass = 1.5d0\n/\n",
    )
    res = convert.convert_case(cdir, mesa_dir=mesa, repo_root=REPO_ROOT)
    cfg = res.parsed_config
    for sec in ("star_job", "controls", "eos", "kap", "colors"):
        assert sec not in cfg
    ms = cfg["multi_stars"]
    assert ms["multi_stars_job"]["num_stars"] == 2
    assert ms["multi_stars_job"]["stopping_age"] == 1.0e7
    assert ms["star1"]["controls"]["initial_mass"] == 0.5
    assert ms["star2"]["controls"]["initial_mass"] == 1.5
    assert "stopping_age = 10000000.0  # inlist_multi_stars_job:5" in (
        res.config_toml
    )
    prov = tomllib.loads(res.provenance_toml)
    job_entries = {
        e["key"]: e
        for e in prov["entries"]
        if e["namelist"] == "multi_stars_job"
    }
    assert set(job_entries) == {
        "num_stars",
        "stopping_age",
        "stop_when_1st_finishes",
    }
    assert job_entries["stopping_age"]["history"][0]["file"] == (
        "inlist_multi_stars_job"
    )
    assert job_entries["stopping_age"]["history"][0]["line"] == 5


def test_convert_runtime_generated_include_detected(
    tmp_path: pathlib.Path,
) -> None:
    """Extras-written missing include is reported; unproduced still fails."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    stock_src = (
        "module run_star_extras\ncontains\n"
        "subroutine extras_controls(id, ierr)\n"
        "  integer, intent(in) :: id\n  integer, intent(out) :: ierr\n"
        "  ierr = 0\nend subroutine extras_controls\n"
        "end module run_star_extras\n"
    )
    _write(mesa / "star/work/src/run_star_extras.f90", stock_src)
    _write(mesa / "star/test_suite/t1/src/run_star_extras.f90", stock_src)
    _write(mesa / "star/test_suite/t2/src/run_star_extras.f90", stock_src)

    cdir = tmp_path / "runtime_inc_case"
    _write(
        cdir / "rn",
        "#!/usr/bin/env bash\n"
        "do_one inlist_s1 s1.mod LOGS_1\n"
        "do_one inlist_s2 s2.mod LOGS_2\n",
    )
    _write(
        cdir / "inlist_s1",
        "&star_job\n  create_pre_main_sequence_model = .true.\n/\n",
    )
    _write(
        cdir / "inlist_s2",
        "&star_job\n"
        "  load_saved_model = .true.\n"
        "  load_model_filename = 's1.mod'\n"
        "  read_extra_star_job_inlist(1) = .true.\n"
        "  extra_star_job_inlist_name(1) = 'inlist_gen'\n"
        "/\n",
    )
    _write(
        cdir / "src/run_star_extras.f90",
        "module run_star_extras\ncontains\n"
        "subroutine extras_after_evolve(id, ierr)\n"
        "  integer, intent(in) :: id\n  integer, intent(out) :: ierr\n"
        "  integer :: u\n"
        "  open(newunit=u, file='inlist_gen')\n"
        "  close(u)\n  ierr = 0\n"
        "end subroutine extras_after_evolve\n"
        "end module run_star_extras\n",
    )
    res = convert.convert_case(cdir, mesa_dir=mesa, repo_root=REPO_ROOT)
    assert not res.resolver_errors
    rt_items = [
        i for i in res.items if i.category == "runtime_generated_include"
    ]
    assert len(rt_items) == 1
    assert rt_items[0].key == "inlist_gen"
    assert rt_items[0].source_file == "src/run_star_extras.f90"
    assert rt_items[0].source_line == 7
    assert "stage_1" in rt_items[0].detail

    # Missing include not written by extras still fails closed.
    _write(
        cdir / "inlist_s2",
        "&star_job\n"
        "  load_saved_model = .true.\n"
        "  load_model_filename = 's1.mod'\n"
        "  read_extra_star_job_inlist(1) = .true.\n"
        "  extra_star_job_inlist_name(1) = 'inlist_truly_missing'\n"
        "/\n",
    )
    with pytest.raises(
        convert.ConversionConfigError, match="inlist_truly_missing"
    ):
        convert.convert_case(cdir, mesa_dir=mesa, repo_root=REPO_ROOT)


def test_convert_status_reports_markdown_json_and_zero_unclassified(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Markdown and JSON reports classify all items into the 5 statuses."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    cdir = tmp_path / "rep_case"
    _write(cdir / "history_columns.list", "model_number\n")
    _write(
        cdir / "inlist",
        "&controls\n  initial_mass = 1.0d0\n  mesh_delta_coeff = 0.5d0\n"
        "  mesh_delta_coeff = 0.8d0\n/\n"
        "&pgstar\n  HR_win_flag = .true.\n/\n",
    )
    rep_json = tmp_path / "report.json"
    rep_md = tmp_path / "report.md"
    rc = cli.main(
        [
            "convert",
            "resolve",
            str(cdir),
            "--mesa-dir",
            str(mesa),
            "--report-json",
            str(rep_json),
            "--report-md",
            str(rep_md),
            "--markdown",
        ]
    )
    assert rc == 0
    stdout_md = capsys.readouterr().out
    assert rep_md.read_text(encoding="utf-8") == stdout_md
    assert "## Status Summary" in stdout_md
    for label in convert.REPORT_STATUS_LABELS.values():
        assert f"| `{label}` |" in stdout_md
    assert "## unclassified" not in stdout_md

    payload = json.loads(rep_json.read_text(encoding="utf-8"))
    assert payload["report_schema"] == convert.REPORT_SCHEMA_TAG
    assert payload["unclassified_count"] == 0
    assert set(payload["report_status_counts"]) == set(convert.REPORT_STATUSES)
    assert sum(payload["report_status_counts"].values()) == len(
        payload["items"]
    )
    assert payload["report_status_counts"]["na_headless"] >= 1
    assert payload["report_status_counts"]["mapped_with_note"] >= 1
    assert payload["report_status_counts"]["conflict"] >= 1
    assert payload["report_status_counts"]["exact"] >= 1
    assert convert.classify_conversion_item("bogus_category") == ""


def test_convert_fails_closed_on_unimplemented_control_with_issue_citation(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unimplemented controls fail closed and cite their tracking issue."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    _write(
        mesa / "binary/defaults/binary_controls.defaults",
        "read_extra_binary_controls_inlist(1) = .false.\n"
        "extra_binary_controls_inlist_name(1) = 'undefined'\n"
        "m1 = 1.0d0\n"
        "use_other_e2 = .false.\n",
    )
    cdir = tmp_path / "bin_unimpl"
    _write(
        cdir / "inlist",
        "&binary_job\n  evolve_both_stars = .true.\n/\n"
        "&binary_controls\n  use_other_e2 = .true.\n/\n",
    )
    with pytest.raises(convert.ConversionConfigError) as exc_info:
        convert.convert_case(
            cdir, mesa_dir=mesa, repo_root=REPO_ROOT, validate=True
        )
    msg = str(exc_info.value)
    assert "use_other_e2" in msg
    assert "#1711" in msg

    out_dir = tmp_path / "out_unimpl"
    rc = cli.main(
        [
            "convert",
            "resolve",
            str(cdir),
            "--mesa-dir",
            str(mesa),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 1
    assert "#1711" in capsys.readouterr().err
    assert not (out_dir / "spyres.toml").exists()

    rep_res = convert.convert_case(
        cdir, mesa_dir=mesa, repo_root=REPO_ROOT, validate=False
    )
    unimpl = [i for i in rep_res.items if i.category == "unimplemented"]
    assert len(unimpl) == 1
    assert unimpl[0].report_status == "unsupported"
    assert "#1711" in unimpl[0].issues
    md = convert.format_conversion_report_markdown(rep_res)
    assert "#1711" in md
    assert "## unsupported (" in md


def test_convert_custom_fortran_extras_refusal_and_stock_none(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Stock extras emit language='none'; custom Fortran triggers refusal."""
    mesa = _make_minimal_mesa_defaults(tmp_path / "mesa")
    stock_src = (
        "module run_star_extras\ncontains\n"
        "subroutine extras_controls(id, ierr)\n"
        "  integer, intent(in) :: id\n  integer, intent(out) :: ierr\n"
        "  ierr = 0\nend subroutine extras_controls\n"
        "end module run_star_extras\n"
    )
    _write(mesa / "star/work/src/run_star_extras.f90", stock_src)
    _write(mesa / "star/test_suite/t1/src/run_star_extras.f90", stock_src)
    _write(mesa / "star/test_suite/t2/src/run_star_extras.f90", stock_src)

    stock_case = tmp_path / "stock_extras_case"
    _write(stock_case / "inlist", "&controls\n  initial_mass = 1.0d0\n/\n")
    _write(stock_case / "src/run_star_extras.f90", stock_src)
    r_stock = convert.convert_case(
        stock_case, mesa_dir=mesa, repo_root=REPO_ROOT
    )
    assert r_stock.parsed_config["extras"] == {"language": "none"}
    assert not r_stock.extras_refusals
    convert.refuse_unported_fortran_extras(r_stock.parsed_config)
    stock_out = tmp_path / "stock_out"
    rc_stock = cli.main(
        [
            "convert",
            "resolve",
            str(stock_case),
            "--mesa-dir",
            str(mesa),
            "--out",
            str(stock_out),
        ]
    )
    assert rc_stock == 0
    assert capsys.readouterr().err == ""
    assert (stock_out / "spyres.toml").is_file()

    custom_case = tmp_path / "custom_extras_case"
    _write(custom_case / "inlist", "&controls\n  initial_mass = 1.0d0\n/\n")
    _write(
        custom_case / "src/run_star_extras.f90",
        "module run_star_extras\ncontains\n"
        "subroutine extras_controls(id, ierr)\n"
        "  integer, intent(in) :: id\n  integer, intent(out) :: ierr\n"
        "  ierr = 0\n  s% other_wind => my_wind\n"
        "end subroutine extras_controls\n"
        "subroutine my_wind(id, L, M, R, T, X, Y, Z, w, ierr)\n"
        "  integer, intent(in) :: id\n  integer, intent(out) :: ierr\n"
        "  real :: L, M, R, T, X, Y, Z, w\n  w = 0.0\n  ierr = 0\n"
        "end subroutine my_wind\n"
        "end module run_star_extras\n",
    )
    r_custom = convert.convert_case(
        custom_case, mesa_dir=mesa, repo_root=REPO_ROOT
    )
    ext = r_custom.parsed_config["extras"]
    assert ext["language"] == "rust"
    assert ext["status"] == "unported_fortran_stub"
    assert ext["fortran_source"] == "src/run_star_extras.f90"
    assert len(ext["fortran_sha256"]) == 64
    assert "other_wind" in ext["detected_hooks"]
    assert ext["stub_path"] == "extras/extras_skeleton.rs"
    assert len(r_custom.extras_refusals) == 1
    assert r_custom.report_status_counts["unsupported"] == 1

    with pytest.raises(convert.UnportedFortranExtrasError) as exc_info:
        convert.refuse_unported_fortran_extras(
            r_custom.parsed_config, case_label="custom_extras_case"
        )
    refusal_msg = str(exc_info.value)
    assert "src/run_star_extras.f90" in refusal_msg
    assert "other_wind" in refusal_msg
    assert "--lang rust" in refusal_msg
    assert "--lang python" in refusal_msg

    # Default CLI refuses custom Fortran extras, writes no config/sidecar/rep.
    out_dir = tmp_path / "default_refuse_out"
    rep_json = tmp_path / "default_report.json"
    rep_md = tmp_path / "default_report.md"
    rc_default = cli.main(
        [
            "convert",
            "resolve",
            str(custom_case),
            "--mesa-dir",
            str(mesa),
            "--out",
            str(out_dir),
            "--report-json",
            str(rep_json),
            "--report-md",
            str(rep_md),
        ]
    )
    assert rc_default == 1
    err_default = capsys.readouterr().err
    assert "src/run_star_extras.f90" in err_default
    assert "other_wind" in err_default
    assert (
        "spyres extras skeleton custom_extras_case --lang rust" in err_default
    )
    assert (
        "spyres extras skeleton custom_extras_case --lang python" in err_default
    )
    assert not (out_dir / "spyres.toml").exists()
    assert not (out_dir / "spyres.provenance.toml").exists()
    assert not rep_json.exists()
    assert not rep_md.exists()

    # --emit-stubs still writes stubs while default exits 1 without config.
    stub_dir = tmp_path / "gen_stubs"
    out_stub_default = tmp_path / "stub_default_out"
    rc_stub = cli.main(
        [
            "convert",
            "resolve",
            str(custom_case),
            "--mesa-dir",
            str(mesa),
            "--out",
            str(out_stub_default),
            "--emit-stubs",
            str(stub_dir),
        ]
    )
    assert rc_stub == 1
    assert "src/run_star_extras.f90" in capsys.readouterr().err
    assert (stub_dir / "extras_skeleton.rs").is_file()
    assert (stub_dir / "extras_skeleton.py").is_file()
    assert not (out_stub_default / "spyres.toml").exists()
    assert not (out_stub_default / "spyres.provenance.toml").exists()

    # --allow-unported-extras exits 0, writes stub-marked config, and warns.
    allow_out = tmp_path / "allow_out"
    allow_stubs = tmp_path / "allow_stubs"
    rc_allow = cli.main(
        [
            "convert",
            "resolve",
            str(custom_case),
            "--mesa-dir",
            str(mesa),
            "--out",
            str(allow_out),
            "--allow-unported-extras",
            "--emit-stubs",
            str(allow_stubs),
        ]
    )
    assert rc_allow == 0
    err_allow = capsys.readouterr().err
    assert err_allow.startswith("warning: ")
    assert "src/run_star_extras.f90" in err_allow
    assert "other_wind" in err_allow
    assert "spyres extras skeleton custom_extras_case --lang rust" in err_allow
    assert (
        "spyres extras skeleton custom_extras_case --lang python" in err_allow
    )
    allow_cfg = tomllib.loads(
        (allow_out / "spyres.toml").read_text(encoding="utf-8")
    )
    assert allow_cfg["extras"]["status"] == "unported_fortran_stub"
    assert (allow_out / "spyres.provenance.toml").is_file()
    assert (allow_stubs / "extras_skeleton.rs").is_file()
    assert (allow_stubs / "extras_skeleton.py").is_file()

    # --strict-extras remains a no-op alias overriding --allow-unported-extras.
    strict_out = tmp_path / "strict_out"
    rc_strict = cli.main(
        [
            "convert",
            "resolve",
            str(custom_case),
            "--mesa-dir",
            str(mesa),
            "--out",
            str(strict_out),
            "--allow-unported-extras",
            "--strict-extras",
        ]
    )
    assert rc_strict == 1
    assert "unported custom Fortran extras" in capsys.readouterr().err
    assert not (strict_out / "spyres.toml").exists()


def test_convert_manifest_106_cases_round_trip(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Convert and validate all 106 MESA 26.4.1 manifest cases."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        assert not gap_markers.require_zero_skips_enabled()
        return

    declared_type_map = convert.load_control_declared_type_map(REPO_ROOT)
    cases = list(resolver.iter_case_manifest_dirs(REPO_ROOT, mesa_dir))
    assert len(cases) == 106
    omitted_total = 0
    refusal_cases = 0
    type_unknown_total = 0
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
        assert r1.unclassified_count == 0, f"{suite}/{case}"
        assert sum(r1.report_status_counts.values()) == len(r1.items), (
            f"{suite}/{case}"
        )
        rep1 = json.loads(json.dumps(r1.to_report_dict()))
        rep2 = json.loads(json.dumps(r2.to_report_dict()))
        assert rep1 == rep2, f"{suite}/{case}"
        assert rep1["report_schema"] == convert.REPORT_SCHEMA_TAG
        assert rep1["unclassified_count"] == 0
        md1 = convert.format_conversion_report_markdown(r1)
        md2 = convert.format_conversion_report_markdown(r2)
        assert md1 == md2, f"{suite}/{case}"
        assert "## Status Summary" in md1
        assert "## unclassified" not in md1
        if r1.extras_refusals:
            refusal_cases += 1
            with pytest.raises(convert.UnportedFortranExtrasError):
                convert.refuse_unported_fortran_extras(
                    r1.parsed_config, case_label=case
                )
        else:
            convert.refuse_unported_fortran_extras(
                r1.parsed_config, case_label=case
            )
        untyped_items = [i for i in r1.items if i.category == "type_unknown"]
        assert untyped_items == [], f"{suite}/{case}: {untyped_items}"
        type_unknown_total += len(untyped_items)

        prov = tomllib.loads(r1.provenance_toml)
        assert prov["schema"] == convert.PROVENANCE_SCHEMA_TAG
        assert prov["config_sha256"] == r1.config_sha256
        omitted_total += sum(r1.omitted_pgstar_counts.values())

        if suite == "star" and case == "1M_pre_ms_to_wd":
            st3 = r1.parsed_config["stages"][2]
            assert st3["optional"] is True
            assert st3["fallback_model"] == "standard_start_he_core_flash.mod"
        if suite == "star" and case == "R_CrB_star":
            rt_items = [
                i for i in r1.items if i.category == "runtime_generated_include"
            ]
            assert len(rt_items) == 1
            assert rt_items[0].key == "inlist_nzhi"
            assert rt_items[0].source_file == "src/run_star_extras.f90"
            assert rt_items[0].source_line == 88
        if suite == "star" and case == "twin_studies":
            for sec in ("star_job", "controls", "eos", "kap", "colors"):
                assert sec not in r1.parsed_config
            assert "# inlist_multi_stars_job:" in r1.config_toml

        res = resolver.resolve_case(
            cdir,
            mesa_dir=mesa_dir,
            skip_optional=False,
            run_conflict_rules=False,
        )
        is_ms_single = (
            len(res.stages) == 1
            and bool(res.stages[0].components)
            and (cdir / "inlist_multi_stars_job").is_file()
            and r1.suite == "star"
        )
        has_single_stage_meta = (
            len(res.stages) == 1
            and not is_ms_single
            and bool(
                res.stages[0].spec.logs_dir
                or res.stages[0].spec.optional
                or res.stages[0].spec.pre_copies
            )
        )
        if len(res.stages) == 1 and not has_single_stage_meta:
            st0 = res.stages[0]
            is_ms = (
                bool(st0.components)
                and (cdir / "inlist_multi_stars_job").is_file()
                and r1.suite == "star"
            )
            if is_ms:
                for sec in ("star_job", "controls", "eos", "kap", "colors"):
                    assert sec not in r1.parsed_config, f"{suite}/{case}:{sec}"
            else:
                _, cons = convert._extract_inputs_block(
                    st0.resolved,
                    cdir,
                    include_conventional_columns=True,
                    include_restart_info=res.restart_info,
                )
                _assert_section_values_match_resolved(
                    f"{suite}/{case}",
                    st0.resolved,
                    r1.parsed_config,
                    cons,
                    declared_type_map,
                )
            for cn, cs in st0.components.items():
                pfx = convert._format_component_table_prefix(r1.suite, cn)
                grp, comp = pfx.split(".")
                _, ccons = convert._extract_inputs_block(
                    cs.resolved, cdir, include_conventional_columns=False
                )
                _assert_section_values_match_resolved(
                    f"{suite}/{case}:{pfx}",
                    cs.resolved,
                    r1.parsed_config.get(grp, {}).get(comp, {}),
                    ccons,
                    declared_type_map,
                )
        else:
            for st, st_tbl in zip(
                res.stages, r1.parsed_config.get("stages", []), strict=True
            ):
                _, cons = convert._extract_inputs_block(
                    st.resolved, cdir, include_conventional_columns=False
                )
                _assert_section_values_match_resolved(
                    f"{suite}/{case}:{st.stage_id}",
                    st.resolved,
                    st_tbl,
                    cons,
                    declared_type_map,
                )
                for cn, cs in st.components.items():
                    pfx = convert._format_component_table_prefix(r1.suite, cn)
                    grp, comp = pfx.split(".")
                    _, ccons = convert._extract_inputs_block(
                        cs.resolved, cdir, include_conventional_columns=False
                    )
                    _assert_section_values_match_resolved(
                        f"{suite}/{case}:{st.stage_id}:{pfx}",
                        cs.resolved,
                        st_tbl.get(grp, {}).get(comp, {}),
                        ccons,
                        declared_type_map,
                    )

    assert omitted_total > 0
    # Pin exact count measured across the 106 MESA 26.4.1 manifest cases.
    assert refusal_cases == 80
    assert type_unknown_total == 0

    # Verify CLI default refusal vs --allow-unported-extras on a real case.
    case_1m = mesa_dir / "star" / "test_suite" / "1M_pre_ms_to_wd"
    out_def = tmp_path / "cli_1m_default"
    assert (
        cli.main(
            [
                "convert",
                "resolve",
                str(case_1m),
                "--mesa-dir",
                str(mesa_dir),
                "--out",
                str(out_def),
            ]
        )
        == 1
    )
    err_1m = capsys.readouterr().err
    assert "src/run_star_extras.f90" in err_1m
    assert "--lang rust" in err_1m
    assert "--lang python" in err_1m
    assert not (out_def / "spyres.toml").exists()

    out_allow = tmp_path / "cli_1m_allow"
    assert (
        cli.main(
            [
                "convert",
                "resolve",
                str(case_1m),
                "--mesa-dir",
                str(mesa_dir),
                "--out",
                str(out_allow),
                "--allow-unported-extras",
            ]
        )
        == 0
    )
    assert capsys.readouterr().err.startswith("warning: ")
    assert (out_allow / "spyres.toml").is_file()
