# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the V2-E1 CI map and convert gate (#1836)."""

from __future__ import annotations

import json
import pathlib

import pytest

from spyres import cli
from spyres.migrate import convert
from spyres.testing.harness import gap_markers

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip("\n"), encoding="utf-8")
    return path


def _make_minimal_mesa_case(
    tmp_path: pathlib.Path,
    *,
    suite: str = "star",
    case: str = "synth_case",
    inlist_body: str = "&controls\n  initial_mass = 1.0d0\n/\n",
    extras_body: str | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    mesa = tmp_path / "mesa"
    _write(
        mesa / "star/defaults/star_job.defaults",
        """
        read_extra_star_job_inlist(1) = .false.
        extra_star_job_inlist_name(1) = 'undefined'
        """,
    )
    _write(
        mesa / "star/defaults/controls.defaults",
        """
        read_extra_controls_inlist(1) = .false.
        extra_controls_inlist_name(1) = 'undefined'
        initial_mass = 1.0d0
        """,
    )
    _write(
        mesa / "eos/defaults/eos.defaults",
        "read_extra_eos_inlist(1) = .false.\n"
        "extra_eos_inlist_name(1) = 'undefined'\n",
    )
    _write(
        mesa / "kap/defaults/kap.defaults",
        "read_extra_kap_inlist(1) = .false.\n"
        "extra_kap_inlist_name(1) = 'undefined'\n",
    )
    _write(
        mesa / "colors/defaults/colors.defaults",
        "read_extra_colors_inlist(1) = .false.\n"
        "extra_colors_inlist_name(1) = 'undefined'\n",
    )
    _write(
        mesa / "star/defaults/pgstar.defaults",
        "read_extra_pgstar_inlist(1) = .false.\n"
        "extra_pgstar_inlist_name(1) = 'undefined'\n",
    )
    stock = (
        "module run_star_extras\ncontains\n"
        "subroutine extras_controls(id, ierr)\n"
        "  integer, intent(in) :: id\n  integer, intent(out) :: ierr\n"
        "  ierr = 0\nend subroutine extras_controls\n"
        "end module run_star_extras\n"
    )
    _write(mesa / "star/work/src/run_star_extras.f90", stock)
    _write(mesa / "star/test_suite/tmpl_a/src/run_star_extras.f90", stock)
    _write(mesa / "star/test_suite/tmpl_b/src/run_star_extras.f90", stock)

    cdir = mesa / suite / "test_suite" / case
    _write(cdir / "inlist", inlist_body)
    if extras_body is not None:
        _write(cdir / "src/run_star_extras.f90", extras_body)

    manifest = tmp_path / "case_manifest.toml"
    _write(
        manifest,
        f'[[cases]]\nsuite = "{suite}"\ncase = "{case}"\n',
    )
    return mesa, manifest


def test_spyres_map_check_fails_closed_on_broken_fragments(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Broken map fragments fail exit 1 on missing field, dup, or bad sym."""
    fake_repo = tmp_path / "repo"
    (fake_repo / "crates/spyres-star/src").mkdir(parents=True)
    _write(
        fake_repo / "crates/spyres-star/src/lib.rs",
        "pub struct RealStruct { pub x: f64 }\n",
    )

    # Missing required field.
    m_missing = tmp_path / "map_missing"
    _write(
        m_missing / "controls.toml",
        """
        schema_version = 1
        [[rows]]
        kind = "control"
        namelist = "controls"
        mesa_name = "initial_mass"
        """,
    )
    rc1 = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(m_missing),
            "--repo-root",
            str(fake_repo),
            "--no-routines",
        ]
    )
    assert rc1 == 1
    assert "ERROR:" in capsys.readouterr().err

    # Duplicate identity key.
    row_ok = """
        [[rows]]
        kind = "control"
        namelist = "controls"
        mesa_name = "initial_mass"
        mesa_source = "star/defaults/controls.defaults:1"
        rust_target = "crates/spyres-star/src/lib.rs::RealStruct"
        python_name = "controls.initial_mass"
        status = "ported"
        transform = "identity"
        evidence = "oracle:test_oracle"
        issues = []
    """
    m_dup = tmp_path / "map_dup"
    _write(m_dup / "controls.toml", f"schema_version = 1\n{row_ok}{row_ok}")
    rc2 = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(m_dup),
            "--repo-root",
            str(fake_repo),
            "--no-routines",
        ]
    )
    assert rc2 == 1
    assert "duplicate" in capsys.readouterr().err.lower()

    # Unresolved rust_target symbol.
    m_bad_sym = tmp_path / "map_bad_sym"
    _write(
        m_bad_sym / "controls.toml",
        "schema_version = 1\n" + row_ok.replace("RealStruct", "NoSuchSymbol"),
    )
    rc3 = cli.main(
        [
            "map",
            "check",
            "--map-dir",
            str(m_bad_sym),
            "--repo-root",
            str(fake_repo),
            "--no-routines",
        ]
    )
    assert rc3 == 1
    assert "NoSuchSymbol" in capsys.readouterr().err


def test_convert_check_cases_mutual_exclusion_and_unknown_case(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI rejects missing/both targets and unknown case names."""
    mesa, manifest = _make_minimal_mesa_case(tmp_path)

    with pytest.raises(SystemExit) as exc_missing:
        cli.main(["convert"])
    assert exc_missing.value.code == 1
    assert "either mesa_work_dir or --check-cases" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_both:
        cli.main(
            [
                "convert",
                str(mesa / "star/test_suite/synth_case"),
                "--check-cases",
                "all",
            ]
        )
    assert exc_both.value.code == 1
    assert "mutually exclusive" in capsys.readouterr().err

    rc_unk = cli.main(
        [
            "convert",
            "--check-cases",
            "star/no_such_case",
            "--manifest",
            str(manifest),
            "--mesa-dir",
            str(mesa),
        ]
    )
    assert rc_unk == 1
    assert "unknown case" in capsys.readouterr().err


def test_convert_check_cases_fails_closed_on_gap_refusal_and_type_unknown(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed on unclassified items, wrong refusal count, type_unknown."""
    mesa, manifest = _make_minimal_mesa_case(
        tmp_path,
        extras_body=(
            "module run_star_extras\ncontains\n"
            "subroutine extras_controls(id, ierr)\n"
            "  integer, intent(in) :: id\n  integer, intent(out) :: ierr\n"
            "  ierr = 0\n  s% other_wind => my_wind\n"
            "end subroutine extras_controls\n"
            "subroutine my_wind(id, ierr)\n"
            "  integer, intent(in) :: id\n  integer, intent(out) :: ierr\n"
            "  ierr = 0\nend subroutine my_wind\n"
            "end module run_star_extras\n"
        ),
    )

    # Unexpected default refusal count fails closed.
    rep_bad_cnt = convert.check_manifest_cases(
        "all",
        mesa_dir=mesa,
        manifest_path=manifest,
        expected_default_refusals=0,
        repo_root=REPO_ROOT,
    )
    assert not rep_bad_cnt.ok
    assert rep_bad_cnt.default_refusals == 1
    assert any("!= expected 0" in e for e in rep_bad_cnt.errors)

    # Matching default refusal count passes with populated refusal metadata.
    rep_ok = convert.check_manifest_cases(
        "all",
        mesa_dir=mesa,
        manifest_path=manifest,
        expected_default_refusals=1,
        repo_root=REPO_ROOT,
    )
    assert rep_ok.ok, rep_ok.errors
    assert rep_ok.effective_refusals == 1

    # allow_unported_extras waives refusals to effective_refusals == 0.
    rep_allow = convert.check_manifest_cases(
        "all",
        mesa_dir=mesa,
        manifest_path=manifest,
        allow_unported_extras=True,
        repo_root=REPO_ROOT,
    )
    assert rep_allow.ok, rep_allow.errors
    assert rep_allow.default_refusals == 1
    assert rep_allow.effective_refusals == 0

    # Synthetic type_unknown item fails closed.
    orig_convert = convert.convert_case

    def _inject_type_unknown(*args: object, **kwargs: object) -> object:
        base = orig_convert(*args, **kwargs)  # type: ignore[arg-type]
        extra = convert.ConversionItem(
            category="type_unknown",
            stage="stage_1",
            namelist="controls",
            key="initial_mass",
            source_file="inlist",
            source_line=2,
            detail="type unknown (#2024)",
            report_status="exact",
        )
        return type(base)(
            **{
                **{
                    f.name: getattr(base, f.name)
                    for f in base.__dataclass_fields__.values()
                },
                "items": (*base.items, extra),
            }
        )

    monkeypatch.setattr(convert, "convert_case", _inject_type_unknown)
    rep_tu = convert.check_manifest_cases(
        "all",
        mesa_dir=mesa,
        manifest_path=manifest,
        allow_unported_extras=True,
        repo_root=REPO_ROOT,
    )
    assert not rep_tu.ok
    assert rep_tu.type_unknown_total == 1
    assert any("type_unknown" in e for e in rep_tu.errors)

    # Synthetic unclassified item fails closed.
    def _inject_unclassified(*args: object, **kwargs: object) -> object:
        base = orig_convert(*args, **kwargs)  # type: ignore[arg-type]
        return type(base)(
            **{
                **{
                    f.name: getattr(base, f.name)
                    for f in base.__dataclass_fields__.values()
                },
                "unclassified_count": 2,
            }
        )

    monkeypatch.setattr(convert, "convert_case", _inject_unclassified)
    rep_unc = convert.check_manifest_cases(
        "all",
        mesa_dir=mesa,
        manifest_path=manifest,
        allow_unported_extras=True,
        repo_root=REPO_ROOT,
    )
    assert not rep_unc.ok
    assert rep_unc.unclassified_total == 2
    assert any("unclassified" in e for e in rep_unc.errors)


def test_convert_check_cases_live_106_default_and_allow_unported(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Live 106-case sweep passes with 80 default and 0 waived refusals."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        assert not gap_markers.require_zero_skips_enabled()
        return

    rc_def = cli.main(
        [
            "convert",
            "--check-cases",
            "all",
            "--mesa-dir",
            str(mesa_dir),
            "--repo-root",
            str(REPO_ROOT),
            "--json",
        ]
    )
    assert rc_def == 0, capsys.readouterr().err
    data_def = json.loads(capsys.readouterr().out)
    assert data_def["ok"] is True
    assert data_def["cases_checked"] == 106
    assert data_def["default_refusals"] == 80
    assert data_def["effective_refusals"] == 80
    assert data_def["unclassified_total"] == 0
    assert data_def["type_unknown_total"] == 0

    rc_allow = cli.main(
        [
            "convert",
            "--check-cases",
            "all",
            "--allow-unported-extras",
            "--mesa-dir",
            str(mesa_dir),
            "--repo-root",
            str(REPO_ROOT),
            "--json",
        ]
    )
    assert rc_allow == 0, capsys.readouterr().err
    data_allow = json.loads(capsys.readouterr().out)
    assert data_allow["ok"] is True
    assert data_allow["cases_checked"] == 106
    assert data_allow["default_refusals"] == 80
    assert data_allow["effective_refusals"] == 0
    assert data_allow["unclassified_total"] == 0
    assert data_allow["type_unknown_total"] == 0
