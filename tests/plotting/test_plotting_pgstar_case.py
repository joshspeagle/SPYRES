# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for inlist-driven panel rendering (`spyres.plotting.pgstar.case`)."""

from __future__ import annotations

import pathlib
import textwrap

import matplotlib
import matplotlib.pyplot as plt
import pytest

from spyres import plotting
from spyres.plotting import _plot_support
from spyres.plotting.pgstar import case as pgstar_case
from spyres.testing.compare import history_types
from spyres.testing.harness import _reference_paths
from tests.plotting.test_plotting_inc3 import (
    _make_full_history,
    _make_full_profile,
)

matplotlib.use("Agg")


def _full_ref(suite: str, case: str) -> pathlib.Path:
    path = _reference_paths.resolve_full_reference_history_path(suite, case)
    assert path is not None, f"missing full reference for {suite}/{case}"
    return path


_INLIST = """
&pgstar
  HR_win_flag = .true.
  TRho_Profile_file_flag = .true.
  Abundance_win_flag = .false.
  Profile_Panels1_win_flag = .true.
  Profile_Panels1_xaxis_name = 'mass'
  Profile_Panels1_num_panels = 1
  Profile_Panels1_yaxis_name(1) = 'logT'
  History_Panels1_win_flag = .true.
  History_Panels1_xaxis_name = 'model_number'
  History_Panels1_num_panels = 1
  History_Panels1_yaxis_name(1) = 'no_such_column'
  Mixing_win_flag = .false.
/
"""


def history_columns(path: pathlib.Path) -> dict[str, object]:
    """Return the column mapping of a saved history file."""
    return dict(history_types.load_history_file(path).columns)


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def test_enabled_panels_lists_only_true_flags_with_output_kinds(
    tmp_path: pathlib.Path,
) -> None:
    """Disabled flags are dropped and win/file outputs are reported."""
    inlist = _write(tmp_path / "inlist_pgstar", _INLIST)
    panels = {p.name: p for p in pgstar_case.enabled_panels([inlist])}
    assert set(panels) == {
        "HR",
        "TRho_Profile",
        "Profile_Panels1",
        "History_Panels1",
    }
    assert panels["HR"].outputs == ("win",)
    assert panels["TRho_Profile"].outputs == ("file",)
    assert panels["HR"].namelist == "pgstar"


def test_enabled_panels_any_file_enabling_wins_over_other_files(
    tmp_path: pathlib.Path,
) -> None:
    """A panel is enabled when any file enables it; same-file last wins."""
    a = _write(
        tmp_path / "inlist_a",
        "&pgstar\n  HR_win_flag = .true.\n  HR_win_flag = .false.\n/\n",
    )
    b = _write(tmp_path / "inlist_b", "&pgstar\n  Kipp_win_flag = .true.\n/\n")
    c = _write(tmp_path / "inlist_c", "&pgstar\n  Kipp_win_flag = .false.\n/\n")
    names = [p.name for p in pgstar_case.enabled_panels([a, b, c])]
    assert names == ["Kipp"]


def test_render_draws_available_panels_and_notes_missing_column(
    tmp_path: pathlib.Path,
) -> None:
    """Rendered panels are saved; a missing column is explicit, not silent."""
    plt.close("all")
    inlist = _write(tmp_path / "inlist_pgstar", _INLIST)
    hist = _make_full_history(tmp_path / "history.data")
    prof = _make_full_profile(tmp_path / "profile1.data")
    results = pgstar_case.render_case_panels(
        [inlist],
        history_path=hist,
        profile_path=prof,
        out_dir=tmp_path / "png",
    )
    by_name = {r.panel.name: r for r in results}
    assert by_name["HR"].status == "rendered"
    assert by_name["TRho_Profile"].status == "rendered"
    assert by_name["Profile_Panels1"].status == "rendered"
    missing = by_name["History_Panels1"]
    assert missing.status == "unavailable"
    assert "no_such_column" in missing.reason
    for res in results:
        assert res.path is not None and res.path.stat().st_size > 0
        assert res.figure is not None
    plt.close("all")


def test_render_without_profile_reports_profile_panels_unavailable(
    tmp_path: pathlib.Path,
) -> None:
    """With no profile file, profile panels say so instead of vanishing."""
    plt.close("all")
    inlist = _write(tmp_path / "inlist_pgstar", _INLIST)
    hist = _make_full_history(tmp_path / "history.data")
    results = pgstar_case.render_case_panels([inlist], history_path=hist)
    by_name = {r.panel.name: r for r in results}
    assert by_name["TRho_Profile"].status == "unavailable"
    assert "profile_path" in by_name["TRho_Profile"].reason
    assert by_name["HR"].status == "rendered"
    plt.close("all")


def test_render_strict_raises_on_unavailable_panel(
    tmp_path: pathlib.Path,
) -> None:
    """Strict mode turns an unavailable panel into an error."""
    plt.close("all")
    inlist = _write(tmp_path / "inlist_pgstar", _INLIST)
    hist = _make_full_history(tmp_path / "history.data")
    with pytest.raises(pgstar_case.PanelUnavailableError, match="profile_path"):
        pgstar_case.render_case_panels([inlist], history_path=hist, strict=True)
    plt.close("all")


def test_unknown_panel_family_is_reported_unsupported(
    tmp_path: pathlib.Path,
) -> None:
    """A flag with no builder is listed as unsupported, never dropped."""
    plt.close("all")
    inlist = _write(
        tmp_path / "inlist_pgstar",
        "&pgstar\n  Frobnicator_win_flag = .true.\n/\n",
    )
    hist = _make_full_history(tmp_path / "history.data")
    (res,) = pgstar_case.render_case_panels([inlist], history_path=hist)
    assert res.status == "unsupported"
    assert res.figure is not None
    plt.close("all")


def test_grid_degrades_cell_by_cell_with_notes(tmp_path: pathlib.Path) -> None:
    """A Grid with one drawable and one profile cell is `partial`."""
    plt.close("all")
    inlist = _write(
        tmp_path / "inlist_pgstar",
        """
        &pgstar
          Grid1_win_flag = .true.
          Grid1_num_cols = 2
          Grid1_num_rows = 1
          Grid1_num_plots = 2
          Grid1_plot_name(1) = 'HR'
          Grid1_plot_row(1) = 1
          Grid1_plot_col(1) = 1
          Grid1_plot_name(2) = 'TRho_Profile'
          Grid1_plot_row(2) = 1
          Grid1_plot_col(2) = 2
        /
        """,
    )
    hist = _make_full_history(tmp_path / "history.data")
    (res,) = pgstar_case.render_case_panels([inlist], history_path=hist)
    assert res.status == "partial"
    assert "TRho_Profile" in res.reason
    assert res.figure is not None
    assert len(res.figure.axes) == 2
    plt.close("all")


def test_real_mesa_history_renders_grid_cells_and_flags_missing_profiles(
    tmp_path: pathlib.Path,
) -> None:
    """A committed real MESA history draws HR; profile cells are noted."""
    plt.close("all")
    inlist = _write(
        tmp_path / "inlist_pgstar",
        """
        &pgstar
          Grid1_win_flag = .true.
          Grid1_num_cols = 3
          Grid1_num_rows = 1
          Grid1_num_plots = 3
          Grid1_plot_name(1) = 'HR'
          Grid1_plot_col(1) = 1
          Grid1_plot_name(2) = 'TRho'
          Grid1_plot_col(2) = 2
          Grid1_plot_name(3) = 'Profile_Panels1'
          Grid1_plot_col(3) = 3
        /
        """,
    )
    results = pgstar_case.render_case_panels(
        [inlist],
        history_path=_full_ref("star", "1.3M_ms_high_Z"),
        out_dir=tmp_path,
    )
    (grid,) = results
    assert grid.status == "partial"
    assert "Profile_Panels1" in grid.reason
    assert "TRho" not in grid.reason
    assert grid.path is not None and grid.path.stat().st_size > 0
    plt.close("all")


def test_text_summary_and_history_panels_resolve_columns_identically(
    tmp_path: pathlib.Path,
) -> None:
    """`log_cntr_Rho` resolves to `log_center_Rho` in both builders.

    The history holds only `log_center_Rho`. MESA computes both spellings
    from one quantity, so Text_Summary and History_Panels must agree.
    """
    plt.close("all")
    hist = _make_full_history(tmp_path / "history.data")
    assert "log_cntr_Rho" not in history_columns(hist)
    inlist = _write(
        tmp_path / "inlist_pgstar",
        """
        &pgstar
          Text_Summary1_win_flag = .true.
          Text_Summary1_num_rows = 1
          Text_Summary1_num_cols = 1
          Text_Summary1_name(1,1) = 'log_cntr_Rho'
          History_Panels1_win_flag = .true.
          History_Panels1_xaxis_name = 'model_number'
          History_Panels1_num_panels = 1
          History_Panels1_yaxis_name(1) = 'log_L'
          History_Panels1_other_yaxis_name(1) = 'log_cntr_Rho'
        /
        """,
    )
    results = pgstar_case.render_case_panels([inlist], history_path=hist)
    assert {r.panel.name: r.status for r in results} == {
        "Text_Summary1": "rendered",
        "History_Panels1": "rendered",
    }
    plt.close("all")


def test_absent_column_is_missing_in_text_summary_and_history_panels(
    tmp_path: pathlib.Path,
) -> None:
    """A column the history lacks gives no value and an explicit error."""
    plt.close("all")
    hist = _make_full_history(tmp_path / "history.data")
    assert (
        _plot_support.resolve_history_column(
            history_columns(hist), "no_such_column"
        )
        is None
    )
    fig, _ = plotting.plot_text_summary(
        hist, layout=[["model_number"], ["no_such_column"]]
    )
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert "no_such_column" in texts
    assert texts[texts.index("no_such_column") + 1] == "n/a"
    with pytest.raises(KeyError, match="no_such_column"):
        plotting.plot_history_panels(hist, [("log_L", "no_such_column")])
    plt.close("all")


def test_grid_namelist_and_panel_specs_parse_all_reader_keys(
    tmp_path: pathlib.Path,
) -> None:
    """Every namelist reader key in ``spyres.plotting`` parses accurately."""
    from spyres.plotting.pgstar import _grid_namelist, cmd, text

    inl_pg = _write(
        tmp_path / "inlist_pgstar_all",
        """
        &pgstar
          Grid2_num_rows = 3
          Grid2_num_cols = 2
          Grid2_num_plots = 1
          Grid2_title = 'Grid Two'
          Grid2_plot_name(1) = 'HR'
          Grid2_plot_row(1) = 1
          Grid2_plot_col(1) = 1
          Grid2_plot_rowspan(1) = 2
          Grid2_plot_colspan(1) = 2
          Profile_Panels2_xaxis_name = 'logQ'
          Profile_Panels2_num_panels = 2
          Profile_Panels2_yaxis_name(1) = 'logT'
          Profile_Panels2_other_yaxis_name(1) = 'entropy'
          Profile_Panels2_yaxis_name(2) = 'logRho'
          History_Panels2_xaxis_name = 'star_age'
          History_Panels2_num_panels = 1
          History_Panels2_yaxis_name(1) = 'log_L'
          History_Panels2_other_yaxis_name(1) = 'log_Teff'
          History_Track2_xname = 'log_star_age'
          History_Track2_yname = 'log_R'
          History_Track2_reverse_xaxis = .false.
          History_Track2_reverse_yaxis = .true.
          Color_magnitude2_xaxis1_name = 'abs_mag_B'
          Color_magnitude2_xaxis2_name = 'abs_mag_V'
          Color_magnitude2_xaxis_reversed = .true.
          Color_magnitude2_title = 'CMD Two'
          Color_magnitude2_num_panels = 1
          Color_magnitude2_yaxis1_name(1) = 'abs_mag_V'
          Color_magnitude2_yaxis2_name(1) = 'abs_mag_R'
          Color_magnitude2_other_yaxis1_name(1) = 'abs_mag_I'
          Color_magnitude2_other_yaxis2_name(1) = 'abs_mag_K'
          Color_magnitude2_yaxis_reversed(1) = .true.
          Color_magnitude2_other_yaxis_reversed(1) = .true.
        /
        """,
    )
    n_r, n_c, g_title, cells = _grid_namelist.parse_grid_namelist(
        inl_pg, grid_index=2, namelist_name="pgstar"
    )
    assert (n_r, n_c, g_title) == (3, 2, "Grid Two")
    assert cells == [("HR", 0, 0, 2, 2)]

    px, prows = _grid_namelist._parse_stacked_panel_spec(
        inl_pg, "profile_panels2_", is_binary=False
    )
    assert px == "logQ"
    assert prows == [("logT", "entropy"), ("logRho", None)]

    hx, hrows = _grid_namelist._parse_stacked_panel_spec(
        inl_pg, "history_panels2_", is_binary=False
    )
    assert hx == "star_age"
    assert hrows == [("log_L", "log_Teff")]

    assert _grid_namelist._parse_history_track_spec(
        inl_pg, 2, is_binary=False
    ) == ("log_star_age", "log_R", False, True)

    cspec = cmd.parse_inlist_cmd_spec(inl_pg, panel_index=2)
    assert cspec.xaxis1 == "abs_mag_B"
    assert cspec.xaxis2 == "abs_mag_V"
    assert cspec.xaxis_reversed is True
    assert cspec.title == "CMD Two"
    assert cspec.panels == (
        ("abs_mag_V", "abs_mag_R", "abs_mag_I", "abs_mag_K", True, True),
    )

    inl_pb = _write(
        tmp_path / "inlist_pgbinary_all",
        """
        &pgbinary
          Star1_plot_name = 'HR'
          Star2_plot_name = 'TRho'
          Grid2_num_rows = 2
          Grid2_num_cols = 2
          Grid2_num_plots = 2
          Grid2_title = 'Bin Grid'
          Grid2_plot_name(1) = 'Star1'
          Grid2_plot_row(1) = 1
          Grid2_plot_col(1) = 1
          Grid2_plot_rowspan(1) = 2
          Grid2_plot_colspan(1) = 1
          Grid2_plot_name(2) = 'Star2'
          Grid2_plot_row(2) = 1
          Grid2_plot_col(2) = 2
          History_Panels2_xaxis_name = 'age'
          History_Panels2_num_panels = 1
          History_Panels2_yaxis_name(1) = 'period_days'
          History_Panels2_other_yaxis_name(1) = 'lg_mtransfer_rate'
          History_Track2_xname = 'age'
          History_Track2_yname = 'period_days'
          History_Track2_reverse_xaxis = .false.
          History_Track2_reverse_yaxis = .true.
          Text_Summary2_num_rows = 1
          Text_Summary2_num_cols = 2
          Text_Summary2_title = 'Bin Text'
          Text_Summary2_name(1,1) = 'period_days'
          Text_Summary2_name(1,2) = 'mass_ratio'
        /
        """,
    )
    bn_r, bn_c, bg_title, bcells = _grid_namelist.parse_grid_namelist(
        inl_pb, grid_index=2, namelist_name="pgbinary"
    )
    assert (bn_r, bn_c, bg_title) == (2, 2, "Bin Grid")
    assert bcells == [("Star1:HR", 0, 0, 2, 1), ("Star2:TRho", 0, 1, 1, 1)]

    bhx, bhrows = _grid_namelist._parse_stacked_panel_spec(
        inl_pb, "history_panels2_", is_binary=True
    )
    assert bhx == "age"
    assert bhrows == [("period_days", "lg_mtransfer_rate")]

    assert _grid_namelist._parse_history_track_spec(
        inl_pb, 2, is_binary=True
    ) == ("age", "period_days", False, True)

    tspec = text.parse_inlist_text_summary_spec(
        inl_pb, summary_index=2, namelist_name="pgbinary"
    )
    assert (tspec.num_rows, tspec.num_cols, tspec.title) == (1, 2, "Bin Text")
    assert tspec.layout == (("period_days", "mass_ratio"),)
