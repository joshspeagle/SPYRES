# SPDX-License-Identifier: GPL-3.0-or-later
"""Internal namelist parsers and cell helpers for ``pgstar_grid`` (`#173`)."""

from __future__ import annotations

import pathlib
import re
from collections.abc import Sequence

import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import matplotlib.gridspec as mpl_gridspec

from spyres.plotting import _plot_support

_NUMBERED_PANEL_RE = re.compile(r"^([a-z_]+)([1-9])$")

# Upstream MESA 26.4.1 default Grid<N> layouts:
# star/defaults/pgstar.defaults:6797-6852 (Grid1), 6907-6974 (Grid2),
# 7031-7073 (Grid3), 7123-7204 (Grid4);
# binary/defaults/pgbinary.defaults:2267-2283 (Grid1), 2338-2354 (Grid2),
# 2463-2479 (Grid4).
_DEFAULT_GRID_LAYOUTS: dict[
    tuple[str, int], tuple[int, int, tuple[tuple[str, int, int, int, int], ...]]
] = {
    ("pgstar", 1): (
        8,
        2,
        (
            ("TRho_Profile", 0, 0, 4, 2),
            ("HR", 4, 0, 2, 1),
            ("TRho", 4, 1, 2, 1),
            ("Text_Summary1", 6, 0, 2, 2),
        ),
    ),
    ("pgstar", 2): (
        8,
        4,
        (
            ("TRho_Profile", 0, 0, 4, 2),
            ("HR", 4, 0, 2, 1),
            ("TRho", 4, 1, 2, 1),
            ("Text_Summary1", 6, 0, 2, 4),
            ("Abundance", 0, 2, 6, 2),
        ),
    ),
    ("pgstar", 3): (
        7,
        1,
        (
            ("TRho_Profile", 0, 0, 3, 1),
            ("Summary_Profile", 3, 0, 2, 1),
            ("Kipp", 5, 0, 2, 1),
        ),
    ),
    ("pgstar", 4): (
        9,
        10,
        (
            ("TRho_Profile", 0, 0, 3, 5),
            ("Summary_Profile", 0, 5, 3, 5),
            ("HR", 3, 0, 2, 2),
            ("TRho", 5, 0, 2, 2),
            ("Kipp", 3, 2, 4, 7),
            ("Text_Summary1", 7, 0, 2, 10),
        ),
    ),
    ("pgbinary", 1): (
        8,
        2,
        (("Text_Summary1", 6, 0, 2, 2),),
    ),
    ("pgbinary", 2): (
        8,
        4,
        (("Text_Summary1", 6, 0, 2, 4),),
    ),
    ("pgbinary", 4): (
        9,
        10,
        (("Text_Summary1", 7, 0, 2, 10),),
    ),
}

# Upstream MESA 26.4.1 Profile_Panels1 & History_Panels1 defaults:
# star/defaults/pgstar.defaults:2848-2852, 4476-4525;
# binary/defaults/pgbinary.defaults:1198-1202.
_DEFAULT_PROFILE_PANELS: tuple[tuple[str, str | None], ...] = (
    ("logT", "entropy"),
    ("logRho", "logP"),
)
_DEFAULT_STAR_HISTORY_PANELS: tuple[tuple[str, str | None], ...] = (
    ("log_center_T", "log_center_Rho"),
    ("log_L", "log_Teff"),
    ("star_mass", "log_abs_mdot"),
)
_DEFAULT_BINARY_HISTORY_PANELS: tuple[tuple[str, str | None], ...] = (
    ("lg_mtransfer_rate", None),
)


def parse_grid_namelist(
    inlist_path: pathlib.Path | str,
    *,
    grid_index: int,
    namelist_name: str | None,
) -> tuple[int, int, str, list[tuple[str, int, int, int, int]]]:
    """Extract ``(num_rows, num_cols, title, cells)`` from ``inlist_path``."""
    blocks = _plot_support.load_plotting_namelist_blocks(
        inlist_path, namelist_name=namelist_name
    )
    prefix = f"grid{grid_index}_"
    num_rows = num_cols = num_plots = 0
    title = ""
    names: dict[int, str] = {}
    rows: dict[int, int] = {}
    cols: dict[int, int] = {}
    rspan: dict[int, int] = {}
    cspan: dict[int, int] = {}
    star_sub: dict[str, str] = {}
    matched_group = ""
    saw_grid_key = False

    for blk in blocks:
        bname = blk.name.lower()
        if namelist_name is not None and bname != namelist_name.lower():
            continue
        if bname not in ("pgstar", "pgbinary"):
            continue
        matched_group = bname
        for asg in blk.assignments:
            k_low = asg.name.lower()
            if k_low in ("star1_plot_name", "star2_plot_name"):
                star_sub[k_low[:5]] = str(asg.value).strip()
            if not k_low.startswith(prefix):
                continue
            saw_grid_key = True
            tail = k_low[len(prefix) :]
            sub_i = (
                int(asg.subscript)
                if asg.subscript is not None and asg.subscript.isdigit()
                else None
            )
            if tail == "num_rows":
                num_rows = int(asg.value)
            elif tail == "num_cols":
                num_cols = int(asg.value)
            elif tail == "num_plots":
                num_plots = int(asg.value)
            elif tail == "title":
                title = str(asg.value)
            elif tail == "plot_name" and sub_i is not None:
                names[sub_i] = str(asg.value).strip()
            elif tail == "plot_row" and sub_i is not None:
                rows[sub_i] = int(asg.value)
            elif tail == "plot_col" and sub_i is not None:
                cols[sub_i] = int(asg.value)
            elif tail == "plot_rowspan" and sub_i is not None:
                rspan[sub_i] = int(asg.value)
            elif tail == "plot_colspan" and sub_i is not None:
                cspan[sub_i] = int(asg.value)

    max_slot = max(num_plots, max(names, default=0))
    cells: list[tuple[str, int, int, int, int]] = []
    for slot in range(1, max_slot + 1):
        pname = names.get(slot, "").strip()
        if not pname:
            continue
        p_low = pname.lower()
        if star_sub.get(p_low):
            pname = f"{pname}:{star_sub[p_low]}"
        cells.append(
            (
                pname,
                max(rows.get(slot, 1) - 1, 0),
                max(cols.get(slot, 1) - 1, 0),
                max(rspan.get(slot, 1), 1),
                max(cspan.get(slot, 1), 1),
            )
        )

    if not cells and saw_grid_key:
        eff_grp = (namelist_name or matched_group or "pgstar").lower()
        default_spec = _DEFAULT_GRID_LAYOUTS.get((eff_grp, grid_index))
        if default_spec is not None:
            d_rows, d_cols, d_cells = default_spec
            num_rows = num_rows if num_rows > 0 else d_rows
            num_cols = num_cols if num_cols > 0 else d_cols
            cells = list(d_cells)

    if not cells or num_rows <= 0 or num_cols <= 0:
        raise ValueError(
            f"Grid{grid_index} specification incomplete in {inlist_path}"
        )
    return num_rows, num_cols, title, cells


def _parse_stacked_panel_spec(
    inlist_path: pathlib.Path | str | None,
    prefix: str,
    *,
    is_binary: bool,
) -> tuple[str | None, list[tuple[str, str | None]]]:
    """Parse ``Profile_Panels<N>`` or ``History_Panels<N>`` rows from inlist."""
    if inlist_path is None:
        return None, []
    target_nl = "pgbinary" if is_binary else "pgstar"
    blocks = _plot_support.load_plotting_namelist_blocks(
        inlist_path, namelist_name=target_nl
    )
    xaxis_name: str | None = None
    num_panels = 0
    y_left: dict[int, str] = {}
    y_right: dict[int, str] = {}
    for blk in blocks:
        if blk.name.lower() != target_nl:
            continue
        for asg in blk.assignments:
            k_low = asg.name.lower()
            if not k_low.startswith(prefix):
                continue
            tail = k_low[len(prefix) :]
            sub_i = (
                int(asg.subscript)
                if asg.subscript is not None and asg.subscript.isdigit()
                else None
            )
            if tail == "xaxis_name":
                val = str(asg.value).strip()
                if val:
                    xaxis_name = val
            elif tail == "num_panels":
                num_panels = int(asg.value)
            elif tail == "yaxis_name" and sub_i is not None:
                y_left[sub_i] = str(asg.value).strip()
            elif tail == "other_yaxis_name" and sub_i is not None:
                y_right[sub_i] = str(asg.value).strip()

    n_slots = num_panels if num_panels > 0 else max(y_left, default=0)
    rows: list[tuple[str, str | None]] = []
    for idx in range(1, n_slots + 1):
        left = y_left.get(idx, "").strip()
        if not left:
            continue
        right = y_right.get(idx, "").strip() or None
        rows.append((left, right))
    return xaxis_name, rows


def _parse_history_track_spec(
    inlist_path: pathlib.Path | str | None,
    track_index: int,
    *,
    is_binary: bool,
) -> tuple[str, str, bool, bool]:
    """Parse ``History_Track<N>_*`` x/y names and reversals from inlist."""
    x_col, y_col = "log_center_T", "log_L"
    rev_x, rev_y = True, False
    if inlist_path is None:
        return x_col, y_col, rev_x, rev_y
    target_nl = "pgbinary" if is_binary else "pgstar"
    blocks = _plot_support.load_plotting_namelist_blocks(
        inlist_path, namelist_name=target_nl
    )
    prefix = f"history_track{track_index}_"
    for blk in blocks:
        if blk.name.lower() != target_nl:
            continue
        for asg in blk.assignments:
            k_low = asg.name.lower()
            if not k_low.startswith(prefix):
                continue
            tail = k_low[len(prefix) :]
            if tail == "xname" and str(asg.value).strip():
                x_col = str(asg.value).strip()
            elif tail == "yname" and str(asg.value).strip():
                y_col = str(asg.value).strip()
            elif tail == "reverse_xaxis":
                rev_x = bool(asg.value)
            elif tail == "reverse_yaxis":
                rev_y = bool(asg.value)
    return x_col, y_col, rev_x, rev_y


def _split_cell_subgrid(
    ax: mpl_axes.Axes, n_rows: int, n_cols: int = 1
) -> tuple[mpl_figure.Figure, mpl_gridspec.GridSpecFromSubplotSpec]:
    """Replace placeholder ``ax`` with a nested ``GridSpecFromSubplotSpec``."""
    fig = ax.get_figure()
    if not isinstance(fig, mpl_figure.Figure):
        raise TypeError("grid cell axes must belong to a Figure")
    ss = ax.get_subplotspec()
    if ss is None:
        raise ValueError("grid cell axes has no SubplotSpec to subdivide")
    sub_gs = mpl_gridspec.GridSpecFromSubplotSpec(
        n_rows, n_cols, subplot_spec=ss
    )
    fig.delaxes(ax)
    return fig, sub_gs


def _filter_available_pairs(
    pairs: Sequence[tuple[str, str | None]], available: set[str]
) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    for left, right in pairs:
        if left not in available:
            continue
        eff_right = (
            right if (right is not None and right in available) else None
        )
        out.append((left, eff_right))
    return out


def _render_point_mass_star_cell(
    ax: mpl_axes.Axes, star_no: int, mass_msun: float
) -> list[mpl_axes.Axes]:
    """Render upstream point-mass banner (`pgbinary_star.f90:199-220`)."""
    ax.set_axis_off()
    ax.text(
        0.5,
        0.5,
        (
            f"Star {star_no} not simulated\n"
            f"point mass of {mass_msun:.2f} $M_\\odot$"
        ),
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=8.2,
    )
    ax.set_title(f"Star {star_no}: Point Mass", fontsize=8.8)
    return [ax]
