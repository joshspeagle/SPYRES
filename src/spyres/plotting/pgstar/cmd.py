# SPDX-License-Identifier: GPL-3.0-or-later
r"""Upstream ``pgstar`` photometric ``Color_magnitude<N>`` diagram builders.

Ports ``do_Color_Magnitude_plot``
(`star/private/pgstar_color_magnitude.f90:589-923`) strictly from saved MESA
``history.data`` files (`#173`).
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Sequence
from typing import Any

import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import matplotlib.pyplot as plt
import numpy as np

from spyres.plotting import _plot_support, style
from spyres.plotting.compare import _panels as _compare_panels
from spyres.testing.compare import history_types


@dataclasses.dataclass(frozen=True)
class ColorMagnitudeSpec:
    """Parsed ``Color_magnitude<N>`` namelist specification."""

    xaxis1: str
    xaxis2: str
    xaxis_reversed: bool
    title: str
    panels: tuple[tuple[str, str, str, str, bool, bool], ...]


def format_cmd_label(col1: str, col2: str = "") -> str:
    """Format photometric axis label (`pgstar_color_magnitude.f90:887-920`)."""
    c1, c2 = col1.strip(), col2.strip()

    def _one(tok: str) -> str:
        if tok.startswith("bc_"):
            return tok[3:]
        if tok.startswith("abs_mag_"):
            return rf"$M_{{\mathrm{{{tok[8:]}}}}}$"
        return tok

    if not c2:
        return _one(c1)
    if c1.startswith("bc_") and c2.startswith("bc_"):
        return f"{c1[3:]} - {c2[3:]}"
    if c1.startswith("abs_mag_") and c2.startswith("abs_mag_"):
        return rf"$M_{{\mathrm{{{c1[8:]}}}}} - M_{{\mathrm{{{c2[8:]}}}}}$"
    return f"{_one(c1)} - {_one(c2)}"


def parse_inlist_cmd_spec(
    inlist_path: pathlib.Path | str,
    *,
    panel_index: int = 1,
) -> ColorMagnitudeSpec:
    """Parse ``Color_magnitude<N>_*`` controls from an ``inlist`` file."""
    if not 1 <= panel_index <= 9:
        raise ValueError(f"panel_index must be in 1..9, got {panel_index!r}")
    blocks = _plot_support.load_plotting_namelist_blocks(
        inlist_path, namelist_name="pgstar"
    )
    prefix = f"color_magnitude{panel_index}_"
    x1 = x2 = title = ""
    x_rev = False
    n_panels = 0
    y1: dict[int, str] = {}
    y2: dict[int, str] = {}
    oy1: dict[int, str] = {}
    oy2: dict[int, str] = {}
    y_rev: dict[int, bool] = {}
    oy_rev: dict[int, bool] = {}

    for blk in blocks:
        if blk.name.lower() != "pgstar":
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
            if tail == "xaxis1_name":
                x1 = str(asg.value).strip()
            elif tail == "xaxis2_name":
                x2 = str(asg.value).strip()
            elif tail == "xaxis_reversed":
                x_rev = bool(asg.value)
            elif tail == "title":
                title = str(asg.value).strip()
            elif tail == "num_panels":
                n_panels = int(asg.value)
            elif tail == "yaxis1_name" and sub_i is not None:
                y1[sub_i] = str(asg.value).strip()
            elif tail == "yaxis2_name" and sub_i is not None:
                y2[sub_i] = str(asg.value).strip()
            elif tail == "other_yaxis1_name" and sub_i is not None:
                oy1[sub_i] = str(asg.value).strip()
            elif tail == "other_yaxis2_name" and sub_i is not None:
                oy2[sub_i] = str(asg.value).strip()
            elif tail == "yaxis_reversed" and sub_i is not None:
                y_rev[sub_i] = bool(asg.value)
            elif tail == "other_yaxis_reversed" and sub_i is not None:
                oy_rev[sub_i] = bool(asg.value)

    n_slots = n_panels if n_panels > 0 else max(y1, default=0)
    rows: list[tuple[str, str, str, str, bool, bool]] = []
    for idx in range(1, n_slots + 1):
        a1 = y1.get(idx, "").strip()
        oa1 = oy1.get(idx, "").strip()
        if not a1 and not oa1:
            continue
        # Upstream defaults: star/defaults/pgstar.defaults:5299, 5312 (.false.)
        rows.append(
            (
                a1,
                y2.get(idx, "").strip(),
                oa1,
                oy2.get(idx, "").strip(),
                y_rev.get(idx, False),
                oy_rev.get(idx, False),
            )
        )
    if not x1 or not rows:
        raise ValueError(
            f"Color_magnitude{panel_index} specification incomplete in "
            f"{inlist_path}"
        )
    return ColorMagnitudeSpec(
        xaxis1=x1,
        xaxis2=x2,
        xaxis_reversed=x_rev,
        title=title,
        panels=tuple(rows),
    )


def _auto_detect_cmd_columns(
    tbl: history_types.HistoryTable,
) -> tuple[str, str, list[tuple[str, str, str, str, bool, bool]]]:
    """Auto-detect a standard CMD color/magnitude pair from ``history.data``."""
    cols = set(tbl.columns)
    preferred_triples = (
        ("abs_mag_B", "abs_mag_V", "abs_mag_V"),
        ("abs_mag_Gbp", "abs_mag_Grp", "abs_mag_G"),
        ("abs_mag_g", "abs_mag_r", "abs_mag_g"),
        ("bc_B", "bc_V", "bc_V"),
    )
    for c1, c2, cy in preferred_triples:
        if c1 in cols and c2 in cols and cy in cols:
            return c1, c2, [(cy, "", "", "", True, True)]
    abs_mags = sorted(c for c in cols if c.startswith("abs_mag_"))
    if len(abs_mags) >= 2:
        return abs_mags[0], abs_mags[1], [(abs_mags[1], "", "", "", True, True)]
    bcs = sorted(c for c in cols if c.startswith("bc_"))
    if len(bcs) >= 2:
        return bcs[0], bcs[1], [(bcs[1], "", "", "", True, True)]
    raise KeyError(
        "Color_magnitude panel requires photometric columns (such as "
        "'abs_mag_*' or 'bc_*') in history.data or explicit xaxis1/panels"
    )


def _eval_cmd_series(
    tbl: history_types.HistoryTable, col1: str, col2: str
) -> np.ndarray:
    if col1 not in tbl.columns:
        raise KeyError(
            f"Color_magnitude column {col1!r} not found in history.data"
        )
    arr = np.array(tbl.columns[col1], dtype=np.float64, copy=True)
    if col2:
        if col2 not in tbl.columns:
            raise KeyError(
                f"Color_magnitude column {col2!r} not found in history.data"
            )
        arr = arr - tbl.columns[col2]
    # star/private/pgstar_color_magnitude.f90:777-789
    return np.where(style.finite_mask(arr), np.clip(arr, -100.0, 100.0), np.nan)


def plot_color_magnitude(
    history_path: pathlib.Path | str,
    xaxis1: str | None = None,
    xaxis2: str | None = None,
    panels: Sequence[
        str
        | tuple[str, str | None]
        | tuple[str, str | None, str | None, str | None]
    ]
    | None = None,
    *,
    ref_history_path: pathlib.Path | str | None = None,
    inlist_path: pathlib.Path | str | None = None,
    panel_index: int = 1,
    xaxis_reversed: bool | None = None,
    yaxis_reversed: bool = True,
    xmin: float | None = None,
    xmax: float | None = None,
    axes: Sequence[mpl_axes.Axes] | None = None,
    ax: mpl_axes.Axes | None = None,
    save_path: pathlib.Path | str | None = None,
) -> tuple[mpl_figure.Figure, np.ndarray]:
    r"""Plot photometric ``Color_magnitude<N>`` diagrams.

    Implements ``do_Color_Magnitude_plot`` from
    ``star/private/pgstar_color_magnitude.f90:589-923``
    (`star/defaults/pgstar.defaults:5264-5380`), supporting arbitrary color
    differences ``xaxis1 - xaxis2`` and stacked single- or dual-axis magnitude
    or color panels read strictly from saved ``history.data`` columns.

    Args:
        history_path: Path to ``history.data``.
        xaxis1: Primary horizontal column (for example ``"abs_mag_B"`` or
            ``"bc_B"``).
        xaxis2: Optional second horizontal column subtracted from ``xaxis1``
            to form a color index (for example ``"abs_mag_V"``).
        panels: Sequence of panel specs: ``"y1"``, ``("y1", "y2")``, or
            ``("y1", "y2", "other_y1", "other_y2")``.
        ref_history_path: Optional MESA ``26.4.1`` reference history overlay.
        inlist_path: Optional ``&pgstar`` inlist defining
            ``Color_magnitude<N>_*``.
        panel_index: 1-based ``Color_magnitude<N>`` index (``1..9``).
        xaxis_reversed: Optional x-axis inversion override.
        yaxis_reversed: Invert magnitude y-axes by default (brighter upward).
        xmin: Optional lower horizontal bound.
        xmax: Optional upper horizontal bound.
        axes: Optional pre-allocated axes sequence matching ``len(panels)``.
        ax: Optional single target ``Axes`` when rendering a 1-panel CMD.
        save_path: Optional output image path (`300 dpi`).

    Returns:
        Tuple ``(fig, axes_arr)`` where ``axes_arr`` is a 1D ``Axes`` array.
    """
    if isinstance(panels, (str, bytes)):
        raise TypeError(
            "panels must be a sequence of column names or tuples, not bare str"
        )
    tbl, _ = _plot_support.load_history_with_header(history_path)
    ref_tbl: history_types.HistoryTable | None = None
    ref_hdr: dict[str, Any] | None = None
    if ref_history_path is not None:
        ref_tbl, ref_hdr = _plot_support.load_history_with_header(
            ref_history_path
        )

    eff_title = "Color-Magnitude Diagram"
    eff_xrev = False if xaxis_reversed is None else bool(xaxis_reversed)
    resolved_rows: list[tuple[str, str, str, str, bool, bool]] = []

    if xaxis1 is not None or panels is not None:
        if xaxis1 is None or not panels:
            raise ValueError(
                "pass both xaxis1 and non-empty panels, or omit both to use "
                "inlist_path or auto-detected abs_mag_*/bc_* columns"
            )
        eff_x1 = xaxis1.strip()
        eff_x2 = (xaxis2 or "").strip()
        for item in panels:
            if isinstance(item, str):
                resolved_rows.append(
                    (item.strip(), "", "", "", yaxis_reversed, yaxis_reversed)
                )
            elif len(item) == 2:
                resolved_rows.append(
                    (
                        item[0].strip(),
                        (item[1] or "").strip(),
                        "",
                        "",
                        yaxis_reversed,
                        yaxis_reversed,
                    )
                )
            else:
                resolved_rows.append(
                    (
                        item[0].strip(),
                        (item[1] or "").strip(),
                        (item[2] or "").strip(),
                        (item[3] or "").strip(),
                        yaxis_reversed,
                        yaxis_reversed,
                    )
                )
    elif inlist_path is not None:
        spec = parse_inlist_cmd_spec(inlist_path, panel_index=panel_index)
        eff_x1, eff_x2 = spec.xaxis1, spec.xaxis2
        eff_xrev = (
            spec.xaxis_reversed if xaxis_reversed is None else xaxis_reversed
        )
        eff_title = spec.title or eff_title
        resolved_rows = list(spec.panels)
    else:
        eff_x1, eff_x2, resolved_rows = _auto_detect_cmd_columns(tbl)

    x_run = _eval_cmd_series(tbl, eff_x1, eff_x2)
    x_ref: np.ndarray | None = None
    if (
        ref_tbl is not None
        and eff_x1 in ref_tbl.columns
        and (not eff_x2 or eff_x2 in ref_tbl.columns)
    ):
        x_ref = _eval_cmd_series(ref_tbl, eff_x1, eff_x2)

    # Validate all required columns before creating any Figure.
    y_run_list: list[tuple[np.ndarray | None, np.ndarray | None]] = []
    for y1, y2, oy1, oy2, _yr, _oyr in resolved_rows:
        yv = _eval_cmd_series(tbl, y1, y2) if y1 else None
        oyv = _eval_cmd_series(tbl, oy1, oy2) if oy1 else None
        y_run_list.append((yv, oyv))

    n_rows = len(resolved_rows)
    standalone = axes is None and ax is None
    if axes is not None:
        if len(axes) != n_rows:
            raise ValueError(f"expected {n_rows} target axes, got {len(axes)}")
        axes_arr = np.asarray(list(axes), dtype=object)
        fig_c = axes[0].get_figure()
        if not isinstance(fig_c, mpl_figure.Figure):
            raise TypeError("target axes must belong to a Figure")
        fig = fig_c
    elif ax is not None:
        if n_rows != 1:
            raise ValueError(
                f"ax=... supports 1 CMD row, got {n_rows}; pass axes=..."
            )
        fig_c = ax.get_figure()
        if not isinstance(fig_c, mpl_figure.Figure):
            raise TypeError("target ax must belong to a Figure")
        fig = fig_c
        axes_arr = np.asarray([ax], dtype=object)
    else:
        style.use_mesa_plot_style()
        fig, raw_ax = plt.subplots(
            n_rows,
            1,
            sharex=True,
            figsize=style.figsize("single", 0.56 * max(n_rows, 1) + 0.25),
            constrained_layout=True,
        )
        axes_arr = np.atleast_1d(raw_ax)

    for idx, ((y1, y2, oy1, oy2, y_rev, oy_rev), (yv, oyv)) in enumerate(
        zip(resolved_rows, y_run_list, strict=True)
    ):
        ax_i = axes_arr[idx]
        if yv is not None:
            y_lbl = format_cmd_label(y1, y2)
            if (
                ref_tbl is not None
                and x_ref is not None
                and y1 in ref_tbl.columns
                and (not y2 or y2 in ref_tbl.columns)
            ):
                yr_ref = _eval_cmd_series(ref_tbl, y1, y2)
                _compare_panels._plot_series(
                    ax_i,
                    x_ref,
                    yr_ref,
                    label=f"{y_lbl} MESA",
                    color=style.OKABE_ITO["black"],
                    ls="--",
                    lw=1.1,
                    alpha=0.75,
                )
            _compare_panels._plot_series(
                ax_i,
                x_run,
                yv,
                label=y_lbl,
                color=style.OKABE_ITO["blue"],
                lw=1.55,
            )
            valid_xy = style.finite_mask(x_run) & style.finite_mask(yv)
            if np.any(valid_xy):
                ax_i.scatter(
                    [x_run[valid_xy][-1]],
                    [yv[valid_xy][-1]],
                    color=style.OKABE_ITO["vermilion"],
                    s=22,
                    zorder=4,
                    label="Current",
                )
            ax_i.set_ylabel(y_lbl)
            if y_rev and not ax_i.yaxis_inverted():
                ax_i.invert_yaxis()

        if oyv is not None:
            oy_lbl = format_cmd_label(oy1, oy2)
            ax_r = ax_i.twinx()
            _compare_panels._plot_series(
                ax_r,
                x_run,
                oyv,
                label=oy_lbl,
                color=style.OKABE_ITO["orange"],
                lw=1.35,
            )
            ax_r.set_ylabel(oy_lbl)
            if oy_rev and not ax_r.yaxis_inverted():
                ax_r.invert_yaxis()
            style.merge_twinx_legend(
                ax_i, ax_r, loc="best", fontsize=6.5, ncol=2
            )
        else:
            ax_i.legend(loc="best", frameon=False, fontsize=6.8)

        if xmin is not None or xmax is not None:
            cur_lo, cur_hi = ax_i.get_xlim()
            ax_i.set_xlim(
                cur_lo if xmin is None else float(xmin),
                cur_hi if xmax is None else float(xmax),
            )
        if eff_xrev and not ax_i.xaxis_inverted():
            ax_i.invert_xaxis()
        if idx < n_rows - 1:
            ax_i.tick_params(labelbottom=False)

    axes_arr[-1].set_xlabel(format_cmd_label(eff_x1, eff_x2))
    if standalone and n_rows > 1:
        if ref_tbl is not None:
            prov = _plot_support.format_history_provenance(
                tbl, ref_tbl, ref_path=ref_history_path, ref_hdr=ref_hdr
            )
            fig.suptitle(f"{eff_title}\n{prov}", fontsize=8.6)
        else:
            fig.suptitle(eff_title, fontsize=9.0)
    else:
        _plot_support.set_history_panel_title(
            axes_arr[0],
            eff_title,
            tbl,
            ref_tbl,
            ref_path=ref_history_path,
            ref_hdr=ref_hdr,
            standalone=standalone,
        )
    style.save_figure(fig, save_path)
    return fig, axes_arr
