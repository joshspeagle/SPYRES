# SPDX-License-Identifier: GPL-3.0-or-later
"""Publication `matplotlib` figure styling and shared axis helpers.

Configures AASTeX column and text widths (`3.352 in` and `7.100 in`), Computer
Modern serif typography at `9/10/12 pt`, inward ticks on all four sides,
frameless legends, colorblind-safe Okabe-Ito semantic palettes, and shared
comparison axis, legend, provenance, and save utilities.
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING, Any, Literal, cast

import matplotlib as mpl
import matplotlib.axes as mpl_axes
import matplotlib.figure as mpl_figure
import matplotlib.pyplot as plt
import numpy as np

from spyres.testing.compare import history_types

if TYPE_CHECKING:
    from spyres.testing.compare import history_compare
    from spyres.testing.harness import case_manifest

AASTEX_COLUMN_WIDTH_IN: float = 242.26653 / 72.27
AASTEX_TEXT_WIDTH_IN: float = 513.11743 / 72.27

OKABE_ITO: dict[str, str] = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "bluish_green": "#009E73",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "reddish_purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#000000",
    "grey": "#6B7280",
}


def figsize(
    layout: str = "single",
    aspect: float = 0.78,
) -> tuple[float, float]:
    """Returns publication figure dimensions `(width_in, height_in)`.

    Args:
        layout: Either `"single"` (AASTeX column width `3.352 in`) or
            `"double"` / `"wide"` (AASTeX text width `7.100 in`).
        aspect: Height-to-width ratio (`height / width`).

    Returns:
        Tuple `(width_in, height_in)` in inches.
    """
    width = (
        AASTEX_TEXT_WIDTH_IN
        if layout in ("double", "wide", "text")
        else AASTEX_COLUMN_WIDTH_IN
    )
    return width, width * float(aspect)


def mesa_rc_params() -> dict[str, Any]:
    """Returns the canonical `matplotlib` `rcParams` dictionary.

    Returns:
        Dictionary of `matplotlib` style parameters.
    """
    return {
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 10.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "figure.titlesize": 12.0,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "axes.formatter.useoffset": False,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }


def use_mesa_plot_style() -> None:
    """Applies the canonical `SPYRES` publication style to `mpl.rcParams`."""
    cast(Any, mpl.rcParams).update(mesa_rc_params())


def init_ax(
    ax: Any | None,
    layout: str = "single",
    aspect: float = 0.85,
) -> tuple[Any, Any]:
    """Applies `use_mesa_plot_style` and returns `(fig, ax)`."""
    use_mesa_plot_style()
    if ax is None:
        fig, new_ax = plt.subplots(figsize=figsize(layout, aspect))
        return fig, new_ax
    return ax.figure, ax


def finalize_fig(
    fig: Any,
    ax: Any,
    save_path: str | None = None,
) -> tuple[Any, Any]:
    """Optionally saves `fig` at `300 dpi` and returns `(fig, ax)`."""
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax


def finite_mask(arr: np.ndarray) -> np.ndarray:
    """Return boolean mask filtering non-finite and MESA sentinel values."""
    thresh = history_types.SENTINEL_ABS_THRESHOLD
    return np.asarray(np.isfinite(arr) & (np.abs(arr) < thresh), dtype=bool)


def age_scale_and_label(x_col: str, max_abs_x: float) -> tuple[float, str]:
    """Choose yr or Myr scaling and axis label for an independent coordinate."""
    if x_col in {"star_age", "age"}:
        if max_abs_x >= 1.0e5:
            return 1.0e-6, "Age [$\\mathrm{Myr}$]"
        return 1.0, "Age [$\\mathrm{yr}$]"
    return 1.0, x_col


def max_finite_abs(arr: np.ndarray) -> float:
    """Return maximum absolute finite value in ``arr`` or ``1.0`` if none."""
    mask = finite_mask(arr)
    return float(np.max(np.abs(arr[mask]))) if np.any(mask) else 1.0


def scaled_coord_pair(
    ref_tbl: history_types.HistoryTable,
    run_tbl: history_types.HistoryTable,
    spec: history_compare.TrackToleranceSpec | case_manifest.CaseManifestEntry,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return scaled independent coordinate arrays and shared axis label."""
    x_col = (
        spec.independent_var
        if spec.independent_var in ref_tbl.columns
        and spec.independent_var in run_tbl.columns
        else "model_number"
    )
    ref_raw = ref_tbl.columns.get(
        x_col, np.arange(1, ref_tbl.num_rows + 1, dtype=np.float64)
    )
    run_raw = run_tbl.columns.get(
        x_col, np.arange(1, run_tbl.num_rows + 1, dtype=np.float64)
    )
    scale, x_label = age_scale_and_label(
        x_col, max(max_finite_abs(ref_raw), max_finite_abs(run_raw))
    )
    return ref_raw * scale, run_raw * scale, x_label


def merge_twinx_legend(
    ax_left: mpl_axes.Axes,
    ax_right: mpl_axes.Axes,
    *,
    loc: Literal["best", "upper left"] = "best",
    fontsize: float = 7.0,
    ncol: int = 2,
) -> None:
    """Merge handles and labels from paired twin axes into one legend."""
    h1, l1 = ax_left.get_legend_handles_labels()
    h2, l2 = ax_right.get_legend_handles_labels()
    if h1 or h2:
        ax_left.legend(
            h1 + h2,
            l1 + l2,
            loc=loc,
            frameon=False,
            fontsize=fontsize,
            ncol=ncol,
        )


def save_figure(
    fig: mpl_figure.Figure, save_path: pathlib.Path | str | None
) -> None:
    """Save ``fig`` to ``save_path`` at ``300 dpi`` when requested."""
    if save_path is None:
        return
    out_p = pathlib.Path(save_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=300, bbox_inches="tight")


def format_provenance_title(
    spec: history_compare.TrackToleranceSpec | case_manifest.CaseManifestEntry,
    ref_tbl: history_types.HistoryTable,
    run_tbl: history_types.HistoryTable,
    comp: history_types.HistoryComparison | None,
    *,
    termination_code: str,
    numerics_mode: str,
    controls_ignored: bool,
    max_steps: int | None,
    n_controls_ignored: int = 0,
) -> str:
    """Build multi-line provenance header identifying MESA ref and run.

    A run that ignored unsupported controls is labelled ``diagnostic`` and a
    step-capped run ``smoke``; neither is described as a pass even when its
    history lies inside the tolerances (``#147``). When no
    comparison was made the header says so instead of reporting a tolerance
    outcome.
    """
    ref_ver = (
        f"MESA {ref_tbl.mesa_version_number}"
        if ref_tbl.mesa_version_number
        else f"MESA {spec.reference_status}"
    )
    run_parts = [f"{run_tbl.num_rows} rows"]
    if numerics_mode:
        run_parts.append(f"mode={numerics_mode}")
    if controls_ignored:
        run_parts.append(
            f"diagnostic ({n_controls_ignored} controls ignored)"
            if n_controls_ignored > 0
            else "diagnostic (controls ignored)"
        )
    if max_steps is not None:
        run_parts.append(f"smoke: cap={max_steps} steps")
    if termination_code:
        run_parts.append(f"term={termination_code}")

    div_str = (
        f"1st div step={comp.first_diverging_step}"
        if comp is not None and comp.first_diverging_step is not None
        else "no div step"
    )
    if comp is None:
        tol_str = "not compared"
    elif comp.within_final_tolerances and comp.within_track_tolerances:
        tol_str = "within tol"
        if controls_ignored:
            tol_str += " (diagnostic, not a pass)"
        elif max_steps is not None:
            tol_str += " (smoke, not a pass)"
    else:
        tol_str = "outside tol"
    line1 = f"{spec.suite}/{spec.case} ({spec.reference_path or 'local ref'})"
    line2 = (
        f"Ref: {ref_ver} ({ref_tbl.num_rows} rows) | "
        f"SPYRES: {', '.join(run_parts)} | {div_str}, {tol_str}"
    )
    return f"{line1}\n{line2}"
