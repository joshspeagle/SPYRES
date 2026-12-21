# SPDX-License-Identifier: GPL-3.0-or-later
"""Generates publication-styled Wave 2 diagnostic figures for SPYRES docs.

Produces a 300 dpi PNG figure in `docs/assets/figures/` following the
AASTeX publication plot style (Computer Modern typography, inward ticks on all
four sides, frameless legends, and journal-derived widths):
`colors_kurucz_sed_johnson.png`, showing Kurucz (2003) 3D cubic Hermite
emergent surface flux spectra overlaid with Johnson $UBVRI$ filter curves
(left) and synthetic color indices across $T_{\\mathrm{eff}}$ and
$[\\mathrm{M/H}]$ (right).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

try:
    import _brand_style as _style
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    import _brand_style as _style

from spyres import colors as _colors
from spyres import constants as _const


def plot_colors_kurucz_sed_johnson(out_dir: pathlib.Path) -> None:
    """Plots Kurucz emergent SEDs with Johnson filters and color indices.

    Args:
        out_dir: Target directory for `colors_kurucz_sed_johnson.png`.
    """
    _style.configure_brand_style(legend_fontsize=8.0)
    grid = _colors.get_builtin_colors_grid()
    wl, sed_solar = _colors.eval_sed(
        5920.0, 4.30, 0.0, 1.0, 1.0, backend="rust"
    )
    _, sed_cool = _colors.eval_sed(
        5770.0, 4.10, -0.40, 1.0, 1.0, backend="rust"
    )
    wl_np = np.asarray(wl, dtype=np.float64)
    s_sol = np.maximum(np.asarray(sed_solar, dtype=np.float64), 1.0)
    s_cool = np.maximum(np.asarray(sed_cool, dtype=np.float64), 1.0)

    fig, ax = _style.two_panel_fig(wspace=0.26)
    mask = (wl_np >= 3000.0) & (wl_np <= 9500.0)
    ax[0].plot(
        wl_np[mask] * 1.0e-3,
        np.log10(s_sol[mask]),
        color=_style.BRAND,
        lw=1.7,
        label=r"$T_{\mathrm{eff}}=5920\,\mathrm{K},\,[\mathrm{M/H}]=0.0$",
    )
    ax[0].plot(
        wl_np[mask] * 1.0e-3,
        np.log10(s_cool[mask]),
        color=_style.COOL,
        lw=1.4,
        ls="--",
        label=r"$T_{\mathrm{eff}}=5770\,\mathrm{K},\,[\mathrm{M/H}]=-0.4$",
    )
    # Overlay scaled Johnson B (0), V (6), R (4) passbands near bottom of panel
    f_grid_np = np.asarray(grid.filters_on_sed_grid, dtype=np.float64)
    for f_idx, f_col, f_lbl in (
        (0, _style.TIP, "B"),
        (6, _style.CAT[3], "V"),
        (4, _style.CAT[4], "R"),
    ):
        f_tr = f_grid_np[f_idx, mask]
        f_scaled = 5.65 + 0.55 * (f_tr / max(float(np.max(f_tr)), 1.0e-12))
        ax[0].plot(
            wl_np[mask] * 1.0e-3,
            f_scaled,
            color=f_col,
            lw=1.1,
            alpha=0.85,
            label=f_lbl,
        )

    ax[0].set_xlim(3.0, 9.5)
    ax[0].set_ylim(5.6, 7.65)
    ax[0].set_xlabel(r"Wavelength [$\lambda / 10^3\,\mathrm{\AA}$]")
    ax[0].set_ylabel(
        r"Surface Flux "
        r"[$\log_{10}(F_\lambda/\mathrm{erg\,cm^{-2}\,s^{-1}\,\AA^{-1}})$]"
    )
    ax[0].legend(loc="upper right", ncol=2, fontsize=8)

    teff_arr = np.linspace(5760.0, 5990.0, 32, dtype=np.float64)
    log_g_arr = np.full_like(teff_arr, 4.25)
    r_arr = np.full_like(teff_arr, _const.RSUN)

    res_sol = np.asarray(
        _colors.eval_colors_zones(
            teff_arr,
            log_g_arr,
            np.zeros_like(teff_arr),
            r_arr,
            backend="rust",
        ),
        dtype=np.float64,
    )
    res_mp = np.asarray(
        _colors.eval_colors_zones(
            teff_arr,
            log_g_arr,
            np.full_like(teff_arr, -0.40),
            r_arr,
            backend="rust",
        ),
        dtype=np.float64,
    )
    # Column 3 is B, Column 9 is V in COLOR_COLUMN_NAMES
    bv_sol = res_sol[:, 3] - res_sol[:, 9]
    bv_mp = res_mp[:, 3] - res_mp[:, 9]

    ax[1].plot(
        teff_arr,
        bv_sol,
        color=_style.BRAND,
        lw=1.8,
        label=r"$[\mathrm{M/H}] = 0.0$ (Safe Rust)",
    )
    ax[1].plot(
        teff_arr,
        bv_mp,
        color=_style.COOL,
        lw=1.6,
        ls="--",
        label=r"$[\mathrm{M/H}] = -0.4$ (Safe Rust)",
    )
    ax[1].set_xlim(5760.0, 5990.0)
    ax[1].set_ylim(0.545, 0.688)
    ax[1].set_xlabel(r"Effective Temperature [$T_{\mathrm{eff}}/\mathrm{K}$]")
    ax[1].set_ylabel(r"Synthetic Color Index [$B - V$ (mag)]")
    ax[1].legend(loc="upper right", fontsize=8.5)
    _style.save_fig(fig, out_dir / "colors_kurucz_sed_johnson.png")
