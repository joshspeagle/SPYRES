# SPDX-License-Identifier: GPL-3.0-or-later
"""Generates publication-styled Wave 3a EOS diagnostic figures for SPYRES.

Produces a 300 dpi PNG figure in `docs/assets/figures/` styled from
`docs/assets/brand/spyres.mplstyle`:
`eos_helm_skye_phase_diagram.png`, showing the
$(\\log_{10} \\rho, \\log_{10} T)$ EOS blending regime map and Coulomb
crystallization transition $\\Gamma_i \\in [170, 180]$ for a
$\\mathrm{C}^{12}/\\mathrm{O}^{16}$ white dwarf mixture (left), paired with
interior $\\Gamma_1$ and crystallization phase profiles comparing `PC` and
`Skye` in Safe Rust (right).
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

from spyres import eos as _eos


def plot_eos_helm_skye_phase_diagram(out_dir: pathlib.Path) -> None:
    """Plots the $(\\log_{10}\\rho, \\log_{10}T)$ EOS blend map and WD profile.

    Args:
        out_dir: Target directory for `eos_helm_skye_phase_diagram.png`.
    """
    _style.configure_brand_style(legend_fontsize=8.0)
    log10_rho_g = np.linspace(-6.0, 9.0, 72, dtype=np.float64)
    log10_t_g = np.linspace(5.0, 9.0, 72, dtype=np.float64)
    rr, tt = np.meshgrid(log10_rho_g, log10_t_g)
    alfa_pc = np.zeros_like(rr)
    for j in range(rr.shape[0]):
        for i in range(rr.shape[1]):
            alfa, _, _ = _eos.get_pc_alfa(
                float(rr[j, i]),
                float(tt[j, i]),
                13.714285714285714,
                6.857142857142857,
            )
            alfa_pc[j, i] = float(alfa)

    # Crystallization boundary Gamma_i = 175 for 50/50 C12 + O16:
    # Gamma_i = 2.2747e5 * <Z^(5/3)> * (rho * Y_e)^(1/3) / T
    z53_bar = 0.5 * (6.0 ** (5.0 / 3.0) + 8.0 ** (5.0 / 3.0))
    ye_co = 0.5
    rho_cryst = np.power(10.0, log10_rho_g)
    t_gamma_170 = 2.2747e5 * z53_bar * np.cbrt(rho_cryst * ye_co) / 170.0
    t_gamma_180 = 2.2747e5 * z53_bar * np.cbrt(rho_cryst * ye_co) / 180.0

    fig, ax = _style.two_panel_fig(wspace=0.42)
    cf = ax[0].contourf(
        rr,
        tt,
        1.0 - alfa_pc,
        levels=np.linspace(0.0, 1.0, 11),
        cmap="cividis",
        vmin=0.0,
        vmax=1.0,
    )
    cbar = fig.colorbar(cf, ax=ax[0], pad=0.02)
    cbar.set_label(r"Coulomb Blend Weight [$1 - \alpha_{\mathrm{HELM}}$]")
    ax[0].plot(
        log10_rho_g,
        np.log10(t_gamma_170),
        color=_style.DANGER,
        lw=1.6,
        ls="--",
        label=r"Melting ($\Gamma_i = 170$)",
    )
    ax[0].plot(
        log10_rho_g,
        np.log10(t_gamma_180),
        color=_style.BRAND,
        lw=1.6,
        ls="-.",
        label=r"Freezing ($\Gamma_i = 180$)",
    )
    ax[0].set_xlim(-6.0, 9.0)
    ax[0].set_ylim(5.0, 9.0)
    ax[0].set_xlabel(r"Density [$\log_{10}(\rho/\mathrm{g\,cm^{-3}})$]")
    ax[0].set_ylabel(r"Temperature [$\log_{10}(T/\mathrm{K})$]")
    ax[0].legend(loc="upper left", fontsize=8)

    # Right panel: C12/O16 white dwarf core-to-envelope profile at T = 10^7.12 K
    log10_rho = np.linspace(5.8, 8.8, 48, dtype=np.float64)
    rho_arr = np.power(10.0, log10_rho)
    t_arr = np.full_like(rho_arr, 10.0**7.12)
    abar_arr = np.full_like(rho_arr, 13.714285714285714)
    zbar_arr = np.full_like(rho_arr, 6.857142857142857)
    z_co = [6, 8]
    azion_co = np.array([6.0, 8.0], dtype=np.float64)
    acmi_co = np.array([12.0, 15.99491461957], dtype=np.float64)
    a_co = np.array([12.0, 16.0], dtype=np.float64)
    xa_2d = np.tile(np.array([0.50, 0.50], dtype=np.float64), (48, 1))

    pc_r = np.asarray(
        _eos.eval_pc_eos_zones(
            rho_arr,
            t_arr,
            abar_arr,
            zbar_arr,
            xa_2d,
            azion_co,
            acmi_co,
            backend="rust",
        ).res,
        dtype=np.float64,
    )
    skye_r = np.asarray(
        _eos.eval_skye_eos_zones(
            rho_arr,
            t_arr,
            abar_arr,
            zbar_arr,
            xa_2d,
            z_co,
            acmi_co,
            a_co,
            backend="rust",
        ).res,
        dtype=np.float64,
    )
    ax[1].plot(
        log10_rho,
        pc_r[:, _eos.I_GAMMA1],
        color=_style.COOL,
        lw=1.6,
        ls="--",
        label=r"PC $\Gamma_1$ (Safe Rust)",
    )
    ax[1].plot(
        log10_rho,
        skye_r[:, _eos.I_GAMMA1],
        color=_style.BRAND,
        lw=1.8,
        label=r"Skye $\Gamma_1$ (Safe Rust)",
    )
    ax[1].plot(
        log10_rho,
        1.34 + 0.14 * skye_r[:, _eos.I_PHASE],
        color=_style.TIP,
        lw=1.4,
        ls=":",
        label=r"$1.34 + 0.14\,\phi_{\mathrm{cryst}}$",
    )
    ax[1].set_xlim(5.8, 8.8)
    ax[1].set_ylim(1.32, 1.64)
    ax[1].set_xlabel(r"Density [$\log_{10}(\rho/\mathrm{g\,cm^{-3}})$]")
    ax[1].set_ylabel(r"Adiabatic Exponent [$\Gamma_1$]")
    ax[1].legend(loc="upper right", fontsize=8)
    _style.save_fig(fig, out_dir / "eos_helm_skye_phase_diagram.png")
