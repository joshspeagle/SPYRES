# SPDX-License-Identifier: GPL-3.0-or-later
"""Generates publication-styled Wave 4 stellar structure figures for SPYRES.

Produces a 300 dpi PNG figure in `docs/assets/figures/` styled from
`docs/assets/brand/spyres.mplstyle`:
`wave4_star_structure_evolution.png`, showing radial radiative, adiabatic, and
actual temperature gradients ($\\nabla_r, \\nabla_{\\mathrm{ad}}, \\nabla_T$)
across enclosed mass fraction $q = m/M_\\star$ in the
$4.0\\,M_\\odot, Z = 0.02$ ZAMS model in Safe Rust (left), paired with the
8-mass $Z = 0.02$ ZAMS Hertzsprung-Russell diagram ($0.51$ to
$15.0\\,M_\\odot$) computed by `SPYRES` (right).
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

from spyres import star


def plot_wave4_star_structure_evolution(out_dir: pathlib.Path) -> None:
    """Plot Wave 4 internal convective structure and ZAMS HR diagram."""
    _style.configure_brand_style(legend_fontsize=8.0)
    fig, ax = _style.two_panel_fig(wspace=0.40)

    model = star.StarModel.from_zams(4.0, 0.02)
    q = model.q
    gradr = np.minimum(model.gradr, 1.15)
    grada = model.grada
    gradt_r = model.gradt
    cz_core_mask = (model.gradr > model.grada) & (q < 0.5)
    q_conv_edge = (
        float(np.max(q[cz_core_mask])) if np.any(cz_core_mask) else 0.22
    )

    ax[0].axvspan(
        0.0,
        q_conv_edge,
        color=_style.CORE,
        alpha=0.14,
        label="Convective Core",
    )
    ax[0].plot(
        q,
        gradr,
        color=_style.COOL,
        lw=1.3,
        ls="--",
        label=r"$\nabla_{\mathrm{rad}}$",
    )
    ax[0].plot(
        q,
        grada,
        color=_style.INK,
        lw=1.4,
        ls=":",
        label=r"$\nabla_{\mathrm{ad}}$",
    )
    ax[0].plot(
        q,
        gradt_r,
        color=_style.BRAND,
        lw=1.9,
        label=r"$\nabla_T$ (Safe Rust)",
    )
    ax[0].set_xlim(0.0, 1.0)
    ax[0].set_ylim(0.12, 0.92)
    ax[0].set_xlabel(r"Enclosed Mass Fraction [$q = m / M_\star$]")
    ax[0].set_ylabel(r"Temperature Gradient [$\nabla = d\ln T / d\ln P$]")
    ax[0].legend(loc="upper right")

    masses = (0.51, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 15.0)
    lg_teff = np.zeros(len(masses), dtype=np.float64)
    lg_lum = np.zeros(len(masses), dtype=np.float64)
    for i, m_val in enumerate(masses):
        m_star = star.StarModel.from_zams(m_val, 0.02)
        h0 = m_star.history_row()
        lg_teff[i] = h0.log_teff
        lg_lum[i] = h0.log_l

    ax[1].plot(
        lg_teff,
        lg_lum,
        color=_style.BRAND,
        lw=1.8,
        marker="o",
        ms=4.5,
        label="SPYRES ZAMS (Z = 0.02)",
    )
    for m_lbl, xt, yt, dx, dy in (
        ("0.51", lg_teff[0], lg_lum[0], 0.14, 0.55),
        ("1.0", lg_teff[1], lg_lum[1], -0.04, 0.35),
        ("4.0", lg_teff[4], lg_lum[4], -0.05, 0.28),
        ("15", lg_teff[-1], lg_lum[-1], -0.10, -0.08),
    ):
        ax[1].annotate(
            rf"${m_lbl}\,M_\odot$",
            xy=(xt, yt),
            xytext=(xt + dx, yt + dy),
            fontsize=8.0,
        )
    ax[1].set_xlim(4.60, 3.48)
    ax[1].set_ylim(-2.1, 4.9)
    ax[1].set_xlabel(
        r"Effective Temperature [$\log_{10}(T_{\mathrm{eff}}/\mathrm{K})$]"
    )
    ax[1].set_ylabel(r"Luminosity [$\log_{10}(L / L_\odot)$]")
    ax[1].legend(loc="lower left")
    _style.save_fig(fig, out_dir / "wave4_star_structure_evolution.png")


def main() -> None:
    """Build all Wave 4 documentation figures."""
    root = pathlib.Path(__file__).resolve().parents[3]
    out_dir = root / "docs" / "assets" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_wave4_star_structure_evolution(out_dir)


if __name__ == "__main__":
    main()
