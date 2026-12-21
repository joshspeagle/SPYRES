# SPDX-License-Identifier: GPL-3.0-or-later
"""Generates publication-styled Wave 5 diagnostic figures for SPYRES.

Produces two 300 dpi PNG figures in `docs/assets/figures/` styled from
`docs/assets/brand/spyres.mplstyle`:
1. `wave5_astero_echelle_surface_corr.png`: Asteroseismic echelle diagram
   ($\\nu \\bmod \\Delta\\nu$ vs. $\\nu$) illustrating Ball & Gizon (2014)
   1-term cubic, 2-term combined, and Sonoi (2015) surface-effect frequency
   corrections (left), paired with Roxburgh & Vorontsov (2003) 5-point
   separation ratios ($r_{01}, r_{10}$) and quadrupole ratios ($r_{02}$) in
   Safe Rust (right).
2. `wave5_binary_rlof_evolution.png`: Ritter (1988) optically thin
   mass-transfer rate $\\log_{10}(|\\dot{M}_{\\mathrm{RLOF}}|)$ across relative
   Roche-lobe overflow gap $(R_1 - R_{\\mathrm{RL},1}) / R_{\\mathrm{RL},1}$
   in Safe Rust (left), paired with Kerr black-hole spin $a_*$ and radiative
   efficiency $\\eta_{\\mathrm{ISCO}}$ evolution under Bardeen (1972) accretion
   (right).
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

from spyres import _rust, astero, binary, constants


def plot_wave5_astero_echelle_surface_corr(out_dir: pathlib.Path) -> None:
    """Plot asteroseismic echelle diagram and separation ratios."""
    _style.configure_brand_style(legend_fontsize=7.5)
    fig, ax = _style.two_panel_fig(wspace=0.40)

    dnu = 135.0
    n_ord = np.arange(14, 26, dtype=np.float64)
    l0_mod = dnu * (n_ord + 1.45) + 0.35 * np.sin(0.45 * n_ord)
    l0_ine = 1.0e-7 * np.exp((3100.0 - l0_mod) / 1000.0)
    l0_sig = np.full_like(l0_mod, 0.15)
    b1 = -5.125_972_793_567_201_1e-5
    b3 = -1.446_307_489_879_336_1e-18
    l0_obs = l0_mod + (b1 / l0_mod + b3 * (l0_mod**3)) / l0_ine

    res_cub = astero.eval_surface_correction(
        "cubic", l0_obs, l0_sig, l0_mod, l0_ine, nu_max=3090.0
    )
    res_comb = astero.eval_surface_correction(
        "combined", l0_obs, l0_sig, l0_mod, l0_ine, nu_max=3090.0
    )
    res_sonoi = astero.eval_surface_correction(
        "sonoi", l0_obs, l0_sig, l0_mod, l0_ine, nu_max=3090.0
    )

    echelle_lines = (
        (l0_mod, _style.INK_2, 1.3, "--", "s", "Uncorrected Model"),
        (res_cub["nu_corrected"], _style.COOL, 1.4, ":", None, "BG14 Cubic"),
        (
            res_sonoi["nu_corrected"],
            _style.TIP,
            1.4,
            "-.",
            None,
            "Sonoi (2015)",
        ),
        (
            res_comb["nu_corrected"],
            _style.BRAND,
            1.9,
            "-",
            None,
            "BG14 Combined",
        ),
    )
    for nu_arr, col, lw, ls, mk, lbl in echelle_lines:
        ax[0].plot(
            np.mod(nu_arr, dnu),
            l0_mod,
            color=col,
            lw=lw,
            ls=ls,
            marker=mk,
            ms=3.8,
            label=lbl,
        )
    ax[0].scatter(
        np.mod(l0_obs, dnu),
        l0_mod,
        color=_style.INK,
        s=20,
        zorder=5,
        label="Observed ($l=0$)",
    )
    ax[0].set_xlim(56.5, 62.2)
    ax[0].set_ylim(2000.0, 3850.0)
    ax[0].set_xlabel(
        r"Reduced Frequency [$\nu\;\mathrm{mod}\;\Delta\nu\ (\mu\mathrm{Hz})$]"
    )
    ax[0].set_ylabel(r"Mode Frequency [$\nu\ (\mu\mathrm{Hz})$]")
    ax[0].legend(loc="lower left", fontsize=7.2)

    l1_mod = dnu * (n_ord + 1.91) - 2.4 * np.sin(0.32 * n_ord)
    l1_sig = np.full_like(l0_mod, 0.18)
    l2_mod = l0_mod - 9.2 + 0.12 * (n_ord - 14.0)
    l2_sig = np.full_like(l0_mod, 0.22)
    rat_r = astero.eval_ratios_r01_r10(l0_mod, l0_sig, l1_mod, l1_sig)
    r02_r, _ = astero.eval_ratios_r02(
        l0_mod, l0_sig, l1_mod, l1_sig, l2_mod, l2_sig
    )
    nu_mid, nu_r02 = l0_mod[1:-1], l0_mod[1:]
    ratio_series = (
        (nu_mid, rat_r["r01"], _style.BRAND, "-", r"$r_{01}$ (Safe Rust)"),
        (nu_mid, rat_r["r10"], _style.COOL, "--", r"$r_{10}$ (Safe Rust)"),
        (nu_r02, r02_r, _style.TIP, ":", r"$r_{02}$ (Safe Rust)"),
    )
    for x_v, y_r, col, ls, lbl in ratio_series:
        ax[1].plot(x_v, y_r, color=col, lw=1.7, ls=ls, label=lbl)
    ax[1].set_xlim(2150.0, 3750.0)
    ax[1].set_ylim(0.015, 0.082)
    ax[1].set_xlabel(r"Mode Frequency [$\nu\ (\mu\mathrm{Hz})$]")
    ax[1].set_ylabel(r"Frequency Separation Ratio [$r_{01}, r_{10}, r_{02}$]")
    ax[1].legend(loc="upper right", fontsize=7.5)
    _style.save_fig(fig, out_dir / "wave5_astero_echelle_surface_corr.png")


def plot_wave5_binary_rlof_evolution(out_dir: pathlib.Path) -> None:
    """Plot RLOF mass-transfer curves and Kerr BH ISCO spin evolution."""
    _style.configure_brand_style(legend_fontsize=7.5)
    fig, ax = _style.two_panel_fig(wspace=0.40)

    m1, m2, rl1 = (
        2.0 * constants.MSUN,
        1.4 * constants.MSUN,
        2.5 * constants.RSUN,
    )
    rel_gaps = np.linspace(-0.012, 0.012, 32)
    r1_arr = rl1 * (1.0 + rel_gaps)
    mdot_r = np.array(
        [
            abs(
                float(
                    binary.eval_ritter_mdot_thin(
                        m1,
                        m2,
                        float(r1_v),
                        rl1,
                        2.0e-7,
                        2.5e5,
                        6500.0,
                        0.61,
                        is_kolb_scheme=False,
                    )
                )
            )
            / constants.MSUN
            * constants.SECYER
            for r1_v in r1_arr
        ]
    )
    ax[0].axvline(0.0, color=_style.INK_2, lw=1.0, ls=":")
    ax[0].plot(
        rel_gaps * 1.0e2,
        np.log10(np.maximum(mdot_r, 1.0e-16)),
        color=_style.BRAND,
        lw=1.9,
        label="Ritter (1988) Safe Rust",
    )
    ax[0].set_xlim(-1.2, 1.2)
    ax[0].set_ylim(-13.5, -1.5)
    ax[0].set_xlabel(
        r"Relative RLOF Gap "
        r"[$100 \times (R_1 - R_{\mathrm{RL},1}) / R_{\mathrm{RL},1}$]"
    )
    ax[0].set_ylabel(
        r"Mass-Transfer Rate "
        r"[$\log_{10}(|\dot{M}_{\mathrm{RLOF}}| / M_\odot\,\mathrm{yr}^{-1})$]"
    )
    ax[0].legend(loc="lower right", fontsize=7.5)

    m_ratio = np.linspace(1.0, 2.45, 36)
    m_bh_init, a_init = 6.0 * constants.MSUN, 0.15
    bh_r = [
        _rust.binary_eval_bh_spin_and_edd(
            m_bh_init, a_init, float(mr) * m_bh_init, 0.34
        )
        for mr in m_ratio
    ]
    a_r = np.array([row[1] for row in bh_r])
    eta_r = np.array([row[3] for row in bh_r])
    bh_series = (
        (a_r, _style.BRAND, "-", r"Kerr Spin $a_*$ (Safe Rust)"),
        (
            eta_r,
            _style.COOL,
            "--",
            r"Efficiency $\eta_{\mathrm{ISCO}}$ (Safe Rust)",
        ),
    )
    for y_r, col_l, ls, lbl in bh_series:
        ax[1].plot(m_ratio, y_r, color=col_l, lw=1.8, ls=ls, label=lbl)
    ax[1].set_xlim(1.0, 2.45)
    ax[1].set_ylim(0.0, 1.08)
    ax[1].set_xlabel(
        r"Accreted BH Mass Ratio [$M_{\mathrm{BH}} / M_{\mathrm{BH},0}$]"
    )
    ax[1].set_ylabel(
        r"Dimensionless Spin $a_*$ & Efficiency $\eta_{\mathrm{ISCO}}$"
    )
    ax[1].legend(loc="center right", fontsize=7.2)
    _style.save_fig(fig, out_dir / "wave5_binary_rlof_evolution.png")


def main() -> None:
    """Build all Wave 5 documentation figures."""
    root = pathlib.Path(__file__).resolve().parents[3]
    out_dir = root / "docs" / "assets" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_wave5_astero_echelle_surface_corr(out_dir)
    plot_wave5_binary_rlof_evolution(out_dir)


if __name__ == "__main__":
    main()
