# Opacities, Atmospheres, and Synthetic Colors

Photon mean free paths govern radiative temperature gradients inside a star and fix pressure and temperature at the outer photosphere. Coupling interior Rosseland opacities, atmosphere boundary conditions, and synthetic passband integration ties stellar models directly to broadband photometry.

!!! tip "In plain words"
    Opacity measures how strongly stellar gas blocks outward radiation, while the atmosphere solver anchors the surface pressure boundary. Convolving model spectra with filter curves then produces observable magnitudes and color indices.

## Rosseland and monochromatic opacities

Interior opacity tables (`kap`) span cool molecules and dust grains up to Compton-scattered plasma and electron conduction. Tables are indexed by temperature $\log_{10} T$ and reduced density parameter $R = \rho / T_6^3$ ($\log_{10} R$).

- **Type 1 and Type 2 tables:** Type 1 tables cover fixed hydrogen fraction $X$ and metallicity $Z$. Type 2 tables track carbon and oxygen enhancements during helium burning.
- **Low-temperature regimes:** Cool layers evaluate molecular and grain tables (`fa05`, `Freedman11`, `kapCN`, and `AESOPUS`). A $C^2$ quintic temperature ramp blends them smoothly into high-temperature OPAL or OP tables (`kap/private/kap_eval.f90:287-318`).
- **Compton scattering and conduction:** High-temperature Compton scattering uses relativistic Poutanen corrections. Degenerate cores add Potekhin and Blouin electron conduction in parallel:

$$\frac{1}{\kappa_{\mathrm{total}}} = \frac{1}{\kappa_{\mathrm{rad}}} + \frac{1}{\kappa_{\mathrm{cond}}}$$

Monochromatic OP (`op_mono`) calculations support both the Mombarg master-grid and `hu` OP4STARS formalisms. They evaluate wavelength-resolved opacities and radiative accelerations for diffusive levitation.

![Rosseland opacity regimes across temperature and basic.net nuclear burning energy generation.](../assets/figures/wave3b_microphysics_diagnostics.png)

*Figure: Left panel shows Safe Rust Rosseland opacity $\log_{10}\kappa$ across `lowT_fa05_gs98`, `gs98` Type 1, and Compton regimes at $\log_{10} R = -3.0$. Shading marks the temperature blend band, while the right panel shows `basic.net` $\log_{10}\epsilon_{\mathrm{nuc}}$ and shifted ${}^{12}\mathrm{C}(\alpha,\gamma){}^{16}\mathrm{O}$ rate at $\rho = 100\,\mathrm{g\,cm^{-3}}$. Generated from Safe Rust evaluations by `scripts/docs/figures/build_docs_figures.py` (`wave3b.py`) on 2026-12-05.*

## Outer atmosphere boundary conditions

Stellar interior meshes terminate near optical depth $\tau_{\mathrm{surf}}$ where atmosphere physics sets $P_{\mathrm{surf}}$ and $T_{\mathrm{surf}}$ as functions of $(M, R, L)$. Two families of boundary conditions are supported:

- **Analytic $T(\tau)$ integration:** Eddington, Krishna Swamy, solar Hopf, Trampedach, and Guillot relations apply adaptive Runge-Kutta integration (`star/private/atm_support.f90:218-343`).
- **Precomputed model-atmosphere tables:** Seven tabulated grids span cool stars through white dwarfs (`tau100` to `tau1m1`, `photosphere`, `wd_tau_25`, `db_wd_tau_25`). Off-grid requests fall back smoothly using `atm_off_table_option` (`star/defaults/controls.defaults:4328-4335`, `star/private/atm_support.f90:604-650`).

## Emergent spectra and synthetic photometry

Synthetic colors translate surface parameters $(T_{\mathrm{eff}}, \log g, [\mathrm{M/H}])$ and bolometric luminosity into broadband magnitudes (`colors`). Three-dimensional cubic Hermite interpolation over Kurucz (2003) atmosphere grids reconstructs emergent spectra via 32-point wavelength gathers across $76 \times 11 \times 8$ parameter nodes.

Composite Simpson quadrature integrates each filter passband $T_f(\lambda)$ in photon or energy units against Vega, AB, or ST zero-points.

![Kurucz emergent model spectra with Johnson passbands and synthetic B minus V color curves.](../assets/figures/colors_kurucz_sed_johnson.png)

*Figure: Left panel plots Safe Rust Kurucz (2003) emergent flux $\log_{10} F_\lambda$ with scaled Johnson $B$, $V$, and $R$ passbands. Right panel plots synthetic $B - V$ color indices across $T_{\mathrm{eff}}$ at $\log g = 4.25$. Generated from Safe Rust evaluations by `scripts/docs/figures/build_docs_figures.py` (`wave2.py`) on 2026-12-05.*

For callable interfaces and atmosphere controls, consult the [`opacity-atm-colors` API](../reference/api/opacity-atm-colors.md) and [defaults reference](../reference/defaults.md).
