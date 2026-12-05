# Equations of State

Stellar interiors span ideal non-degenerate plasma, relativistic electron-positron degeneracy, strongly coupled Coulomb liquids, and crystallized white dwarf ions. Evaluating pressure, energy, entropy, and sound speed from one Helmholtz free energy guarantees exact Maxwell consistency.

!!! tip "In plain words"
    An equation of state turns local density, temperature, and composition into gas pressure, entropy, and compressibilities. Deriving all outputs from free energy prevents artificial entropy drift over cooling tracks.

## Helmholtz free energy and thermodynamic derivatives

Any free energy function $F(\rho, T, \{X_i\})$ defines specific entropy $s$, gas pressure $P_{\mathrm{gas}}$, and specific internal energy $e$:

$$s = -\left(\frac{\partial F}{\partial T}\right)_\rho, \qquad P_{\mathrm{gas}} = \rho^2 \left(\frac{\partial F}{\partial \rho}\right)_T, \qquad e = F + T s$$

Mixed second derivatives yield $\chi_\rho$, $\chi_T$, specific heats $c_V$ and $c_P$, adiabatic gradient $\nabla_{\mathrm{ad}}$, and $\Gamma_1$:

$$\Gamma_1 = \chi_\rho + \frac{\chi_T^2 P}{\rho c_V T}, \qquad \nabla_{\mathrm{ad}} = \frac{P \chi_T}{\rho c_P T \Gamma_1}$$

Every call returns 26 thermodynamic values and partials over $\ln \rho$, $\ln T$, and composition (`abar`, `zbar`, `d_dxa`).

## Seven component models

Seven physical components cover astrophysical density and temperature regimes across stellar evolution:

| Component | Physical regime | Underlying formulation |
| :--- | :--- | :--- |
| `Ideal` | Low-density, fully ionized non-degenerate gas | Classical ideal gas with Maxwell-Boltzmann ions and electrons |
| `HELM` | High-temperature electron-positron pair plasma | Helmholtz free energy over bicubic Fermi-Dirac electron tables |
| `PC` | Dense degenerate Coulomb plasma and crystal | Potekhin-Chabrier analytic fits across weak, strong, and solid ions |
| `Skye` | Degenerate, relativistic, magnetized-free multi-ion crystal | Multi-component Helmholtz free energy with bcc crystallization |
| `OPAL-SCVH` | Envelope partial ionization and molecular dissociation | Precomputed tables for $\mathrm{H}/\mathrm{He}$ mixtures at low-to-moderate density |
| `FreeEOS` | Activity-coefficient partial ionization at higher $Z$ | Free-energy minimization tables spanning cool giants and dwarfs |
| `CMS` | High-pressure hydrogen-helium giant planet interiors | Chabrier, Mazevet, and Soubiran non-ideal mixture tables |

## Coulomb crystallization and regime blending

Strong electrostatic coupling in white dwarf cores is measured by the mean ion Coulomb parameter $\Gamma_i$:

$$\Gamma_i \approx 2.2747 \times 10^5 \, \langle Z^{5/3} \rangle \, \frac{(\rho Y_e)^{1/3}}{T}$$

In a $50/50$ $\mathrm{C}^{12}/\mathrm{O}^{16}$ mixture, melting occurs near $\Gamma_i = 170$ and freezing completes near $\Gamma_i = 180$. Both `PC` and `Skye` track the crystallization fraction $\phi_{\mathrm{cryst}}$ so latent heat enters cooling evolution smoothly.

Across $(X, Z, \log_{10} Q, \log_{10} T)$ tables with $Q = \rho / T_6^3$, four-dimensional interpolation pairs $C^2$ quintic smootherstep blends along polygon boundaries between components. Smooth blending keeps first derivatives continuous inside Newton iterations.

![EOS blend weights, Coulomb crystallization boundaries, and white dwarf Gamma_1 profiles across PC and Skye.](../assets/figures/eos_helm_skye_phase_diagram.png)

*Figure: Left panel maps `HELM`-`PC` blend weight $1 - \alpha_{\mathrm{HELM}}$ with $\Gamma_i = 170$ melting and $\Gamma_i = 180$ freezing curves for $50/50$ $\mathrm{C}^{12}/\mathrm{O}^{16}$. Right panel shows Safe Rust `PC` versus `Skye` $\Gamma_1$ and scaled crystallization phase $1.34 + 0.14\,\phi_{\mathrm{cryst}}$ at $T = 10^{7.12}\,\mathrm{K}$. Generated from Safe Rust evaluations by `scripts/docs/figures/build_docs_figures.py` (`wave3a.py`) on 2026-12-05.*

## Thermodynamic variable inversions

Hydrostatic surface boundaries, mass-loss remapping, and shock Riemann solvers often know pressure or internal energy rather than density. Two Newton-Raphson inverters recover $(\rho, T)$ along with transformed partials:

- **$(P_{\mathrm{gas}}, T)$ inversion:** Solves for $\ln \rho$ at fixed gas pressure and temperature while holding $P_{\mathrm{rad}} = a T^4 / 3$ separate.
- **$(\gamma, e)$ inversion:** Solves simultaneously for $(\ln \rho, \ln T)$ from specific internal energy and $\gamma \equiv P_{\mathrm{gas}} / (\rho e)$ for implicit hydrodynamics.

To inspect function signatures and EOS configuration controls, see the [`eos` API](../reference/api/eos.md) and [defaults reference](../reference/defaults.md).
