# Nuclear Burning, Screening, and Neutrinos

Nuclear fusion releases binding energy through thermonuclear reactions, alters isotopic abundances, and drives thermal neutrino cooling across late stellar phases. Composition moments, electron screening, stiff reaction networks, and neutrino emissivities feed directly into the stellar energy equation.

!!! tip "In plain words"
    Fusion turns lighter nuclei into heavier elements while releasing heat and escaping neutrinos. Because burning rates vary steeply with temperature, stiff solvers must track abundances and energy together.

## Nuclides, composition moments, and ionization

The nuclear catalog (`chem`) tracks 347 nuclides with exact atomic masses, binding energies, and spin degeneracy factors. Ten built-in solar abundance patterns span `AG89`, `GS98`, `AGS05`, `AGSS09`, `M22`, and related scales.

From mass fractions $X_i$ and atomic masses $A_i$, molar abundances $Y_i = X_i / A_i$ define mean weight $\bar{A}$ and mean charge $\bar{Z}$. Those sums also give electron fraction $Y_e = \sum_i Z_i Y_i$ and total binding energy $Q_{\mathrm{total}}$. Four-dimensional `(T, rho, Ne, Fe)` tables (`ionization`) evaluate effective charge states and continuum depression for heavy ions like $\mathrm{Fe}^{56}$.

## Thermonuclear rates and plasma screening

Reaction channels (`rates`) combine JINA REACLIB seven-parameter exponential fits with tabular weak rates and detailed reverse balancing. Weak reactions interpolate electron capture, $\beta$-decay, and neutrino energy-loss grids over $(\log_{10} T, \log_{10}(\rho Y_e))$.

Surrounding plasma electrons shield nuclear Coulomb repulsion, multiplying bare thermonuclear cross sections by a Salpeter screening factor:

$$\text{rate}_{\mathrm{screened}} = \text{rate}_{\mathrm{raw}} \times f_{\mathrm{screen}}(\Gamma, T, \rho, \{Y_i\})$$

Screening transitions smoothly across weak, intermediate, and strong Coulomb coupling regimes while propagating analytic temperature and density derivatives.

## Stiff reaction networks and operator splitting

Nuclear burning chains span timescales from milliseconds to gigayears, producing stiff ordinary differential systems across $N_{\mathrm{iso}}$ species (`net`):

$$\frac{\mathrm{d}Y_i}{\mathrm{d}t} = \sum_{\mathrm{in}} \mathrm{flux}_{\mathrm{in}} - \sum_{\mathrm{out}} \mathrm{flux}_{\mathrm{out}}$$

Quadruple-precision (`quad`) flux accumulation prevents tiny mass-fraction differences from cancelling across near-equilibrium forward and reverse links. During explosive or flash burning, operator-split sub-stepping integrates isotope evolution before returning net heating $\epsilon_{\mathrm{nuc}}$ and derivatives to [stellar structure](stellar-structure.md).

## Thermal neutrino cooling

Dense stellar cores lose energy via escaping thermal neutrinos (`neu`) across five Itoh et al. (1996) channels. Those processes cover pair annihilation, plasmon decay, photoneutrino scattering, bremsstrahlung, and recombination.

Smooth cosine turn-on curves near reaction thresholds prevent derivative jumps during implicit Newton solves.

![Thermal neutrino cooling channels and analytic temperature sensitivity across temperature.](../assets/figures/neu_regimes.png)

*Figure: Left panel plots total and channel-decomposed Itoh et al. (1996) thermal neutrino loss rates at $\rho = 10^6\,\mathrm{g\,cm^{-3}}$, $\bar{A} = 12$, $\bar{Z} = 6$. Right panel compares analytic first-order AD sensitivity $\partial \ln \epsilon_\nu / \partial \ln T$ against centered finite differences. Generated from Safe Rust evaluations by `scripts/docs/figures/build_docs_figures.py` on 2026-12-05.*

For network catalogs, rate tables, and screening controls, see the [`nuclear` API](../reference/api/nuclear.md) and [defaults reference](../reference/defaults.md).
