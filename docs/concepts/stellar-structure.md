# Stellar Structure and Hydrodynamics

A spherically symmetric star spans $N_z$ concentric mass shells indexed from surface ($k = 1$) to center ($k = N_z$). At shell $k$, enclosed mass $m_k$ equals the total mass minus cumulative cell masses $\mathrm{d}m_j$.

!!! tip "In plain words"
    A stellar model divides the interior into nested mass shells. Gravity, gas pressure, heat flow, and composition changes balance simultaneously across every step.

## Coupled Lagrangian structure equations

Five coupled conservation and transport equations determine shell radius, density, temperature, luminosity, and chemical mass fractions across the star.

### Radius and mass-volume closure

Outer shell radius $r_k$ grows with enclosed volume relative to the inner shell boundary $r_{k+1}$. Shell density follows strict mass-volume closure (`star/private/evolve.f90:1854-1857`, `star/private/star_utils.f90:606-632`):

$$\frac{\mathrm{d}V_k}{\mathrm{d}m_k} = \frac{4\pi}{3}\frac{r_k^3 - r_{k+1}^3}{\mathrm{d}m_k} = \frac{1}{\rho_k}$$

### Hydrostatic balance and radial momentum

Radial pressure gradients oppose inward gravity and radial acceleration $u_k$ at every mass coordinate:

$$\frac{\partial P_k}{\partial m} = -\frac{G m_k}{4\pi r_k^4} - \frac{1}{4\pi r_k^2}\frac{\mathrm{d}u_k}{\mathrm{d}t}$$

In hydrostatic mode, radial velocity $u_k$ vanishes and the force balance reduces to classical stellar equilibrium.

### Thermal gradient transport

The local temperature gradient tracks the pressure gradient scaled by the actual logarithmic thermal gradient $\nabla_T$:

$$\frac{\partial \ln T}{\partial m} = \nabla_T \frac{\partial \ln P}{\partial m}$$

Radiative diffusion, mixing-length convection, and time-dependent convection fix $\nabla_T$, as detailed in [mixing and rotation](mixing-and-rotation.md).

### Energy conservation

Shell luminosity $L_k$ changes across mass coordinate $\mathrm{d}m$ according to nuclear heating, thermal neutrino losses, gravothermal work, and external sources:

$$\frac{\partial L_k}{\partial m} = \epsilon_{\mathrm{nuc},k} - \epsilon_{\nu,k} + \epsilon_{\mathrm{grav},k} + \epsilon_{\mathrm{extra},k}$$

Non-nuclear neutrino losses are time-centered across each step (`star/private/hydro_energy.f90:243-245`). Element diffusion adds optional sedimentation heating (`star/private/hydro_energy.f90:252-255`). In strongly coupled Potekhin-Chabrier (`PC`) plasma, gravothermal work blends smoothly into entropy form (`star/private/eps_grav.f90:85-103`).

### Chemical composition evolution

Nuclear reactions and diffusive mixing update each isotope mass fraction $X_{i,k}$ across time:

$$\frac{\mathrm{d}X_{i,k}}{\mathrm{d}t} = \dot{X}_{i,k}^{\mathrm{nuc}} + \frac{\partial}{\partial m}\left[\left(4\pi r^2 \rho\right)^2 D_{\mathrm{mix}} \frac{\partial X_i}{\partial m}\right]$$

Here $D_{\mathrm{mix}}$ sums convective, overshooting, semiconvective, thermohaline, and rotational diffusion coefficients.

![Internal temperature gradients for a 4.0 solar-mass ZAMS star and an eight-mass ZAMS HR diagram.](../assets/figures/wave4_star_structure_evolution.png)

*Figure: Left panel plots $\nabla_{\mathrm{rad}}$, $\nabla_{\mathrm{ad}}$, and $\nabla_T$ versus mass fraction $q$ in a $4.0\,M_\odot$, $Z = 0.02$ ZAMS model. Shading highlights the convective core, while the right panel shows the $0.51$ to $15.0\,M_\odot$ ZAMS Hertzsprung-Russell diagram. Generated from Safe Rust evaluations by `scripts/docs/figures/build_docs_figures.py` (`wave4.py`) on 2026-12-05.*

## Initial models, winds, and hydrodynamics

Stellar runs enter evolution through four initialization paths before remeshing and implicit timestepping advance the interior:

| Stage | Physical scope | Reference |
| :--- | :--- | :--- |
| Initialization | Pre-main-sequence polytropes, ZAMS models, saved restarts, composition relaxation | [User guides](../guides/inlists-and-models.md) |
| Mass adjustment | Reimers, Blocker, Vink, and Dutch winds remap exterior mass shells | [Defaults](../reference/defaults.md) |
| Mesh refinement | Gradient-weighted shell splitting and merging (`star/private/evolve.f90:1962-1963`) | [Solvers and remeshing](../how-it-works/solvers-and-remeshing.md) |
| Implicit shocks | Well-balanced HLLC Riemann momentum fluxes for supersonic envelopes | [Solvers and remeshing](../how-it-works/solvers-and-remeshing.md) |
| Radial pulsation | Nonlinear `RSP` and `RSP2` turbulent convection envelope models | [Asteroseismology](asteroseismology.md) |

To inspect control parameters or Python hooks, see the [defaults reference](../reference/defaults.md) and [`star` API](../reference/api/star.md).
