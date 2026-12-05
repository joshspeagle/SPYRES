# Convection, Mixing, Rotation, and Diffusion

Buoyancy instabilities, microscopic settling, and rotational shear redistribute entropy, angular momentum, and elements across stellar interiors. Mixing physics splits between fast convective heat-flux closures and slower diffusive transport acting over evolutionary steps.

!!! tip "In plain words"
    Rising fluid parcels carry heat and mix elements rapidly inside unstable zones. Gravity, rotation, and core crystallization slowly rearrange composition and spin across radiative layers.

## Mixing-length theory and time-dependent convection

Steady mixing-length closures (`Cox`, `ML1`, `ML2`, `Henyey`, and `Mihalas`) solve a cubic convective flux balance. Each closure relates radiative losses to buoyant eddy work over mixing length $\ell_{\mathrm{MLT}} = \alpha_{\mathrm{MLT}} H_P$.

Time-dependent convection (`Kuhfuss TDC`) advances turbulent velocity $v_{\mathrm{conv}}$ implicitly across timestep $\Delta t$ (`turb/private/tdc.f90:253-345`). This transient model captures convective turn-on and shut-off lags inside pulsating envelopes. Implicit function differentiation supplies exact partial derivatives $\partial \nabla_T / \partial \nabla_r$ and thermodynamic sensitivities without inner finite differences.

![Steady Cox mixing-length theory and transient Kuhfuss time-dependent convection gradients and sensitivities.](../assets/figures/turb_mlt_tdc_comparison.png)

*Figure: Left panel plots $\nabla_T$ versus $\nabla_r$ for Cox (1968) MLT ($\alpha = 2.0$) and Kuhfuss (1986) TDC ($\Delta t = 15\,\mathrm{s}$). Right panel shows the implicit sensitivity $\partial \nabla_T / \partial \nabla_r$. Generated from Safe Rust evaluations by `scripts/docs/figures/build_docs_figures.py` on 2026-12-05.*

## Convective boundaries, semiconvection, and overshooting

Local stability compares $\nabla_r$ against adiabatic gradient $\nabla_{\mathrm{ad}}$ and the Brassard composition term $B$ (`star/private/brunt.f90:236-306`):

$$N^2 = \frac{g^2 \rho}{P}\frac{\chi_T}{\chi_\rho}\left(\nabla_{\mathrm{ad}} - \nabla_T + B\right)$$

- **Schwarzschild and Ledoux criteria:** Layers where $\nabla_r > \nabla_{\mathrm{ad}} + B$ overturn convectively.
- **Double-diffusive mixing:** Zones satisfying $\nabla_{\mathrm{ad}} < \nabla_r < \nabla_{\mathrm{ad}} + B$ drive Langer semiconvection (`star/private/turb_support.f90:408-430`), while inverted molecular-weight gradients drive thermohaline fingering.
- **Boundary mixing:** Exponential and step overshooting span up to 16 boundary sets (`star/defaults/controls.defaults:2702`, `star/private/overshoot.f90:173`). Predictive mixing and convective premixing refine convective borders cleanly.

## Element diffusion and phase separation

Burgers multi-fluid diffusion equations evolve gravitational settling, thermal diffusion, concentration gradients, and radiative levitation across ionic species. Collision integrals switch between Stanton-Murillo plasma fits and Paquette tables for strongly coupled interiors.

In cooling white dwarfs, Blouin `CO` and `ONe` solid-liquid phase diagrams drive chemical separation at crystallization fronts (`star/private/phase_separation.f90:23-53`). That separation releases gravitational energy and triggers outward convective mixing.

## Rotation and angular momentum transport

Shellular rotation modifies local gravity and radiative flux through centrifugal Roche distortion factors $(f_P, f_T)$. Radial shear and thermal imbalance drive five diffusive mixing mechanisms plus magnetic angular momentum transport (`star/private/rotation_mix_info.f90:84-90`):

- **Shear instabilities:** Dynamical shear (`D_DSI`), Solberg-Hoiland (`D_SH`), secular shear (`D_SSI`), and Goldreich-Schubert-Fricke (`D_GSF`).
- **Meridional and magnetic transport:** Eddington-Sweet circulation (`D_ES`) and Spruit-Tayler dynamo viscosity (`D_ST`, `nu_ST`).

For transport controls and mixing hooks, consult the [defaults reference](../reference/defaults.md) and [`star` API](../reference/api/star.md).
