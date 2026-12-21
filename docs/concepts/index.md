# Concepts

Stellar evolution couples hydrostatic force balance, thermodynamics, energy transport, and nuclear composition changes across concentric mass shells. SPYRES implements the physical equations of MESA `26.4.1` across each microphysics, interior, binary, and pulsation domain.

!!! tip "In plain words"
    Each concept page explains one physical layer of a stellar model. Start with stellar structure, then follow the microphysics, binary, or pulsation pages your problem requires.

## Physical domains

| Domain | Core physics | Key models and equations | API reference |
| :--- | :--- | :--- | :--- |
| [Stellar structure](stellar-structure.md) | 1D Lagrangian shell equations | Hydrostatics, energy balance, mesh, HLLC hydrodynamics | [`star`](../reference/api/star.md) |
| [Equations of state](equations-of-state.md) | Helmholtz free energy derivatives | Ideal, `HELM`, `PC`, `Skye`, `OPAL-SCVH`, `FreeEOS`, `CMS` | [`eos`](../reference/api/eos.md) |
| [Opacities and atmospheres](opacities-and-atmospheres.md) | Radiative transport and boundaries | Rosseland `kap`, `op_mono`, `atm` $T(\tau)$, Kurucz `colors` | [`opacity-atm-colors`](../reference/api/opacity-atm-colors.md) |
| [Nuclear burning](nuclear-burning.md) | Reactions, screening, and neutrinos | `chem`, `ionization`, REACLIB `rates`, `net`, Itoh `neu` | [`nuclear`](../reference/api/nuclear.md) |
| [Mixing and rotation](mixing-and-rotation.md) | Turbulent transport and settling | Cox MLT, Kuhfuss TDC, Burgers diffusion, Spruit-Tayler | [`star`](../reference/api/star.md) |
| [Binary evolution](binaries.md) | Mass transfer and orbital torques | Eggleton, Ritter, Kolb, tides, GR, magnetic braking | [`binary`](../reference/api/binary.md) |
| [Asteroseismology](asteroseismology.md) | Pulsation modes and fitting | ADIPLS, GYRE, surface corrections, separation ratios | [`astero`](../reference/api/astero.md) |

## How the physics couples

Microphysics modules ([equations of state](equations-of-state.md), [opacities and atmospheres](opacities-and-atmospheres.md), and [nuclear burning](nuclear-burning.md)) evaluate pressure, opacity, energy rates, and analytic derivatives in every shell. The [stellar structure](stellar-structure.md) and [mixing and rotation](mixing-and-rotation.md) equations combine those local values into coupled boundary-value steps. Surface envelopes then feed [binary evolution](binaries.md) mass transfer and [asteroseismology](asteroseismology.md) pulsation grids.

## Shared conventions and next stops

- Check the [glossary](../reference/glossary.md) and [notation](../reference/notation.md) for CGS units, shell indexing, and variable definitions.
- To study solver mechanics and automatic differentiation, read [how SPYRES works](../how-it-works/index.md).
- To configure controls and run models, see [user guides](../guides/index.md) and the [defaults reference](../reference/defaults.md).
- To inspect verification status against MESA `26.4.1`, check the [progress dashboard](../benchmarks/progress-dashboard.md) and [coverage map](../benchmarks/coverage-map.md).
