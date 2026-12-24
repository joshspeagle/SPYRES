# Toy star v1 (`spyres-next-toy`)

Status: design and first measurements, v0.3.0 lab (`#2221`, package `I0.11` of `#2205`). This page describes the
toy-star test bed of the clean-slate [`spyres` engine](spyres-engine-v030.md): its physics, its baseline algorithms,
the self-converged reference and the observed convergence orders of the baseline.

## 1. Purpose

The Phase 1 prototypes (linear solver, Newton termination, step control, mesh, burning, splitting and diffusion) need
a star whose correct answer is known well enough to measure an error and a convergence order, and which costs seconds,
not hours. The toy star is that star. Every piece of physics is analytic, every piece is written against the
[engine interfaces](spyres-engine-interfaces.md), and every partial derivative is exact, so a prototype can be swapped
in for one component and judged on the same clocks the [drift scorer](drift-scorer-v1.md) uses for real cases.

The toy star is not MESA and is not compared with MESA. Its observables are compared only with its own
**self-converged reference**: the same recipe at a much finer mesh and a much shorter step.

## 2. Code layout

The toy lives in its own crate, `crates/spyres-next-toy`, so the engine crate carries no test-bed physics and the lab
crate stays a driver. The lab's `spyres-lab toy` command depends on it.

| Module | Contents | Engine interface |
| :-- | :-- | :-- |
| `eos` | ideal gas plus radiation | `Eos` provider |
| `opacity` | Kramers plus electron scattering | `Opacity` provider |
| `network` | 9 analytic reactions on 8 species; backward-Euler burn | `Network` provider, `BurnIntegrator` |
| `atm` | grey Eddington boundary with partials through the opacity; zero neutrino losses | `Atmosphere`, `Neutrino` providers |
| `mlt` | Schwarzschild or Ledoux criterion with mixing-length theory | kernel |
| `physics` | Lagrangian hydrostatic structure rows, per-try constants in `prepare_structure`, the network evaluated once per iterate in `prepare_iterate` into engine-owned scratch | `Physics`, `RowContributor` |
| `burn`, `mixing` | split burning and split convective mixing | `BurnCoupling`, `Transport` |
| `mesh` | split and merge before every step, conservative remap with a total-energy error estimate | `Mesh` |
| `time` | backward Euler with MESA-style change limits, controller, Newton policies, Lie splitting | `Integrator`, `Controller`, `Termination`, `Globalization`, `Splitting` |
| `linear` | block-tridiagonal LU (block Thomas) with partial pivoting | `BlockTridiagonalSolver` |
| `recipe` | the recipe `toy-baseline` and its settings `ToyConfig`; no step-size limits or events (the engine's `NoLimits`, `NoEvents`) | `Recipe` |
| `model`, `run` | starting model, evolution, history output | |

Kernels are generic over the engine's `Real` scalar. Evaluated on `Plain` they give values; evaluated on the crate's
forward-mode dual number they give exact partials. Elementary functions go through the math policy only.

## 3. Physics (CGS units)

Constants are CODATA 2018 and IAU 2015 nominal values (`consts.rs`): `G = 6.67430e-8`, `k = 1.380649e-16`,
`m_u = 1.66053906660e-24 g`, `sigma = 5.670374419e-5`, `a = 4 sigma / c`, `M_sun = GM_sun / G` with
`GM_sun = 1.3271244e26`, `R_sun = 6.957e10 cm`, `L_sun = 3.828e33 erg s^-1`, `1 yr = 3.15576e7 s`.

**Composition.** Eight species: `h1`, `he3`, `he4`, `c12`, `n14`, `o16`, `ne20`, `mg24`, with integer mass numbers.
The starting composition is homogeneous, `X = 0.70`, `Z = 0.02`, `Y = 1 - X - Z`, with the metals split C 0.18,
N 0.06, O 0.50, Ne 0.16, Mg 0.10, and then **CN-processed**: all `c12` is turned into `n14` by `c12 + 2 h1 -> n14`
(section 7 explains why).

**Equation of state.** A fully ionised ideal gas plus black-body radiation, `P = rho k T / (mu m_u) + a T^4 / 3` and
`e = 3/2 P_gas / rho + a T^4 / rho`, with `chi_rho = beta`, `chi_T = 4 - 3 beta`, `c_V`, `Gamma_1`, `grad_ad` and
`c_P` in closed form (`eos.rs`). There is no ionisation, degeneracy or Coulomb term.

**Opacity.** `kappa = (K_bf Z + K_ff (1 - Z)) (1 + X) rho T^-3.5 + 0.2 (1 + X)` in `cm^2 g^-1`, with
`K_bf = 4.34e24` (guillotine factor 10) and `K_ff = 3.68e22`.

**Nuclear energy.** Nine reactions with molar rates of the textbook analytic form (`network.rs`): the pp chain as
`3 h1 -> he3` and `2 he3 -> he4 + 2 h1`, the CNO cycle as `4 h1 -> he4` catalysed by `c12 + n14 + o16`, the
branches `c12 + 2 h1 -> n14` and `o16 + 2 h1 -> n14 + he4`, triple alpha, and alpha captures on `c12`, `o16` and
`ne20`. Each conserves the mass number exactly. There is no screening; `Q` values exclude neutrino losses, and the
neutrino provider returns zero. The CNO fit is unphysical above `T = 5e8 K`, where the provider refuses the zone.

**Convection.** Mixing-length theory in the local form of Kippenhahn, Weigert and Weiss (cubic in `zeta`), with
`alpha = 1.8` and the **Ledoux** criterion: a face is convective where `grad_rad > grad_ad + grad_mu / delta`
(`phi = 1` for this EOS). The Schwarzschild criterion (`B = 0`) is available as a setting. The diffusion coefficient
of convective mixing is `D = v_c l / 3`.

**Surface.** Grey Eddington atmosphere, `T^4 = 3/4 T_eff^4 (tau + 2/3)`, with gas pressure
`(1 - Gamma) g tau / kappa` and radiation pressure `a T^4 / 3`, applied at the centre of the outermost cell.

## 4. Baseline algorithms

**Discretisation.** Lagrangian, staggered: cell `k` holds `dm`, `ln rho`, `ln T` and the composition; its outer face
holds `ln r` and `L`. Four rows per zone: radius (cell volume), luminosity (energy equation with backward-Euler
`eps_grav`), hydrostatic equilibrium, and temperature gradient (MLT at the face, with `delta = chi_T / chi_rho` from
the EOS output). Newton solves the structure only; its Jacobian is exact, by the chain rule through the shared
providers' partials. What the solve holds fixed (the start-of-step energy with the post-split composition, `ln mu`,
the face masses) is computed once per try in `prepare_structure`.

**Splitting.** Lie splitting over the whole step, in the order burn, mixing, structure. The burn is backward Euler per
zone at the start-of-step `rho` and `T`; mixing is backward-Euler diffusion with one tridiagonal solve shared by all
species; the structure solve then evaluates `eps_nuc` at its own iterate with the new composition. In the energy
equation the start-of-step energy is re-evaluated with the post-split composition (section 7).

**Step control.** MESA-style change limits mapped onto the engine's error budget, each with tolerance
`dt_coeff * target`: the mean weighted absolute change of the structure unknowns (`varcontrol`, target `1e-3`), the
change of central `h1` and `he4` relative to `max(X, 0.01)` and of `h1` and `he4` absolute elsewhere (target
`0.02`), the Newton remaining error (target `1e-5`, iteration stopping at a tenth of it), and the remap's relative
change of total energy (target `1e-3`; in the `c = 1` runs to the TAMS it peaked at `1.5e-4`, a ratio of 0.15, so it
never set the step). The controller proposes `dt * min(2, 0.9 / ratio)`, never rejects a converged step (as MESA with
its hard limits off), and halves the step after a failed solve, up to 12 tries.

**Mesh.** Before every step each cell gets a size `max(|dlnP|/0.1, |dlnT|/0.05, |d(r/R)|/0.02,
min(max(|dX_h1|, |dX_he4|)/0.01, dm/(1e-3 M)), dm/(0.01 M)) / mesh_coeff`; cells of size above 1 are halved and
adjacent pairs whose sizes sum below 1/2 merge. The remap reconstructs `1/rho` and `e` linearly with minmod slopes and
copies composition; it conserves mass, species masses, volume and internal energy to rounding, and returns the change
of total energy `|Delta E| / (E_int + |E_grav|)`, with the gravitational energy from the trapezoid rule in mass at the
faces, as its error estimate.

**Starting model.** An `n = 3` polytrope (`R = R_sun (M/M_sun)^0.65`) with face luminosities that satisfy the
radiative temperature-gradient rows, relaxed with frozen composition by backward Euler with growing steps until the
step exceeds 100 Kelvin-Helmholtz times and `|L / L_nuc - 1| < 1e-5`. Above 1.5 Msun the model is reached by mass
continuation (cell masses scaled by at most 1.15 per round, homologous guesses, relaxed after each round). At the final
mass, `he3` is given the abundance the pp chain builds up from zero in `1e7` yr at the model's density and temperature,
`Y_3 = Y_eq tanh(t / tau)`, with its mass taken from `h1`, and the model is relaxed once more.

**Run.** From the relaxed model (age zero, first step `1e-6` of `1e10 yr (M/M_sun)^-2.5`) to the first step with
central `h1 <= 1e-4` (the TAMS). A full run continues to `1.1 t_TAMS`, or stops earlier after the TAMS when central
`he4 <= 1e-3`; convergence runs stop at the TAMS. A history row is written every step in the six-line MESA layout
(`LOGS/history.data`), with `run.json` beside it.

## 5. Running it

```text
spyres-lab toy run --mass 1.3 --out DIR [--mesh-coeff C] [--dt-coeff C] [--stop tams|tams+10]
spyres-lab toy converge --mass 16 --out DIR [--coeffs 1,0.5,0.25,0.125] [--axis both|mesh|dt]
python -m spyres.lab.drift extract --spec benchmarks/v030/toy/toy_1.3M.toml --run DIR
python scripts/lab/toy_convergence.py --note benchmarks/v030/toy/toy_16M.toml --ladder DIR
```

Each run writes `run_started` and `run_finished` rows to the experiment ledger under the registration
`lab-toy/convergence`, with the engine's cost counters, wall time, peak RSS and the native clocks. The notes in
`benchmarks/v030/toy/` list the toy clocks (central `h1` = 0.5 and `1e-4`) and observables for the drift extractor;
they are not pinned science targets.

## 6. Self-converged reference and observed orders

The reference of each star is the finest rung of a ladder that refines the mesh and the step together: every run of
the ladder uses `mesh_coeff = dt_coeff = c` for `c = 1, 1/2, 1/4, 1/8`, from the same starting model, and stops at
the TAMS. All runs are strict-mode (`Exact` policy), single-threaded. The extracted values come from the drift scorer's
extractor (`spyres.lab.drift`) on the notes in `benchmarks/v030/toy/`, and the table from
`scripts/lab/toy_convergence.py`.

| Star | Rung | Steps | Cells at TAMS | Wall time (s) |
| :-- | :-- | --: | --: | --: |
| 1.3 Msun | `c = 1` (baseline) | 1057 | 667 | 5.9 |
| 1.3 Msun | `c = 1/8` (reference) | 10175 | 5046 | 416 |
| 16 Msun | `c = 1` (baseline) | 2553 | 629 | 14.9 |
| 16 Msun | `c = 1/8` (reference) | 24648 | 4785 | 929 |

These measurements predate the interface amendments of `#2220`. After them the `c = 1` runs to the TAMS were rerun:
step, try and Newton-iteration counts and the final zone count are unchanged, and the observables of the table below
moved by at most `2e-13` relative (round-off from `delta` now taken from the EOS output and from the tolerances
rescaled by the new remap share). The finer rungs were not rerun.

Cost grows by a factor of about 4 per halving (2 from cells, 2 from steps), so each reference is about 70 baseline
runs. The full baselines to `1.1 t_TAMS` (or helium exhaustion for 16 Msun, at `1.07 t_TAMS`) take 1194 steps and
6.7 s, and 9350 steps and 54.5 s.

**Observed orders.** `p_R` is the three-point Richardson order of the three finest rungs,
`log2((Q_{1/2} - Q_{1/4}) / (Q_{1/4} - Q_{1/8}))`. The error of the baseline is its distance from the reference, and the
reference error is the Richardson estimate `|Q_{1/4} - Q_{1/8}| / (2^p_R - 1)`. The range is the order of the two
coarsest rungs when the reference is moved by plus or minus its error estimate, a measure of how much the order
depends on the unconverged reference.

| Observable | 1.3 Msun reference | baseline error | `p_R` | range | 16 Msun reference | baseline error | `p_R` | range |
| :-- | --: | --: | --: | :-- | --: | --: | --: | :-- |
| age at `X_c = 0.5` (yr) | 1.1096e9 | 8.2e7 (7.4%) | 1.18 | 1.14 to 1.57 | 4.2594e6 | 5.9e4 (1.4%) | 1.06 | 1.06 to 1.59 |
| `log L` at `X_c = 0.5` | 0.49368 | 5.0e-3 | 1.28 | 1.21 to 1.58 | 4.53951 | 1.0e-3 | 0.82 | 0.84 to 1.70 |
| `log Teff` at `X_c = 0.5` | 3.88312 | 5.8e-4 | 1.65 | 1.64 to 1.87 | 4.52968 | 2.0e-4 | 1.32 | 1.60 to 1.99 |
| core mass at `X_c = 0.5` (Msun) | 0.04978 | 6.7e-3 | 1.90 | 1.30 to 1.44 | 5.94494 | 1.1e-4 | 1.49 | 1.72 to 2.02 |
| age at TAMS (yr) | 2.7815e9 | 1.3e8 (4.6%) | 1.53 | 1.05 to 1.27 | 9.5351e6 | 1.5e5 (1.5%) | 1.03 | 1.07 to 1.63 |
| `log L` at TAMS | 0.70003 | 2.0e-2 | 1.67 | 1.06 to 1.23 | 4.78601 | 4.9e-3 | 0.73 | 0.88 to 2.04 |
| `log Teff` at TAMS | 3.90116 | 1.6e-3 | 1.55 | 1.16 to 1.39 | 4.51271 | 3.0e-4 | 0.33 | -0.86 to 0.50 |

The baseline converges to its reference at first order or a little better on every clock observable, as expected of
backward Euler in time and of a mesh whose cell sizes scale with `mesh_coeff`. The orders are measured on three to four
rungs and carry an uncertainty of about plus or minus 0.3 (the spread between `p_R` and the range); orders above 1.5
should not be read as second order, since the finest rungs are still short of the asymptotic range. The one weak entry
is `log Teff` at TAMS for 16 Msun (`p_R = 0.33`): its errors fall by a factor of only 2.2 per halving over the coarse
rungs and the reference is not converged to better than about `2e-4` dex, which is the same size as the baseline error.

**Mesh against step.** Refining one axis at a time (three rungs each, other coefficient 1) shows that the mesh error
dominates. Mesh refinement alone moves the 1.3 Msun TAMS age by `1.2e8` yr from `c = 1` to `1/4`, at an apparent order of
1.4 to 1.8; step refinement alone at the baseline mesh moves it by less than `2e7` yr, not monotonically, and leaves the
core mass unchanged to five digits, because at a fixed mesh the Ledoux boundary stays on the same face (section 7). For
16 Msun both axes contribute: the TAMS age moves by `7.4e4` yr with the mesh and `5.8e4` yr with the step, each at an
apparent order of about 1.6.

**Core mass.** The 16 Msun convective core recedes smoothly and its mass at `X_c = 0.5` converges at order 1.5 to 2. The
1.3 Msun core mass converges too, but through a boundary that jumps between faces rather than moving (section 7): its
error is dominated by where the mesh happens to place the face at the composition step, and its order should not be
relied on. The maximum core mass over the main sequence, in the notes as a further observable, equals the value at
`X_c = 0.5` in both stars to six digits and adds nothing here.

## 7. Choices forced by the physics

**Ledoux, not Schwarzschild.** With the Schwarzschild criterion the composition gradient left by a receding or
growing core is convectively unstable in patches. Each patch that switches on mixes a cell of different composition
into its neighbours in a time far shorter than any step, a structural jump that does not shrink with the step. A
controller that rejects tries on that jump drives the step towards zero. Measured on 2026-12-24 with the baseline
controller, which never rejects a converged try, both stars reach the TAMS with Schwarzschild: the 16 Msun star in
2660 steps without a rejected try, the 1.3 Msun star in 1606. With a rejection threshold of one, the 16 Msun star of the
base branch stops at `X_c = 0.30` after twelve rejected tries; with the engine's stall rule, which records the time
estimate as a model approximation once it stops shrinking with the step, it reaches the TAMS with five such steps
recorded. An earlier statement on this page, that the 16 Msun star does not get past `X_c = 0.04`, could not be
reproduced. The Ledoux criterion keeps the gradient region stable, which is also how MESA cases treat it unless they add
semiconvection.

**CN-processed start.** Starting with solar `c12`, its burning at 50 times the CNO-cycle rate creates a large transient
core that recedes within a few million years and leaves a composition step that the later core engulfs again cell by
cell.

**Helium-3 burn-in.** With no `he3` at the start, the pp chain releases half its energy, the burning is more
concentrated towards the centre than in equilibrium, and the 1.3 Msun core starts at about 0.2 Msun and recedes to
0.06 Msun within 4 Myr as `he3` builds up. The burn-in removes that part of the transient (the core then starts near
0.10 Msun); a smaller recession over the first few million years remains.

**The Ledoux boundary at a composition step.** Once the core has receded, the face at its edge separates mixed core
material from the slightly hydrogen-richer cell outside. A one-face difference makes the composition term
`B = Delta ln mu / (Delta ln P delta)` grow as the cells shrink, so the boundary stays on that face while the core
burns, and where it stays depends on the mesh. The 1.3 Msun core mass is then constant to five digits for a billion
years, and it converges erratically under refinement (section 6). This is the known ill-posedness of a discretised
Ledoux criterion at a discontinuity; a regularised composition term or a semiconvection model would be needed for a
well-posed core mass.

**Mean absolute change for `varcontrol`, no rejection.** A single cell whose composition jumps changes its structure
by a few percent at any step. An RMS change lets that one cell set the step; the mean weighs it by its share of the
unknowns, as MESA's `varcontrol` sum does.

**Start-of-step energy with the new composition.** With the old composition, a finite composition change in a cell
enters `eps_grav` as `Delta e / dt` and makes short steps unsolvable.

**Composition floor on the mesh.** Mass fractions are copied into both halves of a split cell, so splitting never
narrows a jump between two cells. Without the `1e-3 M` floor a jump was split without end, down to cells of
`1e-11 M`.

## 8. Not yet done

The engine misfits found while writing the toy were settled by the interface amendments of `#2220`
([interfaces RFC](spyres-engine-interfaces.md) §14), with two left in the toy itself. The MESA-style change limits
(`varcontrol` and the abundance limit) still sit in the error budget instead of a `TimestepLimits` component: as a
limit computed from the start and end of the step, the abundance limit would also count the change made by mixing,
which changes the baseline's step control, so the move waits for `P-TIME`. Split mixing does not yet report the
structure jump it causes as a splitting error; with the engine's stall rule that is a recipe change for `P-SPLIT`. The
structure rows call the grey boundary directly instead of the atmosphere provider, because they apply it at the centre
of the outermost cell, where `tau` depends on the opacity and the provider has no `tau` input. The remap's EOS work is
not counted. Sensitivities of the burn are refused (`MicroError::Unsupported`). Nothing here is compared with MESA.
