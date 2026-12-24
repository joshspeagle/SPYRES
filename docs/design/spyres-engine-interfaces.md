# The `spyres` engine interfaces (RFC, v0.3.0)

Status: request for comments, `I0.10` (`#2220`, part of `#2205`). This page fixes the component interfaces of the
`spyres` engine described in [the engine design](spyres-engine-v030.md). The interfaces exist as compiling Rust stubs
in `spyres-next-num` and `spyres-next-engine` on the lab branch, with a no-op recipe that drives every trait through
the step driver. Once the project lead approves this RFC, an interface changes only through an amendment to it. The
page records decisions and their reasons; it states no measured result.

## 1. Layering

| Layer | Crate (now) | Contents | Depends on |
| :-- | :-- | :-- | :-- |
| Numerics | `spyres-next-num` | arithmetic setting and `MathPolicy` (`Exact`, `Fast`), the `Real` scalar trait and its axes, block-tridiagonal matrix and `BlockTridiagonalSolver`, `CostCounters` | frozen `spyres-math`, for its round-to-nearest `crlibm` routines only |
| Engine | `spyres-next-engine` | state and layout, microphysics provider traits, kernel shape, Newton-system assembly, every component trait, the recipe, dials, error budget, confidence report, extras, errors, the step driver | `spyres-next-num` |
| Lab | `spyres-next-lab` | ledger, capture and replay, toy star, timing | engine, read-only frozen crates |

Each engine module maps one to one onto a crate of the planned layout, so splitting is a move, not a redesign:

| Module of `spyres-next-engine` | Planned crate | Phase 1 prototype |
| :-- | :-- | :-- |
| `state` | `spyres-next-state` | common core v0; captured states load here (`I0.9`) |
| `micro` (traits, `Cached`, `Shadow`) | `spyres-next-micro`, which also holds the oracle adapters | `P-KERN`, `P-BURN`, `P-DIFF` |
| `kernel`, `physics` | `spyres-next-phys` | common core v0, `P-KERN` |
| `newton`, `time` | `spyres-next-integrate` | `P-NEWTON`, `P-TIME` |
| `mesh` | `spyres-next-mesh` | `P-MESH` |
| `burn` | `spyres-next-burn` | `P-BURN`, `P-GPU` |
| `transport`, `split` | `spyres-next-transport` | `P-SPLIT`, `P-DIFF` |
| `assembly`, `recipe`, `dial`, `budget`, `extras`, `engine`, `error` | `spyres-next-engine` | `I0.11`, `P-TIME`, `#2207` |
| `linear` (in `spyres-next-num`) | `spyres-next-linalg` | `P-LIN`, `P-GPU` |

Deferred crates: `spyres-next-state`, `-micro`, `-phys`, `-linalg`, `-integrate`, `-mesh`, `-burn`, `-transport`,
`-binary`, `-gpu-sys` and `-gpu`. None is needed to state an interface, and creating them before any implementation
would only add manifests to keep in step (open question Q1).

## 2. The engine type and the recipe

```rust
pub struct Engine<P: MathPolicy, R: Recipe<P>, E: Extras> { /* ... */ }

pub trait Recipe<P: MathPolicy> {
    const NAME: &'static str;
    type Eos: Eos<P>;               type Opacity: Opacity<P>;     type Neutrino: Neutrino<P>;
    type Physics: Physics<P>;       type Mesh: Mesh;
    type Integrator: Integrator;    type Controller: Controller;  type Events: EventLocator;
    type Linear: BlockTridiagonalSolver;                          type Newton: Newton<Self::Linear>;
    type Splitting: Splitting;      type Burn: BurnCoupling<P>;   type Transport: Transport<P>;
}
```

Every component trait has `Component` as a supertrait: a name for the run record, the highest fidelity the
implementation may run at, and the error sources it estimates. `Engine::new` refuses to start when the run's fidelity
exceeds a component's, when an estimated source has no share of the error budget, when the state is inconsistent, or
when the species list does not match the state.

The arithmetic setting is a run-time value but the policy is a type. `with_policy(arithmetic, run)` is the one place
the value becomes a type, at the top of a run; below it everything is monomorphised.

## 3. State, layout and units

All quantities are CGS. Zone `k = 0` is the surface and `k = n_zones - 1` the centre. Cell quantities are cell
averages; face quantities sit at the outer face of their cell. Logarithms are natural.

| Field | Location | Units |
| :-- | :-- | :-- |
| `dm` | cell | g (canonical; total and exterior masses are reconstructed with compensated sums) |
| `ln_rho`, `ln_t` | cell | ln(g cm^-3), ln(K) |
| `ln_r`, `lum`, `vel` (optional) | outer face | ln(cm), erg s^-1, cm s^-1 |
| `omega` (optional) | zone | rad s^-1 |
| `x` | cell, species-major (`x[s * n_zones + k]`) | mass fraction |
| `age`, `dt`, `model_number` | scalar | s, s, count |

Derived microphysics (`Derived`) is stored apart from the state with a version stamp per zone. The state sits in a
double buffer: tries write into the trial copy, a retry resets it in place, acceptance swaps.

The Newton unknowns follow a `Layout` built from the recipe. Each row contributor declares the unknown classes it owns
(structure variables, in-Newton mesh unknowns, `omega`, mass fractions); the layout orders them canonically and pads
the block to the size the linear solver asks for, with identity rows on the padding. The unknown vector is zone-major,
and Jacobian blocks are column-major within a block (element `(i, j)` of zone `k` at `(k * n + j) * n + i`), with
`lower[k] = dF(k)/dx(k-1)` and `upper[k] = dF(k)/dx(k+1)`. A structure-only system, structure plus mesh, and
structure plus composition run through the same code.

## 4. Numerics axes

- **Math policy.** `MathPolicy` is a zero-sized type with `exp`, `ln`, `log10`, `pow`, `sqrt` and `mul_add`. `Exact`
  calls the correctly rounded, round-to-nearest `crlibm` transcriptions directly, never the frozen engine's
  mode-dependent wrappers, and never fuses. `Fast` currently equals `Exact`; see Q2.
- **Value type.** `f64` everywhere. Long sums whose rounding matters use an `Accumulator` (plain `f64` now; the
  double-double accumulator for network `dY/dt` comes with `P-BURN`).
- **Derivative carrier.** Kernels are written against `Real`, which carries its policy as an associated type and
  compares through masks (`lt`, `select`) so that a kernel never branches on a value. `Carrier` adds a fixed number
  of partials. Only `Plain<P>` exists; `Dual<R, N>`, `Stencil<R, B>` and `Lanes<R, W>` are `P-KERN` deliverables
  that implement these traits without changing them.

## 5. Microphysics providers

One generic trait carries the contract; each module is an alias with fixed input and output types.

```rust
pub trait Provider<P: MathPolicy>: Send + Sync {
    type Input; type Output: BatchOutput; type Hints: Default + Send;
    fn name(&self) -> &'static str;
    fn kind(&self) -> ProviderKind;          // Oracle, Native, Cached, Shadow
    fn max_fidelity(&self) -> Fidelity { Fidelity::Full }
    fn eval_batch(&self, input: &Self::Input, out: &mut Self::Output,
                  hints: &mut Self::Hints, work: &mut CostCounters) -> Result<(), MicroError>;
}
```

`Eos`, `Opacity`, `Neutrino`, `Rates` and `Network` take a `ThermoBatch` (structure-of-arrays `ln_rho`, `ln_t`,
`abar`, `zbar` and species-major mass fractions); `DiffusionCoeffs` takes a `ThermoBatch` of face values;
`Atmosphere` takes surface scalars. Outputs carry values with partials in `ln rho` and `ln T`; composition partials
enter by explicit chain rule. The contract: fill every entry or return an error; report an out-of-domain zone as
`MicroError::OutOfDomain` and never fall back silently; treat hints as speed only; count evaluated zones; give
results independent of batch boundaries and thread count.

`Cached<T>` (a pass-through stub until the version-keyed cache lands) and `Shadow<A, B>` wrap any provider. `Shadow`
runs the primary, samples an `Exact` oracle with the same input and output types, and fails with
`ShadowDivergence` above a bound pinned before the run. The shared providers (EOS, opacity, neutrinos) are recipe
types because several components read them; rates, network, atmosphere and diffusion coefficients are type
parameters of the one component that uses each.

Oracle adapters over the frozen leaf crates are not written here. Depending on `spyres-eos`, `spyres-kap`,
`spyres-net` and `spyres-rates` pulls about 90 thousand lines of frozen code into every build of the engine crate;
the adapters belong in `spyres-next-micro`, the one crate besides `spyres-next-num` allowed frozen dependencies.

## 6. Data flow of one step

```text
start_step hook
mesh.plan -> Some(plan)? -> mesh.remap(current -> trial), accept, newton.invalidate()
physics.prepare(current)        regime tags, convective boundaries, lagged terms
burn.prepare(current)           per-zone regimes (inert, coupled, condensed, split)
for each try:
    reset trial from current
    for stage in splitting.stages():
        Transport -> transport.split_step(trial, fraction * dt)
        Burn      -> burn.split_step(trial, fraction * dt)
        Structure -> for each integrator stage:
                         newton.solve(StageSystem, linear, x)
                         StageSystem.residual(x): scatter x into trial, refresh EOS/kap/neu,
                             zero f, add rows of physics, transport (if in Newton), mesh, burn
                         StageSystem.jacobian(x): the same, into the block-tridiagonal matrix
                     integrator.estimate(stage history)
    estimates of splitting, transport, burn, mesh
    budget.assess(all estimates) -> controller.decide -> accept or reject
    event inside the step? retry with the step shortened to land on it
    check_model hook: continue, reject or terminate
    accept: age, model number, next dt (capped by the rails), swap buffers
```

A solve failure goes to `controller.on_failure` for a retry step; any other error aborts the step. A try limit and a
minimum step end the run with an error, never with a relaxed tolerance.

## 7. Solvers, time and splitting

- **Linear** (`P-LIN`). `BlockTridiagonalSolver` splits `factor` (returning a caller-owned factorization) from
  `solve`, so the Newton solver decides on chord iterations and reuse across stages and steps. Under `exact` both are
  bit-identical for every thread count: a parallel variant partitions by zone count, never by thread count.
- **Newton** (`P-NEWTON`). `Newton<L>` is generic over the linear solver so it can hold `L::Factor`.
  `ModularNewton<L, T, U, G>` is the shared loop; `P-NEWTON` varies its three policies: `Termination` (stop on the
  remaining error against the Newton share of the budget), `ReusePolicy` (when to refresh the Jacobian and factor)
  and `Globalization` (trust region, composition projection). Every arm runs the same loop, which keeps engineering
  equal across arms.
- **Time** (`P-TIME`). `Integrator` gives per-stage coefficients of the time derivative (`end`, `alpha`, `beta`
  weights of history points, `theta` weight of the start-of-step rate), its order, the error-norm weights, and the
  embedded error estimate. `Controller` turns the budget assessment into the next step; `Rails` (MESA's limits) cap
  it. `EventLocator` finds the earliest event inside a try.
- **Mesh** (`P-MESH`). `Mesh` plans and remaps (conserving mass, species masses, energy and angular momentum to
  round-off) and may add in-Newton unknowns as a row contributor.
- **Splitting, transport, burning** (`P-SPLIT`, `P-DIFF`, `P-BURN`). `Splitting` lists operator stages with their
  step fractions (monolithic, Lie, Strang). `Transport` runs in Newton or split with a `Corrector` (none, SDC, coupled
  set). `BurnCoupling` tags zones through a `RegimePolicy` and implements the coupled, condensed and split arms over
  one `BurnIntegrator`.
- **GPU** (`P-GPU`). No trait of its own: a GPU arm implements `BurnIntegrator` (batched burns) or
  `BlockTridiagonalSolver` (batched `f32` chord factors) behind the safe `spyres-next-gpu` crate.

## 8. Dials, error budget and confidence

`SpeedPreset` maps to `Dials { accuracy, fidelity }` as in the design (`full` to `(1, full)`, `balanced` to
`(2, full)`, `fast` to `(4, reduced)`, `sketch` to `(8, low)`; calibrated under `#2207`). `ErrorBudget` holds a total
tolerance `base * accuracy` and a share per `ErrorSource` (time, Newton, inner solve, split, lag, burn, cache, remap,
mesh), with shares summing to one. A try is within budget when every source's estimate is within its share; the
assessment reports the limiting source. A non-zero estimate from a source without a share rejects the try.
`ConfidenceReport` holds per-phase records: largest budget ratio, flag, active model approximations, fallback count.

## 9. Errors and counters

Errors are typed enums (`MicroError`, `LinearError`, `SolveError`, `ConfigError`, `EngineError`). No component clamps
a state, substitutes a default or falls back to another model without an error or a counted, reported fallback.

Every call that does work takes `&mut CostCounters` and counts its own work: the engine counts steps and tries, the
Newton solver iterations, zone-iterations, residuals and Jacobians, the linear solver factorizations and solves,
providers their evaluated zones (a cache hit is not an evaluation), the burn integrator its substeps. The no-op test
checks every counter against its exact expected value.

## 10. How a prototype swaps in

1. Implement the trait for the arm, in the crate that owns it.
2. Define a recipe type that differs from the baseline in that one associated type.
3. Run both through the same harness: counters, budget assessment and confidence report come out in the same shape,
   and the experiment ledger records the recipe name.

For example, `P-NEWTON` defines `type Newton = ModularNewton<L, RemainingError, Chord, TrustRegion>` against a
baseline with MESA's schedule; nothing else in the recipe changes.

## 11. Decisions

| Decision | Reason | Rejected |
| :-- | :-- | :-- |
| Static recipe trait, generic over the policy (`Recipe<P>`) | no virtual calls in zone loops; one recipe yields both arithmetic engines | `dyn` components (blocks inlining and vectorisation); the policy as an associated type (two recipe types per method) |
| One generic `Provider` trait with aliases | `Cached`, `Shadow` and later wrappers are written once | one trait per module (each wrapper written seven times) |
| Owned structure-of-arrays batch inputs, gathered by the caller | no lifetimes in associated types; matches the gather-into-chunks driver | borrowed views through generic associated types (higher-ranked equality bounds, harder to implement) |
| Row contributions additive at whole-system level; the derivative carrier is internal to the component | the carrier choice is open until `P-KERN`; composition rows receive terms from several components | a per-zone kernel trait at the assembly boundary (fixes the carrier now) |
| `factor` and `solve` separate, caller owns the factor; one concrete `LinearError` | chord iterations and reuse need a held factor; one error type avoids conversions at every call | a single `factor_and_solve` (the `I0.1` skeleton); an associated error type |
| One shared Newton loop with three policy traits | arms differ only in policy, so engineering stays equal across arms | one Newton type per arm |
| `&mut CostCounters` passed to every call; the doer counts | one concrete type, no extra generic; counts stay right when a cache or wrapper is inserted | a counter-sink trait parameter; counting at the engine (miscounts cache hits) |
| Budget rule: largest ratio of estimate to share | names the limiting source; with shares summing to one it bounds the sum of estimates | a single summed ratio (hides which source limits the step) |
| Fidelity and budget shares checked at construction | a refused configuration never starts | checks inside the step |
| Surface-first zone index | captured frozen states and Jacobians map index for index; history and profile writers keep their order | centre-first (the order of most textbooks, but every capture would be reversed) |
| `Exact` through round-to-nearest `crlibm` routines | correctly rounded and independent of the frozen global mode; the `spyres` engine is not compared with MESA bit for bit, so MESA's mixed rounding directions are not needed | the frozen mode-dependent wrappers (global state; `exp` rounds down) |
| Error-norm weights owned by the integrator | Newton termination and the time estimate share one norm | weights owned by Newton or by the physics |

## 12. Open questions for the project lead

**Q1. When to split the engine crate.** Options: (a) now, empty crates per the plan; (b) when the common core v0
starts, before any lane writes implementation code; (c) only where compile time demands it. Recommendation: (b). Lanes
own crates, and the split is a file move while the modules hold only traits.

**Q2. Where the `fast` policy's lint carve-out lives.** The governance test in the frozen `spyres-math` crate rejects
any suppression of the `disallowed_methods` lint anywhere under `crates/` outside `spyres-math`, and the freeze
forbids editing that test, although the design places the carve-out in `spyres-next-num`. Options: (a) an approved
exception amending the frozen governance test to exempt one file of `spyres-next-num`; (b) a crate-local
`clippy.toml` in `spyres-next-num` (works, but evades the test's intent); (c) write fast elementary functions as
vectorised polynomials in plain arithmetic, which needs no platform call and no carve-out, and leave only fused
multiply-add for (a). Recommendation: (c) now, (a) for fused multiply-add only if `P-KERN` shows it matters. Until
then `Fast` gives the same results as `Exact`.

**Q3. Oracle providers and the frozen numerics mode.** The frozen leaf crates read a process-wide mode, which defaults
to strict, and the governance tests confine mode switches to dedicated test binaries. Options: (a) oracles implement
`Provider<Exact>` only, rely on the default strict mode, and serve `Fast` recipes only through `Shadow`; (b) oracles
implement both policies and document that their output ignores the policy. Recommendation: (a); it keeps an oracle's
meaning fixed.

**Q4. Who drives microphysics evaluation.** The driver now evaluates the shared providers on the whole star at each
iterate. Options: (a) the engine drives fixed-size zone chunks (size set by zone count, not thread count) through
providers, then faces, then rows, in one fused pass; (b) the physics component drives evaluation itself. Recommendation:
(a), with the chunk size and fusion measured by `P-KERN`; the provider and contributor traits already support it.

**Q5. Composition partials in provider outputs.** Outputs carry partials in `ln rho` and `ln T` only. Coupled
composition (structure plus composition layouts) needs partials in `abar`, `zbar` or the mass fractions. Options:
add `d_abar` and `d_zbar` to `Field`; or a separate composition-partials output requested per batch. Recommendation:
decide with `P-KERN` and the first coupled-composition arm; the second option costs nothing for structure-only
layouts.

**Q6. Bordered systems.** Binary mass transfer adds global unknowns. Options: a `solve_bordered` method on
`BlockTridiagonalSolver`; or a `Bordered<S>` wrapper over any solver using two solves and a Schur complement.
Recommendation: the wrapper, added with `spyres-next-binary`.

**Q7. Where time-step rails come from.** `Rails` are static settings now; MESA's limits depend on the change over the
last step. Options: a separate `TimestepLimits` component in the recipe; or part of the controller. Recommendation: a
separate component, so the error-controlled and MESA-style controllers see the same rails in attribution runs.

**Q8. Extras coverage.** The stub `Extras` trait has one per-zone hook, two step hooks and declared writes; the
`v0.2.0` contract (`#2002`) has about twenty hooks. Recommendation: generate the full trait from the migration map's
hook rows in the common core, keeping the three hook classes fixed here.

**Q9. Shadow sampling under parallel chunks.** `Shadow` samples by call count, which is deterministic only for a
serial call order. Recommendation: key sampling on (model number, chunk index) before chunks run in parallel.

**Q10. Recipe width.** The recipe has thirteen associated types. Options: keep it flat; or group into sub-recipes
(solver, time, operators). Recommendation: keep it flat until the bake-offs show which groups change together.

## 13. Not yet done

The stubs allocate work arrays per solve and per residual, cache nothing, and use the whole star as one batch;
workspaces and chunked passes come with the common core. No component other than the no-op test recipe exists, and
nothing here is measured.
