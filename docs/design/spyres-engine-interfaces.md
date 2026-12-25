# The `spyres` engine interfaces (RFC, v0.3.0)

Status: approved by the project lead on 2026-12-24, question by question, together with the twelve changes the toy star
suggested (`I0.10`, `#2220`, part of `#2205`). This page fixes the component interfaces of the `spyres` engine
described in [the engine design](spyres-engine-v030.md). The interfaces exist as compiling Rust stubs in
`spyres-next-num` and `spyres-next-engine` on the lab branch, with a no-op recipe that drives every trait through the
step driver, and the [toy star](toy-star-v1.md) implements them with analytic physics. From now on an interface changes
only by an amendment to this page, recorded in §14. The page records decisions and their reasons; it states no
measured result.

## 1. Layering

| Layer | Crate (now) | Contents | Depends on |
| :-- | :-- | :-- | :-- |
| Numerics | `spyres-next-num` | arithmetic setting and `MathPolicy` (`Exact`, `Fast`), the `Real` scalar trait and its axes, block-tridiagonal matrix and `BlockTridiagonalSolver`, `CostCounters` | frozen `spyres-math`, for its round-to-nearest `crlibm` routines only |
| Engine | `spyres-next-engine` | state and layout, microphysics provider traits, kernel shape, Newton-system assembly, every component trait, the recipe, dials, error budget, confidence report, extras, errors, the step driver | `spyres-next-num` |
| Toy star | `spyres-next-toy` | analytic test-bed physics on the engine traits | engine, numerics |
| Lab | `spyres-next-lab` | ledger, capture and replay, timing, the toy-star command | engine, toy star, read-only frozen crates |

Each engine module maps one to one onto a crate of the planned layout, so splitting is a move, not a redesign:

| Module of `spyres-next-engine` | Planned crate | Phase 1 prototype |
| :-- | :-- | :-- |
| `state` | `-state` | common core v0; captured states load here (`I0.9`) |
| `micro` (traits, `Cached`, `Shadow`) | `-micro`, which also holds the oracle adapters | `P-KERN`, `P-BURN`, `P-DIFF` |
| `kernel`, `physics` | `-phys` | common core v0, `P-KERN` |
| `newton`, `time` | `-integrate` | `P-NEWTON`, `P-TIME` |
| `mesh` | `-mesh` | `P-MESH` |
| `burn` | `-burn` | `P-BURN`, `P-GPU` |
| `transport`, `split` | `-transport` | `P-SPLIT`, `P-DIFF` |
| `assembly`, `recipe`, `dial`, `budget`, `extras`, `engine`, `error` | `-engine` | `I0.11`, `P-TIME`, `#2207` |
| `linear` (in `spyres-next-num`) | `-linalg` | `P-LIN`, `P-GPU` |

The split happens when the common core starts, after a crate rename (decision Q1): once the frozen engine's crates are
renamed `spyres-mesa-*` after the `v0.2.0` tag, the new crates take the plain `spyres-*` names, and the engine crate
splits straight into the final names above. Until then every new crate keeps the `spyres-next-*` placeholder prefix,
and the deferred crates (`-state`, `-micro`, `-phys`, `-linalg`, `-integrate`, `-mesh`, `-burn`, `-transport`,
`-binary`, `-gpu-sys`, `-gpu`) are not created.

## 2. The engine type, the recipe and the run settings

```rust
pub struct Engine<P: MathPolicy, R: Recipe<P>, E: Extras> { /* ... */ }

pub trait Recipe<P: MathPolicy> {
    const NAME: &'static str;
    type Eos: Eos<P>;               type Opacity: Opacity<P>;     type Neutrino: Neutrino<P>;
    type Physics: Physics<P>;       type Mesh: Mesh<P>;           type Integrator: Integrator;
    type Controller: Controller;    type Limits: TimestepLimits<P>;
    type Events: EventLocator;      type Linear: BlockTridiagonalSolver;
    type Newton: Newton<Self::Linear>;                            type Splitting: Splitting;
    type Burn: BurnCoupling<P>;     type Transport: Transport<P>;
}
```

The recipe is one flat list of fourteen slots (decision Q10). Every component trait has `Component` as a supertrait:
a name for the run record, the highest fidelity the implementation may run at, and the error sources it estimates.
`Engine::new` refuses to start when the run's fidelity exceeds a component's, when an estimated source has no share of
the error budget, when the state is inconsistent, or when the species list does not match the state.

A `spyres`-engine run records four settings ([engine design](spyres-engine-v030.md) §4): `engine` (`mesa-26.4.1`,
`spyres`), `arithmetic` (`exact`, `fast`), `backend` (`rust`, `jax`, `auto`) and the speed `preset` (`full`,
`balanced`, `approximate`, `sketch`). The arithmetic setting is independent of the preset. It is a run-time value but
the policy is a type: `with_policy(arithmetic, run)` is the one place the value becomes a type, at the top of a run;
below it everything is monomorphised. The `spyres` engine defaults to `fast` arithmetic once the shadow and
error-budget evidence supports it, and the `mesa-26.4.1` engine to `exact`; `mesa-26.4.1` with `fast` is allowed with a
warning. The `Arithmetic` type's own default stays `Exact`, the safe value for any caller that does not resolve a run.

## 3. State, layout and units

All quantities are CGS. Zone `k = 0` is the surface and `k = n_zones - 1` the centre. Cell quantities are cell
averages; face quantities sit at the outer face of their cell. Logarithms are natural.

| Field | Location | Units |
| :-- | :-- | :-- |
| `dm` | cell | g (canonical; total and exterior masses are reconstructed with compensated sums) |
| `ln_rho`, `ln_t` | cell | ln(g cm^-3), ln(K) |
| `ln_r`, `lum`, `vel` (optional) | outer face | ln(cm), erg s^-1, cm s^-1 |
| `j_rot` (optional) | cell | cm^2 s^-1 |
| `x` | cell, species-major (`x[s * n_zones + k]`) | mass fraction |
| `age`, `dt`, `model_number` | scalar | s, s, count |
| `inner` | inner face of the innermost cell | g, cm, erg s^-1 |
| `fields` | cell, one list per component field | as the owner documents |

Rotation is carried as specific angular momentum `j_rot`, which transport and the remap conserve; the angular velocity
is derived from it (`State::omega`, with the thin-shell moment of inertia until the rotation prototype chooses).
`inner` holds the mass, radius and luminosity inside the innermost cell: zero at a true centre, the core's values when
an inert core is cut out. `fields` holds per-zone fields that components own (a lagged convective speed, an extras
history variable), each with a name, an owner and a remap policy: `Conserved` (mass-weighted averages, conserved by
the remap), `Intensive` (interpolated) or `Lagged` (carried as intensive, recomputed at the next step). A remap that
cannot carry a field or rotation fails rather than dropping it; the toy star carries neither.

Derived microphysics (`Derived`) is stored apart from the state with a version stamp per zone. A refresh gives every
zone a non-zero stamp; stamp `0` marks a zone whose data no longer belong to the state they are handed with. The engine
marks every zone stale whenever the trial state changes outside a refresh (the reset before a retry, each split
operator, the end of a structure solve) and refreshes stale data before handing them to any component, so every
`&Derived` a component receives belongs to the state it receives with it. The state sits in a double buffer: tries
write into the trial copy, a retry resets it in place, acceptance swaps.

The Newton unknowns follow a `Layout` built from the recipe. Each row contributor declares the unknown classes it owns
(structure variables, in-Newton mesh unknowns, `j_rot`, mass fractions); the layout orders them canonically and pads
the block to the size the linear solver asks for, with identity rows on the padding. The unknown vector is zone-major,
and Jacobian blocks are column-major within a block (element `(i, j)` of zone `k` at `(k * n + j) * n + i`), with
`lower[k] = dF(k)/dx(k-1)` and `upper[k] = dF(k)/dx(k+1)`. A structure-only system, structure plus mesh, and
structure plus composition run through the same code. The layout also owns the row scaling: a contributor may declare
a scale for a class it owns (`LayoutBuilder::scale`), and the engine multiplies that residual row and the same row of
the Jacobian blocks after assembly, so contributors write rows in natural units. With no scale declared nothing is
multiplied.

## 4. Numerics axes

- **Math policy.** `MathPolicy` is a zero-sized type with `exp`, `ln`, `log10`, `pow`, `sqrt` and `mul_add`. `Exact`
  calls the correctly rounded, round-to-nearest `crlibm` transcriptions directly, never the frozen engine's
  mode-dependent wrappers, and never fuses. `Fast` currently equals `Exact`. Its elementary functions will be our own
  vectorisable polynomials in plain arithmetic, which need no platform call and no lint exception; `P-KERN` measures
  whether fused multiply-add pays, and only then is an exception to the frozen governance test requested (decision Q2).
- **Value type.** `f64` everywhere. Long sums whose rounding matters use an `Accumulator` (plain `f64` now; the
  double-double accumulator for network `dY/dt` comes with `P-BURN`).
- **Derivative carrier.** Kernels are written against `Real`, which carries its policy as an associated type and
  compares through masks (`lt`, `select`) so that a kernel never branches on a value. `Carrier` adds a fixed number
  of partials. Only `Plain<P>` exists in the engine; `Dual<R, N>`, `Stencil<R, B>` and `Lanes<R, W>` are `P-KERN`
  deliverables that implement these traits without changing them (the toy star has its own forward dual).

## 5. Microphysics providers

One generic trait carries the contract; each module is an alias with fixed input and output types.

```rust
pub trait Provider<P: MathPolicy>: Send + Sync {
    type Input; type Output: BatchOutput; type Hints: Default + Send;
    fn name(&self) -> &'static str;
    fn kind(&self) -> ProviderKind;          // Oracle, Native, Cached, Shadow
    fn max_fidelity(&self) -> Fidelity { Fidelity::Full }
    fn eval_batch(&self, key: BatchKey, input: &Self::Input, out: &mut Self::Output,
                  hints: &mut Self::Hints, work: &mut CostCounters) -> Result<(), MicroError>;
}
```

`Eos`, `Opacity`, `Neutrino`, `Rates` and `Network` take a `ThermoBatch` (structure-of-arrays `ln_rho`, `ln_t`,
`abar`, `zbar` and species-major mass fractions); `DiffusionCoeffs` takes a `ThermoBatch` of face values;
`Atmosphere` takes surface scalars. Outputs carry values with partials in `ln rho` and `ln T`. The EOS output holds
`ln P`, `e`, `s`, `grad_ad`, `c_P`, `Gamma_1`, `chi_rho`, `chi_T` and `delta`. The atmosphere's input carries the
surface opacity with its partials in the outermost cell's `ln rho` and `ln T`, and its output carries the boundary
values' partials in `ln R`, `L` and, through the opacity, that cell's `ln rho` and `ln T`. Composition partials enter by
explicit chain rule (decision Q5).

`BatchKey` names a batch by the model number of the state evaluated and the index of its zone chunk; results never
depend on it. The contract: fill every entry or return an error; report an out-of-domain zone as
`MicroError::OutOfDomain` and a request the implementation does not support (burn sensitivities, a partial it does not
compute) as `MicroError::Unsupported`, never falling back silently; treat hints as speed only; count evaluated zones;
give results independent of batch boundaries, thread count and key.

`Cached<T>` (a pass-through stub until the version-keyed cache lands) and `Shadow<A, B>` wrap any provider. `Shadow`
runs the primary and, for the batch with key `(n, c)`, also the `Exact` oracle when `n + c` is a multiple of the
sampling period, and fails with `ShadowDivergence` above a bound pinned before the run. Sampling depends on the key
only, so the sampled set is the same for every thread count and chunk schedule; while the engine evaluates the star as
one batch, the chunk index is `0` (decision Q9). Oracle providers implement `Provider<Exact>` only, and a `fast` recipe
uses them only through `Shadow` (decision Q3). The shared providers (EOS, opacity, neutrinos) are recipe types because
several components read them; rates, network, atmosphere and diffusion coefficients are type parameters of the one
component that uses each.

Oracle adapters over the frozen leaf crates are not written here. Depending on `spyres-eos`, `spyres-kap`,
`spyres-net` and `spyres-rates` pulls about 90 thousand lines of frozen code into every build of the engine crate;
the adapters belong in the micro crate, the one new crate besides the numerics crate allowed frozen dependencies.

## 6. Data flow of one step

`step()` is a wrapper over five public calls a driver may also make itself: `prepare_step` (the start-step hook, the
remesh and the per-step preparation; it returns the `StepPlan` the tries share), `try_step` (one try from the accepted
state), `assess_try` (the verdict, recording nothing), `commit` (the accepted try becomes the accepted state) and
`roll_back` (a try is abandoned and its work counted as wasted; a driver may also roll back a try the engine accepted).
A binary driver uses them to step two stars and the orbit together.

```text
prepare_step:
start_step hook
mesh.plan -> Some(plan)? -> remap term = mesh.remap(current -> trial), accept; newton.invalidate() only if the
                            zone count changed; predictor history carried by mesh.remap_vector or dropped
physics.prepare(current)        regime tags, convective boundaries, lagged terms
burn.prepare(current)           per-zone regimes (inert, coupled, condensed, split)
for each try (try_step, then assess_try, then commit or roll_back):
    reset trial from current; after the first try, mark Derived stale; clear the products
    for stage in splitting.stages():
        Transport  -> refresh Derived if stale; transport.split_step(trial, Derived, products, fraction * dt);
                      mark stale; transport.write_products
        Burn       -> burn.split_step(trial, products, fraction * dt); mark stale; burn.write_products
        MassChange -> rate = external rate or mesh.mass_rate(trial);
                      remap term += mesh.change_mass(trial, rate * fraction * dt, rate); mark stale
        Structure  -> every row contributor: prepare_structure(start, trial, products, dt), once
                     x = gather(trial); with predictor history, integrator.predict(past, dt, x)
                     for each integrator stage:
                         newton.solve(StageSystem, linear, x)
                         StageSystem.evaluate(x, zones, f, jac?): scatter x into trial, refresh EOS/kap/neu
                             once for the zones and their neighbours, every contributor's prepare_iterate,
                             zero and add the zones' residual rows, and, when Newton asks, the same zones'
                             Jacobian blocks
                     scatter the result; mark stale; integrator.estimate(stage history);
                     transport.write_products when it runs in Newton
    estimates of splitting, transport, burn, mesh, and the step's remap term
    refresh Derived if stale; a cache term from any zone's extrapolation bound
    budget.assess(all estimates; terms of one source summed) -> stall rule (§8) -> limits.limits(...)
    controller.decide on sources of order > 0 that have not stalled: propose accept or reject
    event inside [age, age + dt] beyond the landing tolerance? retry with the step shortened to land on it
    check_model hook: continue, reject (factor in (0, 1)) or terminate
    a stalled source with ratio above STALL_RATIO_LIMIT (10) or not finite? stop with StallOverLimit
    commit: controller.accepted; record stalls and order-0 excesses; age, model number, next dt (capped), swap
            buffers; push the accepted unknowns to the predictor history; every component's on_accept
    roll_back: wasted work; every component's on_reject; next dt validated against the rails and try limit
```

A recoverable solve failure (§9) goes to `controller.on_failure` for a retry step; any other error stops the run. A
step that is not positive and finite, from any component, stops the run. A try limit and a minimum step end the run
with an error that carries the last retry's cause, never with a relaxed tolerance.

## 7. Solvers, time and splitting

- **Assembly.** `RowContributor<P>` is generic over the policy, so components need no phantom policy parameter. It
  names a `Scratch` type that the engine owns and passes to every residual and Jacobian call, so zone loops allocate
  nothing per call (decision Q4). `prepare_structure` runs once per try, after the split stages that precede the
  structure solve and before it, for what stays fixed during the solve (start-of-step energy with the composition the
  split stages left, cell masses); its default is empty. `prepare_iterate` runs once per evaluation of an iterate,
  before its residual and Jacobian, for what both need (the toy star's network evaluation). `AssemblyCtx::zones` is
  the zone range the call writes rows for; a contributor may read its stencil neighbours, which the engine refreshes.
- **Evaluation.** `NonlinearSystem::evaluate(x, zones, f, jac)` returns the residual and, when asked, the Jacobian in
  one pass over one microphysics refresh. `ZoneSet` is `All` (the default), a range, or several ranges, since the
  zones that need work are often scattered (a burning shell, convective edges, ionisation zones). The engine sorts and
  merges the ranges, refreshes microphysics on each widened by one zone (merging halos that meet), runs
  `prepare_iterate` once over the hull of the ranges, and writes rows range by range. Rows of zones outside the set
  keep what the caller's persistent `f` and matrix held, so a partial evaluation updates them in place. The first
  evaluation of a solve covers every zone; after it, `ReusePolicy::zones` (default every zone) picks the dirty zones,
  and `IterationRecord` names the zone with the largest weighted correction and its value to guide that choice. The
  toy star and the no-op recipe evaluate every zone; the policy that picks a subset is `P-NEWTON`'s.
- **Component lifecycle and restart.** Every component may keep state between steps. The engine calls
  `Component::on_accept` with the new accepted state after a commit and `Component::on_reject` after a roll back;
  `snapshot` and `restore` save and restore that state as plain numbers. `Engine::snapshot` holds everything between
  steps that the next step reads: the accepted state, each component's snapshot, the predictor history, the products
  of the last try (the next start-step hook sees them) and the external mass rate. `Engine::restore` derives the rest
  again: it refreshes the microphysics, clears the step's remap term and drops a held factorization. Taking a snapshot
  (`&mut self`) drops the held factorization in the running engine as well, so a run that continues after a photo and
  a run restarted from that photo continue bit for bit, even into an engine that has moved on to another zone count,
  whether or not the Newton solver reuses its factorization across steps. For a recipe that does reuse it, the photo
  cadence is part of the trajectory: runs with different cadences can differ in the last bits. Work counters and the
  confidence report are records of the run, kept by the restoring engine. A restore that fails leaves the engine as it
  was (it is checked first, and the engine's own snapshot, taken without side effects, is put back if a component
  refuses its data); if even that fails the engine refuses to step until a restore succeeds. The defaults do nothing
  and keep nothing.
- **Shared step products.** `StepProducts` holds the mixing coefficient and its type on every face, convective
  boundaries as continuous mass coordinates (inside a cell, so a boundary that moves less than a cell per step is
  followed), and the energy a split burn released per cell. They are cleared at the start of every try, and each is
  written by the stage that makes it as soon as that stage has run: transport after its split step (or after the
  structure solve when it runs in Newton), burn after its split step. A component writing a list holds the value for
  the try so far, so a burn that runs twice in a Strang sequence writes its cumulative energy. Components read them
  where they are valid: `Transport::split_step` and `BurnCoupling::split_step` see what earlier stages of the try
  wrote (the burn reads the mixing), and `prepare_structure` and `AssemblyCtx::products` see everything written
  before the structure solve (the energy equation reads the split-burn energy). Hooks see the last try's products in
  `StepView` and drivers through `Engine::products`; a list of the wrong length stops the run. The defaults write
  none.
- **Linear** (`P-LIN`). `BlockTridiagonalSolver` splits `factor` (returning a caller-owned factorization) from
  `solve`, so the Newton solver decides on chord iterations and reuse across stages and steps. `factor_into` factors
  into a factorization the caller holds, reusing its storage, with a bit-identical result (the default allocates).
  Under `exact` both are bit-identical for every thread count: a parallel variant partitions by zone count, never by
  thread count. Bordered systems (binary mass transfer adds global unknowns) use a `Bordered<S>` wrapper over any
  solver, two solves and a Schur complement, added with the binary crate (decision Q6).
- **Newton** (`P-NEWTON`). `Newton<L>` is generic over the linear solver so it can hold `L::Factor`.
  `ModularNewton<L, T, U, G>` is the shared loop; `P-NEWTON` varies its three policies: `Termination` (stop on the
  remaining error against the Newton share of the budget), `ReusePolicy` (when to refresh the Jacobian and factor)
  and `Globalization` (trust region, composition projection). Every arm runs the same loop, which keeps engineering
  equal across arms. The loop keeps its residual, correction, weights and matrix across solves and factors into the
  held factorization, so a solve on an unchanged shape allocates no matrix; a failed `factor_into` drops the held
  factor. Every remesh drops the held factorization, also one that keeps the zone count: after a split and a merge
  the zones between them sit one index further on, so the old matrix belongs to other zones.
- **Time** (`P-TIME`). `Integrator` gives per-stage coefficients of the time derivative (`end`, `alpha`, `beta`
  weights of history points, `theta` weight of the start-of-step rate), its order, the error-norm weights, and the
  embedded error estimate. `Controller::decide` proposes accept or reject without recording anything; the engine calls
  `Controller::accepted` only after the event locator and the hooks have also passed the try, so a controller's
  history holds only steps really taken. Static rails (`min_dt`,
  `max_dt`, `max_growth`) come from the settings; limits that depend on the step just taken (MESA's change limits)
  come from the separate `TimestepLimits<P>` component, which appends named caps after every try and never enters the
  error budget (decision Q7). `EventLocator` receives the start-of-step age and the step explicitly and finds the
  earliest event inside `[age, age + dt]`. An event within `1e-9 dt + 4 eps (|age| + dt)` of either end of the step
  counts as landed, since the retry step and the age sum round. An integrator that wants a predicted starting guess
  declares `predictor_depth` (default `0`, which keeps no history) and receives up to that many accepted unknown
  vectors, most recent first, in `predict`; a remesh carries them through `Mesh::remap_vector` or drops them.
- **Mesh** (`P-MESH`). `Mesh<P>` plans and remaps, and may add in-Newton unknowns as a row contributor. The remap
  conserves mass, species masses, internal energy and angular momentum to round-off. A cell remap cannot also conserve
  total energy, so `remap` returns the relative change of total energy as its error estimate; the engine charges it to
  the remap share in every try of that step. The remap runs before the tries, so its estimate has order `0` in the step
and never cuts it (§8); the mesh plans within its share, and an excess is recorded.
- **Mass change.** A `MassChange` split stage changes the star's mass over its fraction of the step, at an external
  rate when one is set (`Engine::set_mass_rate`, for a binary driver) and otherwise at the mesh's own
  (`Mesh::mass_rate`, a wind), through `Mesh::change_mass`. Its default, `redistribute_mass`, works at a fixed zone
  count for any gain and any loss smaller than the star's mass. It spreads the change over the outer cells, at least
  four, whose total mass changes by a factor between `2/3` and `3/2` (the whole star when no such region exists),
  scales every cell mass of that region by the factor and keeps the interior untouched, after the idea of MESA's
  `revise_q_and_dq` (`star/private/adjust_mass.f90:740-772`). The region's old material, less its top for a loss or
  with an accreted layer on top for a gain, is remapped onto the new cells by mass overlap: species, `j_rot` and
  conserved fields are conserved to round-off, intensive and lagged fields, density and temperature take the value
  at each cell's mass midpoint, and face values come from the old face at or above. The stage runs before the
  structure solve gathers `history[0]`, so the solve's time derivatives start from the redistributed state: moved
  material keeps its start-of-step temperature and density, lost material takes its internal energy out of the star,
  accreted material arrives at the outer cell's temperature and density, and the physics component evaluates the
  start-of-step energy from the trial state, which equals the accepted state below the region. The returned estimate,
  charged to the remap share, is the mass-weighted RMS difference between the overlap-averaged and the assigned
  `ln T`. Setting an external rate on a recipe without the stage is an error.
- **Splitting, transport, burning** (`P-SPLIT`, `P-DIFF`, `P-BURN`). `Splitting` lists operator stages with their
  step fractions (monolithic, Lie, Strang). `Transport` runs in Newton or split with a `Corrector` (none, SDC, coupled
  set); a split operator whose effect on the structure does not shrink with the step reports that jump as a splitting
  error, judged by the stall rule (§8). `BurnCoupling` tags zones through a `RegimePolicy` and implements the coupled,
  condensed and split arms over one `BurnIntegrator`.
- **GPU** (`P-GPU`). No trait of its own: a GPU arm implements `BurnIntegrator` (batched burns) or
  `BlockTridiagonalSolver` (batched `f32` chord factors) behind the safe GPU crate.

## 8. Dials, error budget and confidence

`SpeedPreset` maps to `Dials { accuracy, fidelity }` as in the design (`full` to `(1, full)`, `balanced` to
`(2, full)`, `approximate` to `(4, reduced)`, `sketch` to `(8, low)`; calibrated under `#2207`). `ErrorBudget` holds a
total tolerance `base * accuracy` and a share per `ErrorSource` (time, Newton, inner solve, split, lag, burn, cache,
remap, mesh), with shares summing to one. Terms of one source in one try (one Newton term per stage) are summed before
they are compared with the share. A try is within budget when every source's sum is within its share. The `Assessment`
carries every source's ratio and names the limiting source. A non-zero estimate from a source without a share rejects
the try.

**Cache estimate.** A cache that extrapolates a zone's microphysics instead of evaluating it records a bound on the
relative error in `Derived::extrapolated`; a refresh of the zone sets it to zero. At the end of every try the largest
bound is charged to the cache share (`Derived::cache_term`); with no zone extrapolated there is no term.

**What the budget bounds.** The budget bounds the estimates of one try: the local errors its estimators report for the
step being judged. It does not bound the global error of a run, which accumulates over steps; that is measured against
the science targets on resolution ladders. Every estimate that is a norm of a per-unknown vector uses one function,
`weighted_rms`, with the integrator's weights over the real unknowns (padding excluded); the Newton correction norm
uses it too. The toy star's time estimate is MESA's `varcontrol` heuristic, a mean of absolute changes, and is
documented there as a deliberate exception.

**Order in dt and remedy.** Each source states its order in the step (`ErrorSource::dt_order`: `1` for time,
splitting, lag and burn, with the integrator's own order for time; `0` for Newton, inner solves, caches, remap and
mesh) and its remedy (`ErrorSource::remedy`: shorter step; tighter Newton or inner solve; refresh; remesh; record and
continue). A source of order `0` never causes a step cut: the controller decides without it, and an accepted try with
such a source over its share is recorded as a `BudgetExcess` (model number, source, ratio, remedy).

**Stall rule.** A source of order `q > 0` can still fail to shrink with the step: instantaneous mixing across a
composition jump reports a splitting error that cutting cannot cure. When a try's ratio for such a source exceeds one
and an earlier, longer try of the same step reported a positive estimate of it, the engine compares the two. With
steps `dt_b > dt_a` and estimates `e_b`, `e_a`, the source has stalled when `e_a > e_b (dt_a / dt_b)^(q/2)`, that is,
when its observed order is below `q/2`, halfway between the expected order and none. After a stall the controller
decides without that source for the rest of the step; a try accepted with its ratio still above one is recorded as a
model approximation in the `ConfidenceReport` (model number, source, ratio, the two steps and estimates). A non-finite
estimate never stalls, every other source keeps its vote, and the accepted assessment still reports every ratio. A
stalled source is accepted only while its ratio in the try that would be accepted is at most `STALL_RATIO_LIMIT = 10`,
an estimate up to ten times its share. Above that, or when that estimate is NaN or infinite, the run stops with
`EngineError::StallOverLimit`, which names the source, the ratio, the limit, the model number and the step and
estimate of every try of the step; it is neither a retry nor `TimeStepTooSmall`, since a shorter step would not help.
The limit is an engine constant, not a setting, and the confidence report records it. The cure for a stalled splitting
error is `P-SPLIT`'s.

`ConfidenceReport` holds per-phase records (largest budget ratio, flag, active model approximations, fallback count),
the list of stalled steps, the list of order-0 excesses and the stall limit the run was held to.

## 9. Errors and counters

Errors are typed enums (`MicroError`, `LinearError`, `SolveError`, `ConfigError`, `EngineError`). No component clamps
a state, substitutes a default or falls back to another model without an error or a counted, reported fallback.

**Failures.** `SolveError::is_recoverable` names the failures a shorter step may cure: no convergence, divergence, a
non-finite residual or correction, a singular or non-finite factorization, a provider input out of domain on a trial
state (at a Newton iterate or after a split stage), and a provider's oracle error at a Newton iterate or on the solved
trial state (`SolveError::Evaluation`, as MESA retries a step whose equations return an error). The engine retries
those, counts out-of-domain inputs by provider and zone (`Engine::out_of_domain`) and evaluation failures apart from
other solve failures (`RetryCounts::evaluation`). Everything else stops the run: shadow divergence, unsupported
requests, oracle errors elsewhere, shape mismatches and unsupported block sizes, and any provider failure on the
accepted state (at construction or after a remesh). `TooManyTries` and `TimeStepTooSmall` carry the last retry's cause (`RetryCause`:
solve failure, budget, event or hook). A step or step factor that is not valid (`dt` not positive and finite, a hook
factor outside `(0, 1)`) is `EngineError::InvalidStep`.

Every call that does work takes `&mut CostCounters` and counts its own work: the engine counts steps and tries, the
Newton solver iterations, zone-iterations, residuals and Jacobians, the linear solver factorizations and solves,
providers their evaluated zones (a cache hit is not an evaluation), the burn integrator its substeps. The no-op test
checks every counter against its exact expected value.

## 10. Chunked passes and hooks

**Chunks** (decision Q4). In the common core the engine drives fixed-size zone chunks through the providers, then the
faces, then the rows, in one fused pass. The chunk size is set by the zone count, never the thread count, so results
under `exact` do not depend on the thread count; the size and the fusion are measured by `P-KERN`. The signatures
above already carry what this needs: `BatchKey` names the chunk, `Hints` and each contributor's `Scratch` are
caller-owned, so each worker owns one of each. What the common core adds is the driver loop over chunks, a scratch
and hints value per worker, the provider refresh per chunk in place of the whole-star batch, and the version-keyed
cache.

**Hooks** (decision Q8). Every MESA `26.4.1` hook is supported (148 hook rows in the migration map), generated from
those rows in the common core, with further hook points where they are cheap. The three hook classes stay fixed:
per-zone pure hooks called inside the residual, step hooks that return an action, and declared writes applied between
steps. A hook point that no extras set uses must cost nothing measurable: hooks are statically dispatched default
methods with empty bodies, which the compiler can inline away, and the common core measures that they do.

## 11. How a prototype swaps in

1. Implement the trait for the arm, in the crate that owns it.
2. Define a recipe type that differs from the baseline in that one associated type.
3. Run both through the same harness: counters, budget assessment and confidence report come out in the same shape,
   and the experiment ledger records the recipe name.

For example, `P-NEWTON` defines `type Newton = ModularNewton<L, RemainingError, Chord, TrustRegion>` against a
baseline with MESA's schedule; nothing else in the recipe changes.

## 12. Decisions

| Decision | Reason | Rejected |
| :-- | :-- | :-- |
| Static recipe trait, generic over the policy (`Recipe<P>`) | no virtual calls in zone loops; one recipe yields both arithmetic engines | `dyn` components (blocks inlining and vectorisation); the policy as an associated type (two recipe types per method) |
| One generic `Provider` trait with aliases | `Cached`, `Shadow` and later wrappers are written once | one trait per module (each wrapper written seven times) |
| Owned structure-of-arrays batch inputs, gathered by the caller | no lifetimes in associated types; matches the gather-into-chunks driver | borrowed views through generic associated types (higher-ranked equality bounds, harder to implement) |
| Row contributions additive at whole-system level; the derivative carrier is internal to the component | the carrier choice is open until `P-KERN`; composition rows receive terms from several components | a per-zone kernel trait at the assembly boundary (fixes the carrier now) |
| `RowContributor<P>` generic over the policy, with an associated `Scratch` and a `prepare_structure` stage | no phantom policy parameters; per-call allocations move to engine-owned storage that splits per worker; fixed-per-try work leaves the residual | the policy on each method (every call site names it); an untyped buffer pool (no static shapes); recomputing start-of-step terms in every residual |
| `factor` and `solve` separate, caller owns the factor; one concrete `LinearError` | chord iterations and reuse need a held factor; one error type avoids conversions at every call | a single `factor_and_solve` (the `I0.1` skeleton); an associated error type |
| One shared Newton loop with three policy traits | arms differ only in policy, so engineering stays equal across arms | one Newton type per arm |
| `&mut CostCounters` passed to every call; the doer counts | one concrete type, no extra generic; counts stay right when a cache or wrapper is inserted | a counter-sink trait parameter; counting at the engine (miscounts cache hits) |
| Budget rule: largest ratio of estimate to share, terms of one source summed; the assessment carries every ratio | names the limiting source; with shares summing to one it bounds the sum of a try's estimates; controllers and reports see all sources | a single summed ratio (hides which source limits the step); the largest term per source (two stages each within share could exceed it together) |
| Every source carries its order in `dt` and a remedy; order `0` never cuts the step | Newton, inner-solve, cache, remap and mesh errors do not shrink with the step, so a cut cannot cure them and would walk the step to the minimum | cutting on every source (the remap, computed once per step, would reject every try); a per-component flag (the property belongs to the source) |
| Stall rule for every source of order `q > 0`: observed order below `q/2` between two tries of one step | a fixed jump has order zero and a converging error order `q`, and the midpoint separates them without a tuned constant; the stalled source is recorded, every other keeps its vote | a fixed ratio threshold such as `0.9` (depends on how much the controller cut); splitting only (the review showed the remap also fails to shrink; order `0` sources are now excluded outright); never accepting (drives the step to zero, as the toy star showed) |
| A stalled source is accepted up to ratio `10` (fixed constant, recorded in the report); above it, or non-finite, the run stops with a named error | an error ten times its share is no longer an approximation a report can carry, and cutting the step cannot cure it; decided by the project lead | no upper limit (lets any error through as long as it stalls); a user setting (would make the confidence report incomparable between runs); `TimeStepTooSmall` or a retry (the step is not the cause) |
| Recoverable failures listed explicitly; defects stop the run; out-of-domain inputs on trial states counted | a shorter step cannot cure a shadow divergence or a shape error, and retrying hides it; counting out-of-domain inputs shows where a provider's domain binds | retrying every solve error (the earlier skeleton; a shadow divergence was retried until the step was too small); treating out-of-domain as fatal (a shorter step often cures it) |
| One evaluation of an iterate for residual and Jacobian, over a zone set, into caller-owned storage | microphysics and the network are evaluated once per iterate instead of twice; a zone set and persistent storage are what dirty-zone re-evaluation needs | separate residual and Jacobian calls (the second repeats the first's microphysics); a cache keyed on the iterate (hides the cost instead of removing it) |
| A step is `prepare_step`, then tries of `try_step` and `assess_try`, ending in `commit` or `roll_back`; `step()` wraps them | a binary driver must judge two stars and the orbit before committing either, and a driver may reject a try the engine accepted | a callback inside `step()` for the binary (hides the try structure); one opaque `step()` (no joint acceptance) |
| Rotation stored as specific angular momentum, angular velocity derived | `j` is what transport and the remap conserve; deriving `omega` keeps one primary field | `omega` primary (the remap would have to conserve `I omega` through a moment of inertia that changes with the mesh) |
| Component fields carry a remap policy (`Conserved`, `Intensive`, `Lagged`) | the remap can carry any declared field without knowing its physics, and a mesh that cannot carry one fails instead of dropping it | one fixed list of state fields (every new process edits `State`); untyped extras arrays (the remap cannot tell how to carry them) |
| Mass change as a `Mesh` method run as a split stage, redistributing an outer region at a fixed zone count | a wind removes many tiny surface cells per step, so the change must span cells; a fixed zone count keeps the unknown layout fixed within a step; scaling the region keeps the surface resolution | an error beyond the outer cell (unusable for winds); one large outer cell planned by the mesh (loses surface resolution); changing the zone count inside a try; folding mass change into the remap (loses the per-try rate a binary driver sets) |
| Products cleared at the start of a try and written by the stage that makes them | a stage reads what earlier stages of the same try produced and nothing stale from a rejected try | writing them all at the end of the try (the energy equation and the burn could not read them) |
| A snapshot holds everything the next step reads; the rest is derived on restore; taking it drops the held factorization; a failed restore changes nothing | a restart must continue bit for bit with the uninterrupted run at the same photo cadence, and a partial restore would leave an engine that matches neither trajectory | snapshotting the factorization (generic and large; refactoring once is cheap); a side-effect-free snapshot (a restarted run of a factor-reusing recipe would differ in the last bits) |
| Every remesh drops the held factorization, also at an equal zone count (`#2222`) | after a split and a merge the zones between them are shifted by one index, so the held matrix is the Jacobian of other zones; one refactor per remesh is cheap against Newton iterations on a misplaced chord | keeping it when the count is unchanged (the rule of the second round, which assumed zones stay in place) |
| Controller proposes in `decide`, records in `accepted` | an event or hook can still overrule an accepting proposal, and a controller with history must not count a step that was not taken | recording in `decide` (history includes overruled tries) |
| Version stamps on `Derived`, marked stale on every out-of-refresh state change, refreshed before any reader | no component sees microphysics of another state, including after a reset | refreshing after every reset unconditionally (costs a refresh when no reader follows); trusting callers to remember |
| Remap returns its total-energy change as a `Remap` estimate | a cell remap cannot conserve total energy as well as internal energy; the error is measured and budgeted, not hidden | demanding total-energy conservation (no cell remap meets it); an energy correction (changes the internal energy the remap conserves) |
| Fidelity and budget shares checked at construction | a refused configuration never starts | checks inside the step |
| Surface-first zone index | captured frozen states and Jacobians map index for index; history and profile writers keep their order | centre-first (the order of most textbooks, but every capture would be reversed) |
| `Exact` through round-to-nearest `crlibm` routines | correctly rounded and independent of the frozen global mode; the `spyres` engine is not compared with MESA bit for bit, so MESA's mixed rounding directions are not needed | the frozen mode-dependent wrappers (global state; `exp` rounds down) |
| Error-norm weights owned by the integrator | Newton termination and the time estimate share one norm | weights owned by Newton or by the physics |

## 13. Decisions on the review questions

The questions the review asked, with the project lead's decisions of 2026-12-24.

| # | Decision | Reason | Rejected |
| :-- | :-- | :-- | :-- |
| Q1 | Split the engine crate into per-module crates when the common core starts, after the crate rename (frozen crates to `spyres-mesa-*`, new crates to plain `spyres-*`), straight into the final names | lanes own crates, the split is a file move while modules hold mostly traits, and one rename avoids a second | empty crates now (manifests to keep in step before any code); splitting only where compile time demands it (lanes would share a crate) |
| Q2 | `fast` elementary functions are our own vectorisable polynomials in plain arithmetic; `P-KERN` measures whether fused multiply-add pays before a governance-test exception is requested | needs no platform call and no lint carve-out, so the frozen governance test stays as it is | an exception for all platform math now (unmeasured need); a crate-local `clippy.toml` (evades the test's intent) |
| Q3 | Oracle providers implement `Provider<Exact>` only; `fast` recipes use them only through `Shadow` | an oracle's meaning stays fixed: the frozen leaf crates' strict default mode | oracles for both policies that ignore the policy (a `fast` label on `exact` results) |
| Q4 | The engine drives fixed-size zone chunks (size from zone count) through providers, faces and rows in one fused pass; `P-KERN` sets size and fusion; scratch in the signatures now, the chunk loop in the common core | one place controls memory traffic and determinism; scratch was clean to add now (§7, §10) | the physics component driving evaluation itself (each component would reinvent the pass) |
| Q5 | Composition partials deferred to `P-KERN` and the first coupled-composition arm, leaning to a separate per-batch output | costs nothing for structure-only layouts; the need is not yet measured | `d_abar` and `d_zbar` in every `Field` now (cost for every layout) |
| Q6 | A `Bordered<S>` wrapper over any solver, with the binary crate; revisited only if profiling shows its cost | one implementation serves every solver arm | a `solve_bordered` method on every solver |
| Q7 | A separate `TimestepLimits<P>` component, a new recipe slot (thirteen to fourteen); the limits may later be changed, replaced or made unnecessary by better algorithms | error-controlled and MESA-style controllers see the same limits in attribution runs, and limits stay out of the error budget | limits inside the controller (each controller would duplicate them); limits as budget estimates (they are not errors) |
| Q8 | Every MESA `26.4.1` hook supported, generated from the migration map in the common core, plus further hook points where cheap; an unused hook point costs nothing measurable | users keep their extras; static dispatch makes unused hooks free | a hand-written subset (users lose hooks) |
| Q9 | `Shadow` samples on (model number, chunk index), passed in as `BatchKey`; chunk `0` while there is one batch | the sampled set is independent of call order and thread count | sampling by call count (deterministic only for a serial order) |
| Q10 | The recipe stays flat | the bake-offs have not yet shown which slots change together | sub-recipes (solver, time, operators) chosen before evidence |

## 14. Amendments

| Date | Change | Issue |
| :-- | :-- | :-- |
| 2026-12-24 | Approval with decisions Q1 to Q10 and the toy star's twelve changes: stale stamps on `Derived`; atmosphere partials through the opacity; `chi_rho`, `chi_T`, `delta` in the EOS output; start age and step passed to `EventLocator`; `RowContributor<P>` with `Scratch` and `prepare_structure`; `TimestepLimits<P>`; `MicroError::Unsupported`; the remap contract and `Remap` estimate; per-source ratios in `Assessment`; the stall rule and its confidence record; `BatchKey`; the `engine` setting and the `approximate` preset | `#2220` |
| 2026-12-24 | Second round, part 1: explicit recoverable failures with the last cause kept; order in `dt` and remedy per source, order-0 sources never cut the step, stall rule for every source of positive order; one evaluation for residual and Jacobian over a zone set; `factor_into` and persistent Newton storage; zone range and `prepare_iterate` on row contributors; one norm without padding; summed terms per source; the budget bounds per-try estimates; events and hooks judged before the controller records; event landing tolerance; validated hook factors and steps; engine constants in the numerics crate | `#2220` |
| 2026-12-24 | Second round, part 2: component fields with a remap policy, `j_rot` as the rotation field, the inner boundary; component calls on accept and reject, snapshot and restore; shared step products and layout-owned row scaling; the step split into prepare, try, assess, commit and roll back; a mass-change stage with an optional external rate; a predictor with remapped or dropped history; extrapolation bounds charged to the cache share, the dirty-zone policy and per-zone maxima in the iteration record; held factorizations kept across a remesh that keeps the zone count | `#2220` |

| 2026-12-24 | Third round: the snapshot holds the predictor history, the last products and the external mass rate, and a failed restore leaves the engine unchanged; mass change through `Mesh::change_mass` with a default that redistributes an outer region for any loss smaller than the star's mass; products cleared per try, written by the stage that makes them and passed to split steps, `prepare_structure` and the assembly context; zone sets of several ranges; a stalled source accepted only up to ratio 10, above which the run stops with `StallOverLimit`; a snapshot drops the held factorization, so a restart continues bit for bit at the same photo cadence | `#2220` |
| 2026-12-24 | Every remesh drops the held factorization, also at an equal zone count | `#2222` |
## 15. Reserved for prototypes

These are recorded so the interfaces above leave room for them; none has a type or a default yet, and each enters
with the prototype that measures it.

- **Luminosity as per-cell differences.** Unknowns `dL_k = L_k - L_(k+1)` in place of face luminosities, so the
  energy equation of a cell couples to one unknown (`P-KERN`, `P-NEWTON`).
- **Per-zone composition unknowns.** Composition in the Newton block for selected zones only, with the layout's block
  size varying by zone (`P-BURN`, `P-LIN`).
- **An equilibrium burn regime.** Zones in nuclear statistical or quasi-equilibrium solved by an equilibrium solve
  in place of a network integration (`P-BURN`).
- **Reduced EOS output.** An EOS request that returns only what the caller needs (degeneracy `eta` alone, for
  screening), declared by the consumer (`P-KERN`).
- **Composition partials.** EOS and opacity partials with respect to mass fractions as an optional output, for
  composition coupled in Newton (`P-KERN`, `P-BURN`).
- **An optional post-solve projection.** A projection after the structure solve that restores a constraint the solve
  only meets to tolerance (mass fractions summing to one, exact hydrostatic boundary values) (`P-NEWTON`).
- **Linearly implicit stages.** Rosenbrock-type stages that solve one linear system per stage in place of a Newton
  iteration (`P-TIME`).
- **A Python hook adapter.** Python extras called once per step or once per block of zones through `PyO3`, never per
  zone, so the call overhead stays bounded (`v0.4.0`, with `#2002`).
- **Every MESA hook.** The migration map holds 148 hook rows (`benchmarks/migration_map/hooks.toml`); the common core
  generates a hook point for each from those rows (decision Q8), with the hook classes of §10.

## 16. Not yet done

The structure solve still allocates its unknown and history vectors per solve, the stubs cache nothing, no component
of the toy star yet writes extrapolation bounds or step products or uses the predictor, the dirty-zone policy or a
mass-change stage, and the whole star is one batch; chunked passes and the version-keyed cache come with the common
core (§10). Order-0 sources over their share are recorded, never stopped; whether the stall limit
should also apply to them is open. The mass-change stage reports only its remap estimate: its splitting error in `dt`
has no estimate of its own yet (owner `P-TIME`). The toy star keeps its MESA-style change limits in the error
budget instead of a `TimestepLimits` component, and its split mixing does not yet report its structure jump as a
splitting error ([toy star](toy-star-v1.md) §8). Nothing here is measured.
