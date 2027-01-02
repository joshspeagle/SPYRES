# The `spyres` engine (v0.3.0): architecture, settings, evaluation and departures

Status: design, v0.3.0 (`#804`, `#2205`). This page describes intent and rules. It records no results; measured
status is reported only by the generated scorecards.

## 1. Why a second engine

Up to `v0.2.0`, SPYRES reproduces MESA `26.4.1` bit for bit, including its bugs. That engine is kept, frozen, as the
`mesa-26.4.1` engine setting. It remains the reference implementation of MESA `26.4.1` inside SPYRES and the baseline
for every measurement below.

The `spyres` engine is a separate engine written clean-slate: a new data layout and new numerical methods from the
first line, not a copy of the frozen engine. Its purpose is all of the physics we want out of MESA, but better. The
physics is the end. Numerical methods, and MESA's own form of a piece of physics, are means to it, so a superior option
with strong reasons is built ([scope](https://github.com/joshspeagle/SPYRES/blob/main/notes/SCOPE.md)). Its goals, in
order:

1. **Physical correctness**: every physical effect MESA offers is there, unless a recorded reason speaks against it, and
   every case reaches the same science as MESA `26.4.1`, within a band anchored to MESA's
   own sensitivity to resolution, except where the engine makes a better choice on purpose; those changes are judged
   without MESA (§5.3).
2. **Robustness**: fewer retries and failed steps, dependable coarse runs, and no loss of completion on perturbed or
   unseen inputs.
3. **Cost**: a median speedup of at least `10x` over the canary set, at equal accuracy and full fidelity.

## 2. Two engines, one repository

| | `mesa-26.4.1` engine | `spyres` engine |
| :-- | :-- | :-- |
| Crates | the frozen physics and numerics crates (§2.1) at the `v0.2.0` tag plus merged `frozen-fix` commits | `spyres-next-*` (placeholder prefix) |
| Changes allowed | crash, build and small correctness fixes, with checks sized to what they can affect | any, under the departure process (§6) |
| Judged by | bit-identity to MESA `26.4.1` (verification levels 1-3) | science-target band (§5) |
| Selected by | `engine = "mesa-26.4.1"` (`run.physics` in `v0.2.0` files) | `engine = "spyres"` (default from `v0.3.0`) |

### 2.1 Freeze boundary

Frozen: `spyres-adipls`, `spyres-astero`, `spyres-atm`, `spyres-autodiff`, `spyres-binary`, `spyres-chem`,
`spyres-colors`, `spyres-const`, `spyres-crlibm-sys`, `spyres-data`, `spyres-eos`, `spyres-gyre`, `spyres-hdf5`,
`spyres-interp1d`, `spyres-interp2d`, `spyres-ionization`, `spyres-kap`, `spyres-math`, `spyres-mtx`, `spyres-net`,
`spyres-neu`, `spyres-num`, `spyres-rates`, `spyres-replay`, `spyres-replay-state`, `spyres-star`, `spyres-stella`,
`spyres-turb`, `spyres-utils`. Nothing new is added to `spyres-math`; the new engine's math policies live in its own
numerics crate.

Shared, changeable while the frozen engine's gates hold: `spyres-py`, `spyres-runner`, `spyres-schema`,
`spyres-testing`, `spyres-bench`. These carry the engine selection, the new settings and the run record.

Bit-identity can move without touching a frozen source file (a dependency bump in `Cargo.lock`, a profile or
toolchain change, a build flag). So a source guard runs before every lab merge, and every pull request to `main` that
touches the workspace runs all frozen-engine gates, with the next nightly campaign as confirmation.

### 2.2 How the new engine uses the frozen one

Read-only, in three ways: its tables and leaf physics (EOS, opacities, neutrinos, rates, networks, atmospheres) as
callable **oracles** and fallbacks; captured states, Jacobians and microphysics inputs as **replay** test inputs; and
runs at perturbed resolution as the **resolution ladder** (§5.2). It is measured from outside only (its own timers and
history columns, wall and CPU time, peak memory, a sampling profiler), never with added counters: a changed frozen
engine would move the baseline that every speed claim is measured against.

Development happens on a long-lived lab branch where continuous integration does not run. Pieces graduate to `main` by
pull request once locked in, in dependency order.

## 3. Architecture

### 3.1 A recipe of swappable components

The engine is generic over a **recipe** (one implementation per component), a set of user **extras**, and a **math
policy**, all statically dispatched. Comparing two methods is a recipe change, never a rewrite.

| Component | Role |
| :-- | :-- |
| State and layout | structure-of-arrays state; species-major composition; per-zone versioned derived quantities; double-buffered so a retry is a swap |
| Numerics | `Real`-generic kernels on three independent axes: math policy (`exact`, `fast`), value type (`f64`, double-double accumulators), derivative carrier (plain, forward dual, stencil) |
| Micro providers | EOS, opacity, neutrinos, rates, screening, network, atmosphere, diffusion coefficients behind batch traits, each with oracle, native, cached and shadow (run two, compare) implementations |
| Physics kernels | pure per-zone and per-face functions for structure, energy, convection (including time-dependent convection), convective boundaries located inside a cell, winds, surface boundary |
| Mesh | remesh on demand, a mesh that moves between steps, or mesh equations inside the Newton solve, with fitted fronts and conservative remap |
| Time integrator and controller | embedded error estimates, a PI step controller, event location; MESA's timestep limits remain as rails |
| Nonlinear and linear solvers | Newton with termination tied to the time-error tolerance, Jacobian reuse, trust region; block-tridiagonal solvers with a thread-count-independent parallel variant |
| Burn coupling | chosen per zone by regime (coupled, condensed with sensitivities, or split), sharing one batched burn integrator |
| Transport | mixing, element diffusion and angular-momentum transport, in the Newton solve or split with a corrector |
| Hooks and I/O | the `v0.2.0` extras contract; reads the `spyres-config/1` schema; writes MESA-format history plus drift columns and a run record |

### 3.2 One error budget

Every component that introduces numerical error (time integration, Newton termination, splitting, lagged terms, burn
integration, caches, remap, mesh) registers an estimator and a share of the error budget. The step controller sees one
budget. This lets the accuracy dial (§4) mean the same thing whichever recipe runs, and lets coarse runs report a
per-phase confidence estimate.

### 3.3 Determinism and math routing

From graduation to `main`, the `exact` policy is bit-identical across machines and thread counts (verification level
1). All elementary functions go through the math-policy type: correctly rounded functions under `exact`, platform math
and fused multiply-add only inside the `fast` policy. Parallel reductions use a fixed partition and a fixed reduction
tree.

### 3.4 Safety

Every `spyres-next-*` crate forbids `unsafe` code, with one lab-only exception for GPU experiments:
`spyres-next-gpu-sys` wraps CUDA with `#![deny(unsafe_op_in_unsafe_fn)]` and a `// SAFETY:` comment on every foreign
call, and `spyres-next-gpu` is a safe batched API over it. No default-build crate depends on either, and neither
enters a release without the project lead's approval. CPU vector paths are the primary route for double-precision
burning; GPU work stays an experiment until measured against them.

## 4. The speed preset and its two dials

A `spyres`-engine run records four settings: engine, arithmetic (`exact`, `fast`), backend (`rust`, `jax`, `auto`),
and a **speed preset**. The preset is the user control; it maps to two expert dials, both recorded in every run.

| Preset | Accuracy | Fidelity | Use |
| :-- | :-- | :-- | :-- |
| `full` (default) | `1` | `full` | production runs |
| `balanced` | `2` | `full` | faster runs with the full physics |
| `approximate` | `4` | `reduced` | prototyping |
| `sketch` | `8` | `low` | quick exploration and scans |

The mapping is a proposal, tuned when the coarse dial is calibrated (`#2207`).

**Accuracy** (`0.5`, `1`, `2`, `4`, `8`) scales the error budget of §3.2: time, Newton, inner-solve, lag, cache, remap
and mesh tolerances. Every effect of accuracy is a numerical error that shrinks as the value falls; the confidence
report estimates it. `1` is calibrated to the resolution of MESA's default controls on the canaries.

**Fidelity** chooses the physical model. At `full` the engine solves the full model of the configuration: the full
network the inlist names, faithful microphysics, full transport. Allowed at `full` are only numerical approximations
that converge to the full model as accuracy falls (for example lossy caches, burn refresh thresholds, split
correctors) and departures approved within the band. Below `full`, components may substitute declared model
approximations (adaptive or reduced networks, QSE groups, NSE tables, coarser tables), each with a per-zone error
indicator, a fallback to the full model where the indicator fails, and a line in the confidence report. Model
approximations are never selected silently.

Experts may set accuracy and fidelity separately. Giving the `mesa-26.4.1` engine a non-default preset, accuracy or
fidelity is an error.

## 5. Evaluation

### 5.1 Science targets

Each test case exists upstream to check something: a convective boundary, a diffusion profile, a carbon-13 pocket, a
core-collapse progenitor. For each case, a science-target note states that purpose and derives from it the tier-1
observables (for example core masses at a physical event, surface abundances after dredge-up, the age at an
evolutionary clock), the physical clocks at which they are compared (never model number), and their floors. The note is
written from upstream's test purpose, hash-pinned before any `spyres`-engine run, and never edited by the people
implementing the engine. The project lead reviews the choices at milestones.

### 5.2 The resolution ladder

MESA's answer depends on resolution. The frozen engine is run at the base resolution and at halved and doubled mesh and
time resolution (four axis points). The ladder counts as MESA's own spread only after Fortran MESA `26.4.1`, run at a
few off-default points, agrees with the frozen engine there. Ladder outputs are regression snapshots, not references.

### 5.3 The band

A case is **within band** when each tier-1 observable lies within 2 times MESA's resolution spread, for
what the case is meant to test, or 3 times, for the rest, when the miss is at most about 5 % in plain units, and its
hard gates hold (termination class, conservation no worse than the frozen engine).

The band applies where the engine follows MESA. A deliberate departure may move an observable outside it, and is judged
on other evidence, weighed together:

- the error against the engine's own converged answer, from its own mesh and time-step ladder;
- conservation of energy, species and angular momentum;
- exact or independently solved problems, where they exist;
- retries, failed steps and completion on perturbed inputs;
- cost at equal error;
- for a change of physics, the argument and its sources, because convergence alone cannot show that the right equations
  are being solved.

The shift from MESA is measured by running with and without the change, explained, and listed with the departure. An
observable that an approved departure moves is then scored against the engine's own converged answer, and the rest of
the case stays scored against MESA.

Scoring method (proposed, calibrated before use): for observable `j`,

`z_j = |Q_spyres,j − Q_base,j| / s_j`, with `s_j = max(σ_res,j, σ_chaos,j, floor_j)`,

where `σ_res` is the largest deviation of the four ladder points from the base, `σ_chaos` is the scatter of a small
perturbation ensemble on cases whose observables are chaotic, and `floor` is fixed in the pinned spec from output
precision or a physical measurement limit. Because `σ_res` is a maximum over only four points, a small fraction of
observables may exceed the band even for an engine equivalent to another resolution perturbation; the acceptance rule
therefore uses the band constant together with an exceedance allowance, both calibrated by leave-one-out on the ladder
before any new-engine run.

Verdicts are `"within band"`, `"outside band (z = …)"`, `"did not terminate"` and `"experimental"`. The words
`"pass"`, `"tolerance pass"` and `"parity"` belong to the `mesa-26.4.1` engine.

### 5.4 Speed at equal accuracy

The ladder also gives the frozen engine's **cost-versus-error front**: run cost at each resolution against error
relative to the finest point. A `spyres`-engine run with error `ε` and cost `C` is compared with the frozen engine's
interpolated cost at the same `ε`. Each engine's error is measured against its own converged answer, so a deliberate
departure does not count as error:

`S_eq = C_frozen(ε) / C_spyres(ε)`.

The headline is the median `S_eq` over the canaries, under these conditions:

- `full` fidelity; speedups at lower fidelity are reported in their own column and never count;
- same machine, fixed thread counts, a load check before timing;
- the frozen engine in `exact` arithmetic (its only judged mode), the `spyres` engine at its release default;
- gains from changing what a control means (for example a timestep or mesh limit) reported separately and not counted;
- engineering gains (same scheme, better code) and method gains (better scheme) shown in separate columns;
- never a speedup without its ladder comparison.

### 5.5 Coarse runs, confidence and robustness

- **Coarse card**: per canary, cost and band at accuracy `2`, `4` and `8`, and failures at each.
- **Confidence report**: coarse runs flag each evolutionary phase as high or low confidence; the flags are calibrated
  so that the phases that leave the band are flagged low and none flagged high leave it.
- **Robustness**: completion rate over perturbed inlists (parameter grids around the smooth canaries)
  no worse than the frozen engine's; wasted work (rejected tries) no worse than the frozen engine's.

### 5.6 Canaries and coverage

Canaries, in increasing difficulty: `star/timing`, `star/1.3M_ms_high_Z`, `star/1.5M_with_diffusion`,
`star/16M_predictive_mix`, `star/c13_pocket`, `star/20M_z2m2_high_rotation`, late-burning windows of the
core-collapse cases, and `binary/evolve_both_stars`. Varying the mass and
composition of cases that run guards against tuning to the canaries. Release coverage is everything ported by `v0.2.0`: all
106 cases and every bundled code, each within band or under an approved departure. Physics that MESA offers and no case
uses is built as well; each effect left out needs a recorded reason.

### 5.7 Experiments

Each comparison of methods is an experiment whose hypothesis, arms, metrics and kill criterion are recorded and hashed
in a ledger before the run. Every harness run is logged automatically, and summaries report runs started against runs
logged. Dashboards are generated from the ledger.

## 6. Departures

A **departure** is any behaviour of the `spyres` engine that differs from MESA `26.4.1`: a new algorithm, a changed
control meaning, a fixed upstream bug, a different default. It has one of two kinds:

- **`numerics`**: the same equations solved another way. Evidence of equal or better accuracy is enough.
- **`physics`**: another equation, physical input or place where an effect acts. It needs stronger reasons: a physics
  argument with a source, an exact solution, conservation, or a converged answer. Closeness to MESA is no evidence for
  it. In doubt, a departure counts as `physics`.

1. **Record.** Each departure has a row in the migration map: an id, the kind, the mechanism, the controls and outputs it
   affects, the evidence (scorecard and ledger links), and the deferred-register issue it implements, if any.
2. **Approve.** The project lead approves departures in per-phase batches, from a generated one-page summary with the
   evidence attached. Unapproved departures do not reach `main`.
3. **Name.** A changed algorithm takes a new name; an upstream routine name is never reused for a different algorithm.
4. **Keep the frozen record.** A deferred-register issue implemented in the `spyres` engine stays open and is labelled
   `implemented-in-spyres`, because frozen-engine code and ledgers cite it.
5. **Flags.** During development a departure may sit behind a temporary experiment flag with an expiry and a ledger
   id. No experiment flag is live at a release tag. Speed-preset levels are released settings, not flags.
6. **Users.** Each release lists its departures, generated from the map.

## 7. Releases

| Release | `spyres` engine |
| :-- | :-- |
| `v0.2.x` (optional preview) | the engine on the canary cases as the opt-in setting `engine = "spyres-preview"`; default stays `mesa-26.4.1` |
| `v0.3.0` | default engine; everything ported by `v0.2.0` within band or under approved departures; speed preset released; departures listed |
| `v0.4.0` | Python/PyO3 front end, public API, UI/UX, full plotting and documentation built on the configuration schema |
| `v0.5.0` | JAX vectorization and automatic differentiation, using the `Real`-generic kernels as the specification |
| `v0.6.0` (optional) | speed up the `mesa-26.4.1` engine with its output unchanged; all 106 cases still bit-identical, and measurably faster (`#2235`) |

A later MESA release becomes a new frozen engine (`mesa-<version>`), built with the same procedure as `v0.1.0`.

## 8. What this page does not claim

No speedup, accuracy figure or coverage count is stated here. Such numbers come only from generated scorecards and the
experiment ledger. Literature behind individual methods is cited in the component notes once checked.
