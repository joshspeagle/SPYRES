# Capture format v1 (`spyres-capture/1`)

Status: design, v0.3.0 lab (`#2219`, package `I0.9` of `#2205`). This page fixes the snapshot manifest written by
`python -m spyres.lab.capture` and read by the Rust crate `spyres-next-capture`, records what the frozen
`mesa-26.4.1` engine can emit through its existing switches, and lists what it cannot. It records no results.

## 1. Purpose

The prototypes of the [`spyres` engine](spyres-engine-v030.md) replay real frozen-engine steps: Newton iterations
(`P-NEWTON`), linear solves (`P-LIN`), per-zone kernels (`P-KERN`), burns (`P-BURN`), split operators (`P-SPLIT`) and
diffusion (`P-DIFF`). A **capture** takes their inputs from the frozen engine without changing it: the frozen engine is
run unmodified, with diagnostic switches it already has, and its outputs are collected into a local **snapshot
directory** with a manifest. Snapshots stay on the machine that made them and are never committed; only the recipe
(`benchmarks/v030/capture_targets.toml`) and the format are.

## 2. What the frozen engine emits

| Facility | Switch | What it writes | Used by `I0.9` |
| :-- | :-- | :-- | :-- |
| Solver step dump | `SPYRES_STEPDUMP=<file>` with `SPYRES_STEPDUMP_FIRST`, `_STEPS`, `_STAGE`, `_OCCURRENCE`, `_NSTARS`, `_EVERY_CALL` (`spyres-star/src/io/stepdump.rs`) | Text records, every value as the hex of its IEEE-754 bits. At the first solver call of each model (every call with `_EVERY_CALL`): `STATE` (the solver variables `xh` and mass fractions `xa` per zone), `DM` (cell mass), `AUX` (ten microphysics outputs) and `EQU` (residuals per zone and equation). At every call: `CALL` (`dt`, residual norms). Per Newton iteration: `CORR`, `NEWTON`, `FOLD`, `TRY` (line search) and `RESID` scalars. Plus `NAMES`/`EQNAMES` (solver layout), `RUN`, `DONE`, `RESTART` | Yes: start states, microphysics inputs and outputs, initial residuals, solver scalars |
| Jacobian extra | `SPYRES_STEPDUMP_XTRA_JAC_ZONES=<zones>` (`spyres-star/src/solver/henyey.rs`) | `XTRA JAC_L`/`JAC_D`/`JAC_U` per Newton iteration, at the listed 1-based zones and ranges (`1:100000` covers all), as the blocks go to the linear solve; also `XTRA MLT_*` face values and one `XTRA SCALAR_*` line. The records carry no star id | Yes: assembled Jacobians |
| History | always, under the `spyres trace --out` directory | `LOGS/history.data`, one row per model (every model unless `--respect-intervals`) | Yes: start-of-step age (`star_age`) |
| Saved models | inlist `save_model_when_terminate`, kept with `--keep-artifacts` | `.mod` text files (for example `tams.mod`) | Kept as artifact files; not parsed by the v1 loader |
| Photos | inlist `photo_interval`, kept with `--keep-artifacts` | Fortran unformatted restart files (`photo_out.f90` layout) | Not used in v1; a restart anchor for later captures (section 8) |
| Replay tap | `SPYRES_REPLAY_TAP` (`spyres-star/src/io/replay_tap.rs`) | Per-call `GETR`, `TDC`/`MLT` and `EOS` argument records | No: needs the `replay-tap` Cargo feature, which the release wheel does not enable; setting the variable on such a build is an error |
| Phase tap | `SPYRES_PHASE_TAP` | XOR digests of states around relax and remesh phases | No: digests, not values |
| Step trace | `SPYRES_STEP_TRACE` | JSON lines of per-attempt telemetry | No: no per-zone values |

With `SPYRES_STEPDUMP_STAGE` set, the frozen step loop stops once the window is complete, so a window late in a part
costs the steps up to it and no more. Each window is one engine run; one dump holds one contiguous window.

## 3. Snapshot directory

```
<capture root>/<suite>/<case>/p<part>_<window>/
    manifest.toml          the manifest (section 4)
    stepdump.txt           the step dump, filtered (section 7)
    trace/LOGS/history.data
    trace/...              the rest of the spyres trace output, not listed
    engine.log             engine standard output and error
```

The capture root is `--capture-dir`, else `$SPYRES_LAB_CAPTURE_DIR`, else `.spyres-lab/captures` under the working
directory (git-ignored). Only files listed in the manifest are verified and read.

## 4. Manifest

`manifest.toml` is TOML. Floats are written with shortest round-trip digits, so they read back bit for bit. Readers
reject a wrong `schema`, an unknown role, facility or quantity, a path that leaves the snapshot, a malformed or
duplicate file entry, and a snapshot entry naming an unlisted step dump. Unknown keys are allowed.

| Key or table | Content |
| :-- | :-- |
| `schema`, `writer`, `created_at` | `"spyres-capture/1"`, the writing program, UTC time `YYYY-MM-DDTHH:MM:SS.ffffffZ` |
| `[engine]` | `name` (`"mesa-26.4.1"`), `version` and `version_line` (from `<engine> --version`), `commit` (`--engine-commit` or `$SPYRES_LAB_ENGINE_COMMIT`, else empty), `command`, `numerics_mode` (`"strict"`) |
| `[case]` | `suite`, `case`, `target`, `part` (1-based solver stage with `MESA_SKIP_OPTIONAL`), `part_inlist`, `skip_optional`, `op_split_burn`, `rotation` |
| `[request]` | the window (`window`, `first_model`, `last_model`, `keep`, `occurrence`, `every_call`, `jacobian_zones`, `jacobian_iterations`, `artifacts`, `status`), the unfiltered dump's SHA-256 and size, `missing_models`, `incomplete_models`, `missing_artifacts`, and `[request.env]` with every switch as set (the snapshot path written `<snapshot>`) |
| `[conventions]` | zone order and indexing, float encoding, variable order, Jacobian storage, scaling and block meaning, row pairing, the meaning of the start state (section 6) |
| `[layout]` | `nvar`, `nvar_hydro`, `species`, `variables` and `equations` (frozen slot order), `species_names` (network order; empty when composition is not in the Newton system), `aux_columns` |
| `[units]` | unit of every captured quantity |
| `[dump]` | `runs`, `done`, the dump's `#` header lines, `models` present, `skipped_records` (record types read but not stored) |
| `[[files]]` | `path` (relative, `/`-separated), `role` (`stepdump`, `history`, `artifact`, `engine_log`), `facility` (`stepdump`, `history`, `photo`, `model`, `replay_tap`, `log`), `sha256`, `bytes` |
| `[[snapshots]]` | one per captured solver call: `star`, `model`, `call` (1-based within the model; retries count up), `nz`, `dt_s`, optional `age_start_s` and `age_source`, `quantities`, `jacobian_iterations` (iterations with complete blocks), `file` |
| `[[gaps]]` | `quantity`, `reason`: what this window could not capture |

### 4.1 Quantities

| Quantity | Present when | Source |
| :-- | :-- | :-- |
| `start_state` | the call has `STATE` and `DM` for every zone | `STATE`, `DM`, `CALL` |
| `micro_inputs` | as `start_state` | `ln rho`, `ln T` and mass fractions of `STATE`: the inputs of the `AUX` evaluation |
| `aux_outputs` | as `start_state` | `AUX`: `Peos`, `opacity`, `gradT`, `gradr`, `grada`, `eps_nuc`, `mlt_vc`, `chiRho`, `chiT`, `Cp` |
| `residual_initial` | as `start_state` | `EQU` at the call, before the first linear solve |
| `solver_scalars` | the call has iteration records | `CORR`, `NEWTON`, `FOLD`, `TRY`, `RESID` |
| `jacobian` | an iteration has blocks for every zone | `XTRA JAC_*` |
| `burn_inputs` | as `start_state`, and the part does not burn operator-split | the start state of hot zones (selected by the loader) and `dt` |
| `age` | the history has the row of model `m - 1` | `star_age` (yr) times 31557600 s/yr |

## 5. Units

All values are CGS and copied bit for bit. `lnd` is ln(rho / (g cm^-3)), `lnT` is ln(T / K), `lnR` is ln(r / cm) at the
outer face of the cell, `L` (erg s^-1) and `v` (cm s^-1) also sit at the outer face, `xa` are mass fractions, `dm` is
in g, `dt` and ages in s. Residuals are the frozen engine's scaled residuals (dimensionless). The `AUX` units are in the
manifest's `[units]` table.

## 6. Mapping onto the new engine

The loader (`spyres-next-capture`, module `mapping`) maps by name, never by position, and every rule is tested.

- **Zones.** Frozen zone `z` (1-based, surface first) is new zone `k = z - 1` (surface first, `state.rs`); no
  reversal.
- **Variables.** `lnd`, `lnT`, `lnR`, `L` and `v` map to `StructVar::{LnRho, LnT, LnR, Lum, Vel}`; the slots after
  `nvar_hydro` map to `VarClass::Composition(s)` in network order. Any other frozen variable (`u`, `w`, `Hp`,
  `alpha_RTI`, `w_div_wc`, `j_rot`) has no field in `State` and is an error. Angular velocity is not a frozen solver
  variable, so `State::omega` is `None`.
- **State.** `dm` from `DM`; `dt` from the call; `model_number` is the dumped model minus one (the start state is the end
  of model `m - 1`); `age` from the manifest. The start state is the solver state at the call: after remeshing and any
  operator-split burn of the step, before the first Newton correction.
- **Rows.** Frozen equation slot `i` is paired with variable slot `i` (`star/private/alloc.f90:2372-2386`; for example
  `dv_dt` with `lnd` in a hydrostatic model, `dlnd_dt` with `lnd` with hydrodynamics). The new layout's rows for a class
  are the equations for it, so one permutation, from new position to frozen slot, maps rows and columns.
- **Blocks.** Frozen blocks are row-major, `(k * nvar + i) * nvar + j`; `BlockTridiagonal` blocks are column-major,
  `(k * n + j) * n + i`. Frozen `lblk` (`d equ(k) / d x(k-1)`) is the new `lower` and `ublk` (`d equ(k) / d x(k+1)`)
  the new `upper`. Padding rows to the solver's block size get unit diagonal entries and zero residual.
- **Scaling.** Frozen Jacobian entries are partial derivatives times `x_scale(j, k_var)`, and the loaded system is that
  scaled system, unchanged: a solve gives the scaled correction. `frozen_x_scale` rebuilds `x_scale` (`max(|x|, 1)`
  for structure, `max(xa, xa_scale)` for species) from `STATE`; for species it equals the frozen value only where no
  operator-split burn changed `xa` before the solve.

## 7. Recipe and command

The recipe `benchmarks/v030/capture_targets.toml` (`spyres-capture-targets/1`) lists targets (case and part) and their
windows. A window has a contiguous `models` range (one engine run), an optional `keep` list (the dump is filtered to
those models afterwards), `every_call`, `jacobian_zones`, `jacobian_iterations` (Jacobian records of later iterations
are dropped), `artifacts`, `optional` and `status` (`ready`, or `provisional` when its model numbers must be confirmed
from a first capture).

```bash
python -m spyres.lab.capture list
python -m spyres.lab.capture plan [TARGET[:WINDOW] ...] [--engine-cmd CMD] [--capture-dir DIR]
python -m spyres.lab.capture run  [TARGET[:WINDOW] ...] [--engine-cmd CMD] [--capture-dir DIR] \
    [--threads N] [--nice N] [--engine-commit SHA] [--keep-raw] [--include-optional]
python -m spyres.lab.capture verify SNAPSHOT_DIR ...
```

The engine command is `--engine-cmd`, else `$SPYRES_LAB_ENGINE_CMD`, else `spyres`; it must provide the frozen
engine's `spyres trace`. `run` refuses a non-empty snapshot directory, writes the dump to `stepdump.raw.txt`, filters
it into `stepdump.txt`, hashes the files, writes the manifest, verifies every hash, and reports missing or incomplete
models (exit status 1).

## 8. Gaps and options

| Gap | Affects | Options |
| :-- | :-- | :-- |
| Residual vectors after the first Newton iteration | `P-NEWTON`, `P-LIN` chord tests | (a) Recompute: rebuild the state from a capture and evaluate residuals through the frozen star crate used as a library from lab code (the Python binding already exposes `RustStarModel.eval_equations`, returning `equ`, the three blocks and `x_scale`); exact only if the step setup is reproduced, which the captured iteration-1 Jacobian checks. (b) Replay the captured Newton scalars (`CORR`, `RESID`) as the reference sequence. Recommended: (a), validated bit for bit against `EQU` and `XTRA JAC` of iteration 1. |
| Burn inputs where the part burns operator-split (12M part 6) | `P-BURN` | `STATE` mass fractions are post-burn. (a) Use the previous model's end state from a photo or saved model and repeat the step's remesh through the frozen crates as a library. (b) Use `STATE` of the call as a post-burn reference and the frozen `burn1_zone` called as a library on reconstructed inputs. (c) Add an inlist overlay with `photo_interval = 1` over the window (an input change, not a code change) and restart from photos. Recommended: (c) for inputs, with the frozen burn as a library for outputs. |
| Angular velocity | rotation targets (20M, 12M) | Not a solver variable. Read it from photos (decode the photo layout in lab code) or from profiles (decimal, inexact). Recommended: a photo decoder in a later loader version. |
| Full microphysics outputs with partials | `P-KERN` | `AUX` holds ten fields. Recompute EOS, opacity, neutrinos and rates from `micro_inputs` through the frozen microphysics crates used as libraries; this reproduces the frozen values where the call order is reproduced. |
| Jacobians at arbitrary models without a run | `P-LIN` | The Jacobian extra needs a run to the model. Restart near the model from a photo (`spyres trace --photo`), or use the recompute path of the first row. |
| Size of full Jacobians at nvar 27 | `P-LIN` | About 320 MB per iteration at 2100 zones, written for every iteration before filtering. Capture one model per window and keep only the first iterations (`jacobian_iterations`). |
| Retries without per-zone records | `P-NEWTON` retry studies | Use `every_call = true`; otherwise a retried call has scalars only and the loader reports its state as missing. |

## 9. Not verified

The loader and the command are tested on synthetic dumps in the documented layout (`tests/fixtures/lab_capture/`)
and with a stand-in engine command. No capture of the frozen engine itself has been made yet: the frozen engine was not
runnable where this package was written. Three points must be checked on the first real capture: that `STATE` at a
call equals the frozen `xh_start` for the structure variables (assumed by `frozen_x_scale`); that the dump stops the
run after the window when only `SPYRES_STEPDUMP_STAGE` is set (without `spyres trace --compare`); and that
`XTRA JAC_*` records of the last zone carry no upper block, as the frozen source writes them.
