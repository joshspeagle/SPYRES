# Lab profiles v1 (`spyres-profile-map/1`)

Status: design, v0.3.0 lab (`#2215`, part of `#2205`). This page describes how the lab records sampling profiles of the
frozen `mesa-26.4.1` engine and folds them into component buckets, as [the `spyres` engine design](spyres-engine-v030.md)
asks for when ranking where the frozen engine spends its time. It records no results; profile results live in the
[experiment ledger](experiment-ledger-v1.md).

## 1. What a profile is for

The frozen engine may carry no added counters (rules §4), so its cost by component is measured from outside: by its
own `show_times` timers ([timing harness](lab-timing-v1.md)) and by a sampling profiler. The timers exist only for the
`star` step loop and only when an inlist turns them on; a profile covers any case, any phase, binary runs and setup,
and names the functions inside each component. A profile is folded into **buckets** that follow the timers, so the two
can be compared on the case that has both (`star/timing`).

## 2. Running

```bash
python -m spyres.lab.profile run <suite> <case> --out-root DIR [--max-steps N | --window FIRST:LAST] [--phase TEXT]
python -m spyres.lab.profile run --target NAME --out-root DIR
python -m spyres.lab.profile targets
python -m spyres.lab.profile fold PROFILE [--map PATH] [--show-times STDOUT] [--json-out PATH]
python -m spyres.lab.profile table RECORD... [--md-out PATH]
```

The engine command is `--engine-cmd`, else `$SPYRES_LAB_ENGINE_CMD`, else `spyres trace`, as for the timing harness;
the profiler is `--samply`, else `$SPYRES_LAB_SAMPLY`, else `samply`. Every thread variable is pinned (`--threads`,
default 1), the run is started under `nice` (`--nice`, default 10), and the rate is `--rate` (default 499 Hz, a prime
so that sampling does not lock onto a periodic part of the step loop). The machine load is recorded before each run but
does not stop it: fractions, unlike timings, do not need a quiet machine. Exit status 1 means the run or the fold
failed, or 5% or more of the step CPU time was left unbucketed.

Two kinds of run:

- **From the start**: `samply record --save-only` launches the engine, so setup and the step loop are both sampled.
  `--max-steps` caps each stage, which profiles a window at the start of a stage. `--timeout-sec` sends `SIGINT`, so
  the engine stops and the profiler still saves what it recorded.
- **A model window** (`--window FIRST:LAST`): the engine starts unprofiled; the runner polls its history file
  (`binary_history.data` for a binary run, else the primary star history) and, when the last fully written row reaches model
  `FIRST`, attaches `samply record --pid` to the busiest process of the engine's process tree. At model `LAST` the
  profiler gets `SIGINT` (it then saves) and the engine is stopped. This profiles any phase of a long stage without
  paying the profiler's overhead before it. Attaching needs no ptrace permission beyond what
  `kernel.perf_event_paranoid = 1` gives a user over their own processes.

`benchmarks/v030/profile_targets.toml` (`spyres-profile-targets/1`) holds one target per canary: suite, case, the phase
covered in words, and either nothing (the whole stage), `max_steps`, or `window = [first, last]`. Windows keep a
profiled run under about 20 minutes at one thread; each target states which phase it covers, with model numbers read
from the reference histories.

## 3. Symbolication

`samply` saves an unsymbolicated profile (raw library-relative addresses). Symbolication uses `samply` itself:
`samply load --no-open` serves the profiler's symbol API (`POST /<token>/symbolicate/v5`), and the runner asks it for
every address in the profile. For each address it returns the chain of inlined functions with file and line, which the
runner stores innermost first in a sidecar `profile.symbols.json` (`spyres-profile-symbols/1`), so folding never needs
the libraries again. Source paths are normalized to `crates/<crate>/...`, `registry/<crate-version>/...` and
`rustlib/...`: the server reports paths as recorded in the debug information or rewritten by `samply` into forms such
as `cargo:<registry>:<crate>:<path>` and `git:github.com/rust-lang/rust:library/<path>:<commit>`.

The engine must be built with line tables and without stripping, for example by setting
`CARGO_PROFILE_RELEASE_DEBUG=line-tables-only` and `CARGO_PROFILE_RELEASE_STRIP=none` for `maturin build --release`.
This changes no source and no code generation of the frozen crates; the build is for measurement only.

Two alternatives were tried and rejected. The `--unstable-presymbolicate` sidecar of `samply record` keeps one inline
chain per symbol, not per address, so inlined component functions are lost. `addr2line -i` from binutils resolves the
inline chain per address but reports the outermost symbol's name for the innermost frame, so the function whose code is
running is unnamed.

## 4. What a stack can and cannot show

- **Weights.** A sample is weighted by its thread's CPU time since that thread's previous sample (`threadCPUDelta`).
  `samply` samples a thread only while it runs, so time a thread spends blocked has no stack. Elapsed time cannot be
  recovered from the gaps between a thread's samples: parallel regions are much shorter than the sampling interval, so
  the next sample after a wait usually lands in later work.
- **The `rayon` worker.** At one thread the frozen engine still runs its parallel loops on a `rayon` pool thread, whose
  stack does not hold the caller. Those bodies are recognised by the closure environment that the generic frames name
  (`call_once<..., &<path>::<function>::{closure_env#N}>`), or by a fallback rule.
- **Truncation.** `samply` copies 32000 bytes of the sampled stack and unwinds from that copy. Stacks through the
  frozen engine's large frames end early: their innermost frames are right, their outer frames are missing. The fold
  reports the CPU fraction in truncated stacks, those whose outermost frame is not a thread entry.
- **Missing inline records.** An inlined function can be absent from the release build's debug information (the call
  appears directly under its caller's caller). The map anchors such components also on the functions they call.

## 5. The bucket map

`benchmarks/v030/profile_map.toml` (`spyres-profile-map/1`) lists buckets in order. Each has a name, the `show_times`
row it is compared with (if any), a description, and four lists of rules. A rule matches one frame by regular
expressions (Python `re.search`) on any of `function`, `file` (normalized) and `lib`; every given pattern must match. A
stack, innermost frame first, goes to:

1. the bucket of the innermost frame matched by any bucket's **anchor**;
2. else the bucket of the innermost frame matched by any **context** rule;
3. else the bucket of the innermost frame matched by any **fallback**;
4. else the bucket of the innermost frame matched by any **generic** rule;
5. else nothing: it is **unbucketed**.

Within one frame the first bucket in file order wins. Function patterns are written `(^|::)name$`, because a frame is
named by its DWARF name when inlined and by its demangled symbol otherwise.

Anchors are the functions that the engine's `show_times` timers wrap (`TimeBucket` in the `star` crate's timing
module). The timers record self-time: upstream's `update_time` subtracts time spent in nested timers from the outer
one. Charging a stack to its innermost anchor reproduces that convention: `do_eos` inside `set_hydro_vars` is `eos`,
and network calls made by the operator-split burn are `burn`, not `net`. Fallbacks attribute stacks whose anchor frame
is missing (a worker or truncated stack) by the crate or source file of an inner frame, for example `crates/spyres-eos/`
for `eos`. Context rules sit between the two: they name untimed functions called from more than one timed region, such
as `do_brunt_b` (from `set_hydro_vars` and from `do_conv_premix`), so a visible anchor still decides and a truncated
stack goes to the usual caller instead of to the crate of its innermost frame. EOS calls made outside `do_eos` are
anchored to their own timer for the same reason: `fix_d_eos_dxa_partials`, the finite-difference composition partials
of the equations (upstream `hydro_eqns.f90`), is `solve` time. Generic rules name shared numerical crates
(`spyres-autodiff`, used by the equations, the EOS and the convection code), whose frames are innermost in stacks of
every component: they decide only a stack in which nothing more specific is visible, and such stacks go to `solve`.
The fold reports the fractions assigned by each tier and the largest stacks assigned by fallback or generic rules, so
the weight of the weaker evidence is visible.

| Bucket | `show_times` row | Anchors (summary) |
| :-- | :-- | :-- |
| `eos` | `eos` | `do_eos`, `do_eos_inner` and their closures |
| `neu`, `kap` | `neu_and_kap` | `do_neu`, `do_neu_inner`; `eval_kap_all_cells`, `eval_kap_for_range` |
| `net` | `net` | `do_net_inner_with_raw` and the `do_net` closures |
| `burn` | `burn` | `op_split_burn_zones` and its closures |
| `matrix` | `matrix` | `solve_linear_henyey_system`, the block-cyclic solver |
| `mlt` | `mlt` | `set_mlt_vars` |
| `hydro_vars` | `hydro_vars` | `set_hydro_vars_with_skips` |
| `mixing_info` | `mixing_info` | `set_mixing_info_with_skip` |
| `solve` | `solve` | `do_struct_burn_mix` |
| `omega_mix`, `element_diffusion`, `conv_premix`, `adjust_mass`, `remesh` | same names | the timed function of each |
| `io` | `run1_star` | source files of the `star` crate's I/O module |
| `binary` | none | the `binary` crate |
| `step_other` | `run1_star` | the `star_evolve_step` functions |
| `python` | `run1_star` | fallback: the Python interpreter |
| `rayon_idle` | none | fallback: a `rayon` worker between jobs |

**Phases.** A sample whose stack matches a `step_loop` rule (`star_evolve_step`, `binary_evolve_step`) marks the step
loop. The steps phase runs from the first such sample to the last; samples before it are setup and samples after it are
teardown, whatever their stacks. Bucket fractions are fractions of the steps phase's CPU time over all threads. When no
sample matches, every sample counts as steps.

## 6. Records

Each run writes, in its run directory: `profile.json.gz`, `profile.symbols.json`, `stdout.txt`, `stderr.txt`, the
engine's outputs and `record.json` (recipe, metrics, cost and the full fold, including the top functions per bucket and
the largest unbucketed stacks). Run directories hold machine paths and stay local.

The ledger experiment is `lab-profile/mesa-26.4.1` with one arm, `mesa-26.4.1`. Its registered hypothesis is the
acceptance criterion of `#2215`: on every canary less than 5% of the step CPU time is unbucketed. The `run_finished`
row holds the bucket fractions and CPU seconds, the unbucketed, anchor, fallback and truncated fractions, the phase
and window, the map's SHA-256, the `show_times` table when the run printed one with the profile summed by `show_times`
row, and the history rows covered; its cost map holds `steps`, `iterations` and `zone_iterations` of the profiled
history rows. Any failure after the run starts, including a failed fold, still closes the run.

## 7. Comparison with `show_times`

On `star/timing` both measurements exist, and `show_times_profile` sums the profile's fractions by `show_times` row
for a side-by-side reading. They are not the same quantity, and three differences are expected:

- the timers measure elapsed time on the driver thread, which includes waiting for the `rayon` worker to pick up each
  parallel loop; the profile measures CPU time, so components made of many short parallel loops weigh less in the
  profile than in the timers;
- the timers start at `first_model_for_timing`, while the profile's steps phase starts at the first step, so work done
  once in the first step (lazy table loading, for instance) is in the profile only;
- the profile's `rayon_idle` and unbucketed time have no timer row.

## 8. Not covered yet

- Off-CPU (blocked) time is not attributed; that would need scheduler tracepoints, which a user cannot read at
  `perf_event_paranoid = 1`.
- Truncated stacks rely on fallback rules; a larger stack copy would need a change to `samply`.
- Profiles of the `spyres` engine: it counts its own work (`CostCounters`) and is profiled the same way once it has a
  step loop worth sampling.
