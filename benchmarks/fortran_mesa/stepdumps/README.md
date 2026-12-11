# MESA 26.4.1 step dumps

Per-iteration records of MESA's star and RSP solvers, written by `write`
statements that a patch adds to private copies of `star/private/star_solver.f90`
and `star/private/rsp_step.f90`. SPYRES's own trace writes the same records,
and `spyres trace <suite> <case> --compare <dump>` reports the first record at
which the two differ (record type, model, zone, variable, ULP distance). The
patch adds output only: no expression, branch or order of arithmetic of either
solver changes.

| File | Role |
| :--- | :--- |
| `stepdump_patch.py` | The patch text and the record layout (see its docstring). |
| `run_stepdumps.py` | Builds the instrumented overlay of a compiled MESA tree and runs cases with the dump on. |
| `windows.toml` | Mid-run windows worth keeping (case, stage, occurrence, first model, steps, reason). |
| `regenerate_windows.py` | Runs every window of `windows.toml` through `run_stepdumps.py`, one at a time, resumably. |
| `first_divergence_table.py` | First-divergence table over a directory of dumps. |
| `xtra_patch.py` | Opt-in `XTRA` diagnostics (`--xtra star`, `--xtra binary-rlo`), see below. |
| `snapshot_patch.py` | Opt-in `#684` W1 window `.mod` snapshots and per-step wall-clock logging on `star/job/run_star_support.f90`. |
| `phase_tap_patch.py` | Opt-in multi-stage phase taps (`RELAX_*`, `REMESH_*`, `AMR_*`) gated by `SPYRES_PHASE_TAP`. |
| `spyres.testing.compare.stepdump_compare` | The comparison (reads any dump described here). |
| `spyres.testing.compare.phase_tap_compare` | Bitwise sequence comparator for `SPYRES_PHASE_TAP` outputs. |
| `spyres.testing.harness.trace_bisect` | `spyres trace bisect`: the first model whose dump differs, below the harness's first diverging row (see below). |

The bundle builder is `scripts/data/build_mesa_stepdump_windows.py`.

## Running

```bash
python run_stepdumps.py --mesa-dir "$MESA_DIR" --mesasdk-root "$MESASDK_ROOT" \
    --scratch <empty directory> --out <output directory> \
    [--steps 3] [--first-model N] [--occurrence K] [--stage S] \
    [--keep-running] --cases star/<case> [binary/<case> astero/<case> ...]
```

The first call builds the overlay under `--scratch`; later calls pass
`--reuse-overlay`. Linking may need `LIBRARY_PATH` to point at a `libz` the SDK
can use. `run_stepdumps.py` pins `OMP_NUM_THREADS=4` to match the 4-thread
MESA `26.4.1` reference runs (including all RSP cases) and errors if
`OMP_NUM_THREADS` is pre-set to another value; this covers the 4-thread runs
only (excluding the three 2-thread reference runs recorded in `PROVENANCE.json`,
such as `make_pre_ccsn_13bvn` and `1.4M_ms_op_mono`). Output is
`<out>/<suite>/<case>.stepdump`: `#` header lines (MESA version, compiler, SDK,
thread count, the window, the inlist hashes), then the records.

## Choosing the window

By default the dump holds the first 3 models of each star in every process of
the case. These options place a longer or later window.

| Option | Environment variable of the patch | Meaning |
| :--- | :--- | :--- |
| `--steps N` | `SPYRES_STEPDUMP_STEPS` | Distinct consecutive model numbers dumped per star. |
| (from inlists) | `SPYRES_STEPDUMP_NSTARS` | Expected stars (`1`..`16`, default `1` when unset; invalid values error; `2` when a binary case sets `evolve_both_stars = .true.`, or `num_stars` for a `star` case with `inlist_multi_stars_job` such as `star/twin_studies`). `DONE` and `SPYRES_STEPDUMP_STOP` wait until every expected star `1..N` has dumped `SPYRES_STEPDUMP_STEPS` models. |
| `--first-model F` | `SPYRES_STEPDUMP_FIRST` | The window opens when the model number crosses `F`; models below `F` are never written. |
| `--occurrence K` | `SPYRES_STEPDUMP_OCCURRENCE` | The window opens at the K-th crossing of `F` (default 1). |
| `--stage S` | `SPYRES_STEPDUMP_STAGE` | Dump only the S-th process of the case that calls the solver (default every process). |
| `--keep-running` | (omits `SPYRES_STEPDUMP_STOP`) | Let the run continue after the window instead of stopping it. |

Each `./rn` stage is a separate process, and the patch numbers them by the
`RUN` records already in the output file, so `--stage 2` of a case with
two inlists is the second `RUN` section. Processes before the selected one run
to completion (they write a `RUN` line and nothing else); the selected one
stops after its window, unless `--keep-running` is given.

### Restarted model numbers

The model number crosses `F` when it rises from below `F` to `F` or past it,
and when it restarts (drops below the previous model number) at `F` or above.
A case whose model numbers restart inside one process (a relax phase, then the
evolve phase) crosses `F` once per phase. `star/wd_stable_h_burn`
relaxes through models 1..84 and then evolves from model 1 again, so model 70
occurs twice:

```bash
# relax phase, models 70..81 (the first crossing of 70)
... --first-model 70 --steps 12 --cases star/wd_stable_h_burn
# evolve phase, models 70..81 (the second crossing of 70)
... --first-model 70 --occurrence 2 --steps 12 --cases star/wd_stable_h_burn
```

In `star/make_planets` stage 2 a relax phase is followed by an evolve phase
that restarts at model 1, so the restart is the second crossing of model 1.
This window selects evolve models 1..3, the same models on both sides:

```bash
... --stage 2 --first-model 1 --occurrence 2 --steps 3 --cases star/make_planets
```

A case with several relaxes before its evolve phase crosses `F` once per
relax that restarts the numbering at or above `F`, so its occurrence for the
evolve phase is larger; count the restarts in the case before choosing `K`.

Counting a restart as a crossing changes nothing for a window with
`--occurrence 1`, or for one whose restarts all land below `F`: the first
crossing, and every rise from below `F`, are counted as before. It lets a
window open at the first model of an evolve phase, which a rise alone cannot
reach when the numbering restarts at `F` itself (`F = 1` after a relax phase).

Before `--occurrence` existed, the first form was the only one, and reaching
the evolve phase meant a window long enough to include the relax models
(`--steps 27`) and separating the two by hand. A window that is not full when
the numbering restarts resumes at the next crossing of `F`, so it never holds
models below `F`.

### Later stages

```bash
# second ./rn stage of star/ns_h, models 90..101
... --stage 2 --first-model 90 --steps 12 --cases star/ns_h
# the whole second stage from its first model
... --stage 2 --first-model 1 --steps 22 --cases star/ns_h
```

### Letting the run finish

`--keep-running` leaves the process running after the window, for a run whose
later output is wanted next to the dump (histories, terminal output in the
case's scratch copy). The `DONE` record is written once either way, when every
expected star has dumped its last model (default star 1; both stars 1 and 2 for
two-star binaries with `evolve_both_stars = .true.`).

A window that ends on the last model of its stage never meets a later model,
so the patch cannot write `DONE` there. With `--stage` (and no
`--keep-running`) `run_stepdumps.py` watches the raw file: when the selected
process has written records and the next stage has started, or the whole run
has exited, it appends `DONE`, and in the first case stops the remaining
stages. A stage that ends before the window opens gets no `DONE`.

## What is recorded

The `#` header carries `steps_per_star`, `expected_stars`, `first_model`,
`occurrence` and `stage` (`all` when every process is dumped), so a dump says
which window it
is. Records are documented in `stepdump_patch.py`. A dump is written complete;
the comparison tolerates record types it does not know (diagnostic records
from a locally patched solver, for example): it skips them, counts them per
type, and prints the counts in its report. Only the first `RUN` section that
holds records is compared.

### Nonlinear RSP solver records

Cases with `RSP_flag = .true.` run `HYD` (`star/private/rsp_step.f90`,
`rsp_hyd.rs`) instead of `star_solver` (`#963`). On the first RSP model of a
star they write `NAMES` (`6 6 0 nz T RSP_w erad Fr r v`) and `EQNAMES`
(`5 equ_T equ_w equ_erad equ_Fr equ_r`). Each retry attempt emits `CALL` at
`iter = 1` (after `eval_vars` and `eval_eqns`, with RMS and signed max over the
`5 * nz` cell residuals), followed by `RSP_TRY` (`num_tries dt R_center P_surf`),
and on the first attempt of each model writes per-zone `STATE`, `DM`, `RSPAUX`
(`Vol Pgas Prad egas csound Cp QQ opacity Hp_face Y_face PII Pvsc Ptrb Chi Eq
COUPL Lc Lt Uq`), and `EQU`. Each iteration then writes `RSP_SOLVE` (linear-system
step `DX` norm, max, and 1-based `(zone, eq)` argmax before `apply_corrections`)
and `RSP_CORR` (`EZH`, `DXXT`, `DXXC`, `DXXE`, `DXXL`, and the 4 argmax zones),
and iterations `iter >= 2` emit `RSP_RESID` (`num_tries iter conv residual_norm
max_residual k j`, including `conv = 1` right before returning).

These `HYD` records cannot see:

- row `1` of the `N = NV * NZN + 1` linear system (the `R_center` boundary row),
  which is excluded from `stepdump_rsp_stats` norms and maxes over the
  `5 * NZN` cell rows;
- the `rand(s)` draw that reseeds `RSP_w(k)` inside `apply_corrections` when
  `RSP_w(k) + EZH * dx(iw) <= 0` (the post-reseed state enters `RSP_CORR`, not
  the draw itself);
- `iter == 1` residuals in `RSP_RESID` (only `CALL` records them at `iter = 1`);
- retry rollback (`doing_retry` / `restore_start_vars` between failed tries) or
  post-`HYD` updates (`rsp_set_Teff`, energy accounting, step acceptance);
- zone luminosity `Lr` (`s% L` / `model.lum`), which is not dumped (`STATE`
  holds `T`, `RSP_w`, `erad`, `Fr`, `r`, `v`, and `RSPAUX` holds `Lc`, `Lt`,
  `Fr`, `Uq`, not `L`).

## Opt-in diagnostics (`XTRA` records)

`xtra_patch.py` adds write statements for scalars the default records do not
hold. Nothing changes unless `--xtra` is given: the default overlay, dump
records and bundles are as before, and the comparators skip the extra record
types (counting them). The overlay under `--scratch` is built once with the
chosen options, so pass the same `--xtra` choices on every run that reuses it.
The full record list is in the docstring of `xtra_patch.py`.

### `--xtra star`: solver scalars

Tagged records in the step-dump file, one value per line:
`XTRA <tag> model iter j k hex decimal` (hex is the binary64 bit pattern,
decimal 17 significant digits). They hold, per equation `j`, the sum and the
maximum (with its zone) of `|equ(j,k)|` at the initial residual evaluation
(`iter` 0) and after each accepted correction, the sum of `|soln(j,k)|` per
correction, and the `M_center`, `R_center`, `L_center`, `xmstar` and `mstar`
values at solver entry. `--xtra-zones` adds per-zone values (the equations and
`lnd lnT lnR L Peos opacity gradT gradr mlt_vc Cp energy` after each
residual evaluation); `--xtra-corr-zones` (default: the same list) adds
`soln` and `dx` at each correction.
At the `--xtra-corr-zones` zones the dump also holds the Jacobian blocks
as `solve_equ` hands them to the factorization: `JAC_L` (`k > 1`), `JAC_D`
and `JAC_U` (`k < nz`), written `XTRA <tag> model iter i j k hex decimal`
with `i` the equation, `j` the variable and `iter` the solver iteration.
SPYRES writes the same records when `SPYRES_STEPDUMP_XTRA_JAC_ZONES`
names the zones (for example `1:3`), so the two can be compared block by
block.

```bash
python run_stepdumps.py --mesa-dir "$MESA_DIR" --mesasdk-root "$MESASDK_ROOT" \
    --scratch <empty directory> --out <output directory> \
    --xtra star --xtra-zones 36,37,262,474:481 --xtra-corr-zones 1,262,474:481 \
    --stage 2 --first-model 9 --steps 3 --cases star/make_planets
```

`residual_norm` of the `CALL` and `RESID` records is MESA's `sizequ`
(`star/private/solver_support.f90`), which divides a weighted sum by a term
count that is not simply `nvar * nz`. With `do_burn` or `do_mix` on, the first
block adds all `nvar` equations over `nz` zones, then a second block adds the
`nvar_chem` chemistry equations (`j > nvar_hydro`) to both the sum and the term
count again, so upstream counts the chemistry equations twice:

```
residual_norm = (sum_{j=1..nvar} S_j + sum_{j>nvar_hydro} S_j)
                / ((nvar + nvar_chem) * nz),    S_j = sum_k |equ(j,k) * w(j,k)|
```

(`w` is `residual_weight`, 1 unless an equation sets it.) For
`star/make_planets` stage 2, `nvar = 12` and `nvar_chem = 8`, so the divisor is
`20 * nz`; the printed `RESID_EQUSUM` values reproduce the `RESID` norms to
rounding (`1e-15` relative). With neither `do_burn` nor `do_mix` only the
`nvar_hydro` equations count, and `convergence_ignore_equL_residuals` removes
`j = equL` from the sum and `nz` from the count. `max_residual` is the
maximum of the same weighted terms, which is the `RESID_EQUMAX` maximum while
the weights are 1.

### `--xtra binary-rlo`: implicit mass-transfer iterations

Records `XTRA <tag> model rlo_iter name hex decimal` in
`<out>/binary/<case>.xtra` (cgs; `mdot` is negative for mass loss) for each
iteration of the implicit scheme: current and explicit `mdot`, the function
`f`, the brackets `mdot_lo`/`mdot_hi` and their function values, whether
`pick_mdot_for_implicit_rlo` tries `find0_quadratic` or bisects, the result and
`ierr` of `find0_quadratic` before and after the `find0` fallback, and the next
`mdot` before and after the maximum-rate clamp. The bracket records are
written after the `num_tries == 1` reset, so iteration 1 shows the reset
values; an iteration that ends within tolerance has `RLO_CALL` and
`RLO_RESULT_in_tol` only. `--xtra-binary-models FIRST:LAST` is required; the
run proceeds to model `LAST` (it is not stopped by the step-dump window) and
stops there.

```bash
python run_stepdumps.py --mesa-dir "$MESA_DIR" --mesasdk-root "$MESASDK_ROOT" \
    --scratch <empty directory> --out <output directory> \
    --xtra binary-rlo --xtra-binary-models 102:102 \
    --cases binary/wind_fed_bhhmxb
```

## Comparing

```bash
spyres trace star <case> --out <dir> --compare <dump>.stepdump \
    --allow-unsupported-controls
python first_divergence_table.py --dumps <dir of suite/case.stepdump> \
    --work <scratch> --markdown-out table.md --json-out table.json
```

SPYRES's own dump (`crates/spyres-star/src/stepdump.rs`) takes the same
window selectors as the MESA patch, through `spyres trace --compare`:

| `spyres trace` option | Environment variable | Meaning |
| :--- | :--- | :--- |
| (from the dump) | `SPYRES_STEPDUMP_STEPS` | Models dumped per star. |
| (from the dump / case) | `SPYRES_STEPDUMP_NSTARS` | Expected stars (`1..16`, validated from `# expected_stars:` against case inlists, else inferred for legacy `v2` dumps from first-`RUN` star IDs and case inlists). |
| (from the dump) | `SPYRES_STEPDUMP_FIRST` | First model of the window. |
| `--occurrence K` | `SPYRES_STEPDUMP_OCCURRENCE` | The window opens at the K-th crossing of the first model (the same rule as the MESA patch: a rise to it, or a restart that lands at or above it). |
| `--stage S` | `SPYRES_STEPDUMP_STAGE` | Dump only the S-th stage that reaches the solver. Earlier stages run without dumping and uncapped; the run stops after the window. |

Without the options, `trace --compare` takes the stage, occurrence, and
expected star count from the MESA dump's `# stage:`, `# occurrence:`, and
`# expected_stars:` header lines, validating `# expected_stars:` against the
case's inlists (and falling back to first-`RUN` star IDs plus case inlists
only for legacy `v2` dumps lacking `# expected_stars:`, including multi-star
cases in one `RUN` section such as `star/twin_studies`), so a window dump
compares against the run that matches it. For a `star` window at the start
of the run whose header names no stage, the stage is the first `RUN` section
of the MESA dump that holds records, so earlier stages run to their own end
and only the dumped stage stops after the window; `binary` and `astero` runs,
which mark no stage boundaries, stop at the window length instead. The SPYRES
dump records the
same header lines, plus `# restarts: recorded` and a `RESTART id model
previous` record at every drop of a star's model number in the dumped stage
(written whether or not the window is open; the comparison skips it). A stage is one `./rn` inlist stage that reaches the solver,
as a MESA process counts once it writes a `RUN` record. Only the `star` runner
marks stage boundaries, so `--stage` above 1 is for `star` cases; a later stage
of a `binary` or `astero` case is skipped by `first_divergence_table.py`.
The case-run workflow passes both options from the window id.

## Bisecting to the first differing model

`spyres trace bisect` finds the first model whose step dump differs, below
the first history row at which the harness sees the case leave tolerance:

```bash
spyres trace bisect star/<case> --work-dir <dir> [--stage S] \
    [--first-div-model D | --harness-json case_table.json] \
    [--spyres-src <worktree>/src] [--run-prefix "<scheduler wrapper>"] \
    [--mesa-dir "$MESA_DIR" --mesasdk-root "$MESASDK_ROOT" --mesa-scratch <dir> \
     --mesa-prefix "<scheduler wrapper>"]
```

1. The upper bound is the harness's `first_diverging_step` `D` plus one,
   since the history row of model `D` is written after its step and a
   difference in the timestep chosen there first appears in the `dt` of the
   next `CALL` record. Without `--first-div-model` or `--harness-json` the
   bisect runs `spyres harness run --cases <suite>/<case>` into the work
   directory.
2. MESA dumps already on disk are compared first, the one nearest the middle
   of the interval first: the start-of-run dump of `mesa_stepdumps`, the
   windows of `mesa_stepdump_windows`, directories given with `--mesa-dumps`,
   and windows an earlier bisect made in its work directory. Only windows of
   the selected stage at occurrence 1 count. A bundle that is not fetched,
   or a `--mesa-dumps` directory that does not exist, is an error;
   `--skip-bundle <name>` leaves a bundle out on purpose.
3. When none of them falls in the interval, one MESA window is made with
   `run_stepdumps.py`: a window covering the whole interval when it holds at
   most `--max-window` models (default 100), so that one MESA run finishes the
   bisect, else `--probe-steps` models (default 3) from its middle. Without
   `--mesa-dir` the bisect prints the `run_stepdumps.py` window options and
   exits with status 3; make the window with that `--out` and run the same
   bisect again.

Each comparison is one `spyres trace --compare` run over the window, with
`--stage` and `--occurrence 1` passed explicitly. A window that agrees moves
the lower bound to its last model; one that differs moves the upper bound to
its first differing model, and the lower bound to the model before it when
the window's earlier models agree. For a binary the first differing model is
the earliest over both stars. The bisect stops when the bounds are adjacent
or the differing model is the first model of the run, and prints that model
with the comparison report (record type, position, zone, field, both values
in decimal and hexadecimal, ULP distance). The zone records of a model are
compared before its solver records, so a different timestep first shows as
different residuals (`EQU`); when the `dt` of that model's first `CALL`
differs, the report adds a line with both values and their ratio. It assumes
a difference persists once present; a difference that disappears again is
reported where a window found it.

A SPYRES run that the engine ends before the window's last model compares
as a `missing` model, a difference like any other. A run that was stopped
(timeout, `--max-rss-gb`) or failed (`status=` other than `ok` in the trace
summary line) decides nothing: its dump may be cut short, so the bisect stops
with status 1, records nothing for that window, and can be run again with a
larger budget.

**Restarted model numbers are not supported.** A window opens at the first
crossing of its first model, and in a case whose numbering restarts within a
stage (a relax phase, then the evolve phase) the K-th crossing of a model
depends on the model, so windows could land in another phase than the one
the harness compares. SPYRES's dump records every drop of the numbering
within a stage, before or inside the window, as a `RESTART id model previous
stage` record (header line `# restarts: recorded`; the comparison skips the
record). Before any window the bisect scans the whole run for them: the
harness run it makes carries a dump whose window never opens, so it holds
only these records; with `--harness-json` or `--first-div-model` the scan is
one extra full `spyres trace` run. A restart in the bisected stage, a
`RESTART` record in a window's SPYRES dump, or a MESA window whose `CALL`
model numbers drop ends the bisect with status 5, naming the case and the
drop; compare such cases window by window with `spyres trace --compare
--occurrence`. A SPYRES build from before the `RESTART` record (a commit
being bisected) writes no such header, and the bisect then refuses to run
unless `--assume-no-restarts` states that the case does not restart (this
also skips the scan).

The work directory holds `harness.json`, the MESA windows
(`mesa/<window id>/<suite>/<case>.stepdump`), the SPYRES dumps
(`flex/<window id>/`) and `state.json` with the finished comparisons, so an
interrupted bisect resumes without repeating them. A work directory of
another case, stage or SPYRES command is refused. Every command is printed
before it runs. `--spyres-src` runs another tree's SPYRES (its `src` with
the extension built in it), for example a commit before a fix. The harness
and trace runs take `--run-prefix` and the MESA runs `--mesa-prefix`: on a
machine whose heavy runs go through a scheduler, pass its wrapper in both.
Exit status: 0 found, 1 a run failed or was stopped, 3 a MESA window is
needed, 4 the windows up to the harness's model agree, 5 the case restarts
its model numbers.

## The mid-run window bundle

`windows.toml` lists the windows kept for localizing a difference beyond the
first models of a case. `regenerate_windows.py` runs them:

```bash
python regenerate_windows.py --mesa-dir "$MESA_DIR" --mesasdk-root "$MESASDK_ROOT" \
    --scratch <dir> --out <dir> [--only star/ns_h star/wd_stable_h_burn_s1_k2_m70_n12] \
    [--dry-run]
```

Output is `<out>/<window id>/<suite>/<case>.stepdump`, with the window id
`<case>_s<stage>_k<occurrence>_m<first model>_n<steps>`. A window whose dump
already ends in `DONE` is skipped, so an interrupted run resumes. Every window
is real MESA time, so run it under the machine's compute reservation.
`--dry-run` prints the commands.

`scripts/data/build_mesa_stepdump_windows.py --dumps <dir> [<dir> ...] --out
mesa-stepdump-windows-v1.tar.zst` packs the windows it finds under the given
directories (matching each file's header to a manifest entry) into the
opt-in bundle, with `PROVENANCE.json`, a copy of `windows.toml` and a per-file
SHA-256 manifest.

## Window snapshots and per-step clocks (`#684` W1)

`snapshot_patch.py` adds opt-in timing and `star_write_model` hooks to
`star/job/run_star_support.f90` when `run_stepdumps.py --snapshots` builds the
overlay. Nothing executes unless `SPYRES_SNAPSHOT_LOG` is set:

```bash
python run_stepdumps.py --mesa-dir "$MESA_DIR" --mesasdk-root "$MESASDK_ROOT" \
    --scratch <overlay-scratch> --out <clock-out> \
    --snapshots --snapshot-spec-dir <spec-dir> \
    --snapshot-dir <snapshot-dir> \
    --jobs 4 --timeout-sec 14400 --cases star/<case> ...
```

Reusing an already-built `--snapshots` overlay passes `--reuse-overlay` alongside
`--snapshot-spec-dir` / `--snapshot-dir`. Outputs are `<out>/star/<case>.clock.tsv`
(`STAGE_START`, per-step `STEP` with wall time and `prev_flag`, `SNAP`, `STAGE_END`)
and `<snapshot-dir>/<case>_<stage>_<model>.mod`. A request at a stage's start
model `m0` is written at hook mode 1, before the first step (window rule 2.1
point 1). `--snapshot-copy-loaded` also copies each stage's loaded model as
`<case>_<stage>_loaded.mod`, and `--snapshot-stop-when-done` ends a
snapshot-only rerun once no request for the current or a later stage is left.
See `scripts/windows/README.md`.

## Causal checks with a private copy of a case

To test a suspected cause inside MESA itself without editing or rebuilding
`$MESA_DIR`, work in a disposable private copy of the single test-suite case:

1. **What to copy:** Copy only `$MESA_DIR/<suite>/test_suite/<case>` (its
   inlists, `src/`, `make/`, `clean`/`mk`/`rn`/`re` scripts, model/column files,
   and any `photos/` checkpoint needed for `./re`, plus any shared
   `test_suite` inlist include it references) into a private scratch directory
   outside `$MESA_DIR`. Leave `$MESA_DIR` untouched.
2. **Build and run against the unmodified tree:** Register the hypothesized
   perturbation only in the scratch copy's `src/run_star_extras.f90` (for
   example via an `other_*` hook such as `other_gradr_factor` gated on an
   `x_logical_ctrl` switch when the hook runs at the target call site). With
   `MESA_DIR` and `MESASDK_ROOT` pointing at the unmodified MESA tree (or an
   already-built step-dump overlay if step-dump records are needed), rebuild
   only the case executable (`./clean && ./mk`) and run `./rn` or `./re <photo>`
   from that scratch directory.
3. **Diagnostic only:** Any run from a modified `run_star_extras.f90` is a
   one-off causal diagnostic (for example to reproduce an exact ULP shift) and
   is **never** a MESA reference run, baseline, or golden artifact. Delete the
   scratch directory after recording the observation.

## Multi-stage phase taps (`phase_tap_patch.py`)

`phase_tap_patch.py` adds opt-in structured boundary and digest records inside
multi-stage operations where solver-only step dumps stop short:

* **Relaxations (`relax`)**: `RELAX_ENTER`, `RELAX_SUB` (`before_evolve`,
  `step_done`, `end_pre_restore`, `end_post_restore`, and `star_cut` sub-stages
  `cut_pre`, `cut_zams_net`, `cut_post_comp`, `cut_post_jrot`,
  `cut_post_entropy`, `cut_post_restore`), `RELAX_EXIT`, and boundary/selected
  `RELAX_ZONE` records.
* **Standard remeshing (`remesh`)**: `REMESH_ENTER`, `REMESH_PLAN`, `REMESH_SUB`
  (`post_lnr_lnd`, `post_vel`, `post_comp_rot`, `post_lnt`), `REMESH_EXIT`, and
  `REMESH_ZONE`.
* **Split/merge AMR (`amr`)**: `AMR_ENTER`, per-operation `AMR_SPLIT` and
  `AMR_MERGE` (`iter` and `emerg`), `AMR_EXIT`, and `AMR_ZONE`.

Every floating-point field is emitted as 16-digit uppercase IEEE-754 hex, and
profile vectors (`dq`, `lnd`, `lnT`, `lnR`, `L`, `xa`, `omega`, `j_rot`, `v`,
`u`, `energy`, `mlt_vc`, `D_mix`, `D_omega`) use a position-sensitive
rotate-left-1 XOR digest across active zones `1..nz`.

```bash
# Capture phase taps from a MESA 26.4.1 overlay without solver early-stops:
python run_stepdumps.py --mesa-dir "$MESA_DIR" --mesasdk-root "$MESASDK_ROOT" \
    --scratch /path/to/scratch --out /path/to/out --phase-taps-only \
    --cases star/wd_stable_h_burn

# Capture the matching SPYRES stream:
SPYRES_PHASE_TAP=/path/to/spyres.phasetap \
    python -m spyres.cli trace star wd_stable_h_burn --respect-intervals --no-compare

# Compare event by event (exit 0 full bit-identical, 3 prefix_identical with
# --prefix-only, 2 diverged, 1 parse/usage error):
python -m spyres.testing.compare.phase_tap_compare \
    /path/to/out/star/wd_stable_h_burn.phasetap \
    /path/to/spyres.phasetap
```

Timing and blind spots to keep in mind when interpreting `.phasetap` streams:

* **`REMESH_ENTER` timing**: the Fortran overlay emits `REMESH_ENTER` before
  planning (right after incrementing `mesh_call_number`), so planner error
  paths still emit `REMESH_ENTER` in Fortran. Rust emits `REMESH_ENTER` after
  mesh planning succeeds, immediately before `REMESH_PLAN`, so planner
  failures return without a `REMESH_ENTER` record.
* **What phase taps cannot see**:
  * **Digest compression**: rotate-left-1 XOR digests collapse an entire active
    profile vector into one 64-bit word. A digest mismatch detects a difference
    without localizing which zone changed (use `SPYRES_PHASE_TAP_ZONES=all`
    or step dumps to localize zones), and distinct arrays can collide with
    probability $2^{-64}$.
  * **Error paths and no-op early returns**: failing solver or relax setup
    paths pop the relax stack without emitting `*_EXIT`, and `do_relax_mass`,
    `do_relax_Z`, `do_relax_Y`, and `do_relax_irradiation` skip tap emission on
    their initial no-op early returns to preserve exact upstream control flow.
  * **State between taps**: intermediate values strictly between checkpoints
    (inside solver iterations, within sub-routines before the next sub-stage
    record, or between `AMR_SPLIT`/`AMR_MERGE` events before finalization at
    `AMR_EXIT`) are not visible; uncomputed remesh targets emit zero digests at
    earlier `REMESH_SUB` stages.
  * **Unhashed fields**: EOS/opacity caches, solver Jacobians and corrections,
    inactive `v`/`u`/`omega`/`j_rot` when flagged off, and `mlt_vc`/`D_mix`/
    `D_omega` outside the remesh records are omitted (use solver step dumps for
    Newton internals).
* **Reusing overlays**: passing `--reuse-overlay` together with
  `--phase-taps` or `--phase-taps-only` requires an overlay whose compiled
  `lib/libstar.a` carries the `SPYRES_PHASE_TAP` marker.

Environment filters (zero overhead when `SPYRES_PHASE_TAP` is unset or empty):

| Variable | Meaning |
| :--- | :--- |
| `SPYRES_PHASE_TAP` | Output path for `.phasetap` records. |
| `SPYRES_PHASE_TAP_PHASES` | Comma-separated subset of `relax`, `remesh`, `amr`. |
| `SPYRES_PHASE_TAP_STAGE` | 1-based `RUN` stage selector. |
| `SPYRES_PHASE_TAP_FIRST` | Inclusive minimum `model_number`. |
| `SPYRES_PHASE_TAP_LAST` | Inclusive maximum `model_number`. |
| `SPYRES_PHASE_TAP_ZONES` | `none`, `default` (`1,nz`), `all`, or 1-based indices (`1,mid,nz`). |
