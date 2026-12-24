# Science targets and the drift scorer v1 (v0.3.0)

This page describes the science-target notes that fix, before any `spyres`-engine run, what each canary is judged on,
and the drift scorer that turns a run into a band verdict (`#2216`). It implements the evaluation of
[the `spyres` engine design](spyres-engine-v030.md), sections 5.1 to 5.3, and records the choices that page leaves
open. Nothing here applies to the frozen `mesa-26.4.1` engine, which is judged by bit identity.

## 1. Science-target notes

One TOML note per canary lives in `benchmarks/v030/drift/` (schema `spyres-drift-target/1`). A note may hold several
**windows**, each one stage of one upstream case; the core-collapse note, for example, holds the last part of the
12 Msun and 20 Msun chains. A note contains:

- `[purpose]`: what the upstream test checks, in its own terms, with `sources` quoting the case README, inlist or
  `run_star_extras.f90`.
- `[[windows]]`: suite, case, the reference part, the stage inlist, the history files read (`histories`, a map from a
  short name to a path inside the run directory) and `[windows.termination]`: the termination class
  (`physical_threshold`, `fixed_age`, `extras`, `fixed_model_number`), the termination code the run must report, and
  the quantities the threshold pins.
- `[[clocks]]`: physical clocks. A clock is either a fixed row (`at = "start"` or `at = "end"`) or the first crossing
  of a quantity through a value (`quantity`, `value`, `direction = "rising" | "falling"`, `interp = "linear" |
  "log10"`), optionally searched only after another clock (`after`). Model number is never a clock.
- `[[observables]]`: tier 1 (scored) or tier 2 (reported). Each has a `kind`:
    - `event`: a quantity at a clock;
    - `extremum`: the largest or smallest row value of a quantity between two clocks (`op`, `segment`);
    - `derived`: an expression of other observables, such as a duration or a difference;
    - `testhub`: a value the case's own extras write to `testhub.yml` for the window's stage.

  Every observable has units. Every tier-1 observable has an absolute `floor` greater than zero and a `floor_reason`
  (output precision, a physical measurement limit, or about `1e-4` of the reference value). Observables that a later
  engine could degrade, such as the cumulative energy error, carry `better = "lower"` or `"higher"` and may be named
  in `[gates] conservation`.

Quantities in clocks, observables and expressions are restricted arithmetic over history columns: numbers, column or
observable names, `+ - * / **`, unary signs and the functions `log10`, `pow10` and `abs`. Anything else is rejected
when the note is loaded.

### 1.1 Pins

`spec_sha256` is the SHA-256 of the note's canonical content: the parsed TOML without `spec_sha256`, serialised as JSON
with sorted keys and no whitespace. Comments and layout do not change it; any change of content does.
`benchmarks/v030/drift/pins.toml` (schema `spyres-drift-pins/1`) records each canary's file, hash and pin date.

```bash
python -m spyres.lab.drift check-pins --dir benchmarks/v030/drift
python -m spyres.lab.drift pin --dir benchmarks/v030/drift --date YYYY-MM-DD <note.toml>
```

`check-pins` fails when a note differs from its own `spec_sha256`, when that differs from the pin, when a note has no
pin, or when a pin has no note. `pin` refuses a canary that is already pinned: a pinned note is never edited. A
changed target is a new note under a new canary name, pinned before any run is scored against it, with the reason
recorded in the issue.

### 1.2 Extraction

Each window's histories are read from the run directory. When the directory holds `stage_logs/part_NN_<inlist>/` for
the window's stage, that copy is preferred. A clock crossing between rows `i` and `i + 1` is located at the fraction
`t = (v - c_i) / (c_{i+1} - c_i)`, computed on the quantity itself (`linear`) or on its base-10 logarithm (`log10`,
falling back to linear when a bracketing value is not positive). An event observable is the row values interpolated
linearly in `t`. An extremum is taken over whole rows from the first row at or after the opening clock to the last row
at or before the closing clock. A value that cannot be extracted (a clock not reached, a column absent, a missing
`testhub.yml`) is reported with its reason, never replaced.

`scripts/lab/drift_reference_selfcheck.py` runs the extractor on the stored MESA `26.4.1` reference of every window
and writes `benchmarks/v030/drift/reference_extraction.{json,md}`. It fails if any tier-1 observable cannot be
extracted or a reference termination code differs from the note's; `--check` compares the committed files.

## 2. Scoring

For each tier-1 observable `j` of a window,

`z_j = |Q_run,j - Q_base,j| / s_j`, with `s_j = max(σ_res,j, σ_chaos,j, floor_j)`,

as in section 5.3 of the engine design. `Q_base` is the frozen engine at the inlist's own settings: the ensemble
member with role `base`, or else the stored MESA reference passed as `--reference` (bit-identical to the frozen base).
`σ_res` is the largest absolute deviation of the ladder axis points `M-`, `M+`, `T-` and `T+` from the base;
`σ_chaos` is the largest absolute deviation of the perturbation members.

### 2.1 Band and exceedance allowance

An observable exceeds the band when `z_j > k`. Because `σ_res` is a maximum over only four points, an engine equivalent
to another resolution point still exceeds the band on some observables. If the five runs (base excluded, four axis
points and the new run) are exchangeable with Gaussian deviations, the probability that one observable exceeds the band
is

`p(k, M) = P(|X| > k · max(|X_1|, ..., |X_M|))`,

which equals `1 / (M + 1)` at `k = 1` and is `0.0391` at `k = 2`, `M = 4`. Treating the `n` tier-1 observables as
independent, the number exceeding the band is binomial, and the **allowance** `a` is the smallest count with
`P(more than a exceed) <= 5 %`. A window is within band when at most `a` observables exceed it. With `k = 2` and four
axis points the allowance is 0 for a single observable, 1 for two to nine observables and 2 from ten.

Until the frozen-engine ladder exists, `benchmarks/v030/drift/calibration.toml` is `provisional`: `k = 2`, no
ceiling, and `p` from the model above. Calibration replaces `p` with the per-observable rate measured by leave-one-out
(`python -m spyres.lab.drift loo`), where each axis point in turn plays the run against the other three. That rate is
for a three-point spread (`p(2, 3) = 0.0669`) and therefore overstates the four-point rate slightly, which errs towards
false alarms rather than missed drift. An optional ceiling `c` fails any single observable with `z > c`; it is off
while provisional, because no value from 2 to 3 keeps the false-alarm rate below 5 % for eight observables.

### 2.2 Verdicts

Verdicts are taken in this order:

1. `did not terminate (<code>)` when the run's termination code differs from the note's, and `did not terminate
   (termination not recorded)` when the run records none.
2. `outside band (hard gate: conservation:<obs>)` when a conservation observable is worse than the frozen base by more
   than its floor. A gate whose values are absent is reported as `not measured` and does not fail.
3. `outside band (missing: <obs>, ...)` when a tier-1 observable cannot be extracted from the run.
4. `outside band (z = <largest z>)` when more than `a` observables exceed the band or any exceeds the ceiling.
5. `within band` otherwise.

A run whose `run.json` sets `experimental` or `experiment_flags` is labelled `experimental`; the band verdict is kept
beside it. The **limiting observable** is the tier-1 observable with the largest `z`. A missing tier-1 base value
stops scoring with an error, because the ensemble cannot score the note; a missing tier-2 base value marks that
observable `not scored`.

### 2.3 Incomplete ensembles

With fewer than four axis points `σ_res` is the maximum over those present and the observable is flagged
`incomplete ladder (n/4)`; with fewer than two it is not used and the scale falls to the larger of `σ_chaos` and the
floor (`floor-limited`). The allowance uses the number of axis points supplied.

## 3. Command line and scorecards

```bash
python -m spyres.lab.drift score --spec <note.toml> [--window <id>] --run <dir> \
    --reference <dir> --ensemble M-=<dir> M+=<dir> T-=<dir> T+=<dir> [<chaos dir> ...] \
    --out <prefix> [--calibration <file>] [--gate]
python -m spyres.lab.drift loo --spec <note.toml> --reference <dir> --ensemble ... --out <prefix>
python -m spyres.lab.drift extract --spec <note.toml> --run <dir> [--out <file.json>]
```

An ensemble directory takes its role from `ROLE=DIR` or, failing that, from `run.json` (`ladder_point`, `role`, or a
`perturbation_seed`, which marks a perturbation member). `score` writes `<prefix>.json` (schema
`spyres-drift-score/1`) and `<prefix>.md`: the verdict, the limiting observable, the allowance and its false-alarm
rate, each observable's base, run, `σ_res`, `σ_chaos`, floor, scale, `z` and flags, the gates, the note and
calibration hashes, and a list of what the scorecard does not establish. `--gate` returns exit status 1 for any
verdict other than `within band`. The tool is not part of the `spyres` command line.

## 4. What this version does not do

- It scores values at physical clocks, not whole tracks.
- It does not detect a run that takes a different evolutionary branch; that shows only through the observables.
- It gives no credit for Richardson extrapolation of the ladder.
- It has no separate rule for chaotic observables beyond `σ_chaos`; chaotic quantities are tier 2.
- It does not check Fortran spot checks of the frozen engine.
- The floors are per-observable choices from the families in section 1, not measured precision limits.
