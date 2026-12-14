# Troubleshooting

`SPYRES` provides layered diagnostics to isolate differences against MESA `26.4.1`, check repeatability across CPU runs, and compare microphysics bits. Picking the right instrument first avoids unnecessary full-trajectory reruns.

!!! note "Diagnostic runs versus strict acceptance"
    Runs using `--allow-unsupported-controls` bypass unported controls for triage and never qualify as strict passes. MESA reference overlays also run inside a private scratch copy of `$MESA_DIR` (`MESA_SKIP_OPTIONAL=t`) so the upstream tree stays clean.

## Localize Divergence Step by Step

```mermaid
flowchart TD
    S["1. Trajectory check (spyres harness run / spyres trace)"] --> Q1{"First difference at model 1 or later?"}
    Q1 -- "Model 10+" --> B["2. Automated window search (spyres trace bisect)"]
    Q1 -- "Model 1..3" --> C["3. Solver step dump (spyres trace --compare)"]
    B --> C
    C --> Q2{"First differing record tag"}
    Q2 -- "STATE / DM / AUX" --> R["4a. Routine replay or pre-solver state tap (spyres-replay, oracles)"]
    Q2 -- "EQU / CALL dt / CORR / TRY" --> X["4b. Opt-in XTRA scalars and Jacobian blocks (run_stepdumps.py --xtra star)"]
    Q2 -- "Domain-specific (RSP, RLOF, GYRE, omega)" --> D["4c. Targeted domain wrapper (-Wl,--wrap, LD_PRELOAD, XTRA binary-rlo)"]
```

Work down this ladder from full trajectory to individual routine:

1. **Check trajectory and stage:** Determine whether the shift stems from unsupported controls, step-count drift, logging intervals, or numerical divergence.
2. **Bisect deep trajectories:** If divergence starts after model 10, run `spyres trace bisect` to locate the first differing step.
3. **Compare a solver step dump:** Inspect `STATE`, `DM`, `AUX`, `EQU`, `CALL`, `CORR`, `TRY`, and `RESID` records with `spyres trace --compare`.
4. **Replay the isolated kernel:** Run `spyres-replay`, `--xtra` Jacobian dumps, linker taps, or standalone Fortran module oracles to isolate the differing term.

## Match Symptoms to Instruments

| Observed Symptom | First Instrument | Entry Point | What It Sees | Caveats |
| :--- | :--- | :--- | :--- | :--- |
| History column drifts or misses termination | Harness or trace | `spyres harness run --cases <suite>/<case> --early-stop-on-divergence` or `spyres trace` | Manifest tolerances, step counts, termination codes, ignored controls, and per-step `LOGS/` | `--early-stop-on-divergence` supports single-stage `star` cases only and cannot isolate solver records |
| First printed history cell differs at model `N` | Full history comparator | `spyres trace <suite> <case> --out <dir>` and `python -m spyres.testing.compare.history` | All columns, rows, parts, non-provenance headers, and declared artifacts in `mesa-histories-v4` | Compares finished trajectories; use `spyres diff mod` for `.mod` files |
| Step count, `dt` limiter, or retry reason shifts | Step trace JSONL | `SPYRES_STEP_TRACE` + `SPYRES_STEP_TRACE_FILE` (with `SPYRES_DISABLE_RUNTIME_CACHE=1`) | Retry cascades, argmax residuals, timestep collapses, `omega_mix` warnings, and binary retries | Logs SPYRES events only; requires `SPYRES_STEP_TRACE_FILE` for subprocess runs |
| Relax outcome or initial `.mod` state differs | Initial `STATE` diff or `.mod` diff | `spyres diff mod` or `spyres trace --compare <dump>` at evolution entry | Byte and `binary64` `.mod` cell differences plus solver-entry `STATE` arrays | `trace --compare` begins inside `star_solver`, not inside `relax_*` setup loops |
| `RSP` residual or nonlinear pulsation differs | Initial `LINA` oracle | `benchmarks/fortran_mesa/lina_dgeev_oracle/` | Initial `LINA` `dgeev` matrix inputs and eigenvectors | `trace --compare` hooks `star_solver` and skips nonlinear `rsp_step` loops |
| Monotonic stage diverges at model 10 or later | Step-dump bisection | `spyres trace bisect <suite>/<case> --work-dir <dir>` | First model where solver inputs or iterations leave bit identity using cached dumps | Exit codes `0, 1, 3, 4, 5`; later stages (`--stage > 1`) apply to `star` only |
| Divergence occurs at model 1..3 or after restart | Solver step-dump diff | `spyres trace <suite> <case> --out <dir> --compare <dump>.stepdump` | Bit-level `STATE`, `DM`, `AUX`, `EQU`, `CALL`, `CORR`, `NEWTON`, `FOLD`, `TRY`, `RESID` | Skips `XTRA` and `RESTART` records; bypasses `RSP` runs |
| Many cached step dumps need batch triage | Divergence summary table | `python benchmarks/fortran_mesa/stepdumps/first_divergence_table.py --dumps <dir>` | Markdown and JSON table of first divergence model, record, column, and ULP distance | Skips secondary `binary`/`astero` stages and passes `--allow-unsupported-controls` |
| `STATE` matches while `EQU`, `CORR`, or `TRY` differs | Manual `XTRA` and Jacobian dump | `run_stepdumps.py --xtra star` plus `SPYRES_STEPDUMP_XTRA_JAC_ZONES` | MESA `START_*`/`RESID*`/`CORR_*`/`JAC_*` and SPYRES `JAC_*`/`MLT_*`/`SCALAR_*` records | `trace --compare` skips `XTRA` lines; compare MESA and SPYRES dumps manually |
| `AUX` values differ at matching `STATE` | Routine record and replay | `benchmarks/fortran_mesa/replay/run_capture.py`, `SPYRES_REPLAY_TAP` (`--features replay-tap`), `spyres-replay` | Bit-identical inputs and outputs for `TDC`, `MLT`, `GETR`, and `EOS` calls | Requires `replay-tap` feature; intercepts `TDC`, `MLT`, `GETR`, and `EOS` calls only |
| Binary implicit RLOF `mdot` or bracket differs | Binary RLOF `XTRA` or fixture | `run_stepdumps.py --xtra binary-rlo --xtra-binary-models FIRST:LAST` | Explicit vs implicit `mdot`, `f`, brackets, `find0_quadratic`/`find0`, and rate clamps | SPYRES omits `binary-rlo` `XTRA`; inspect MESA `.xtra` beside SPYRES binary logs |
| Rotation `omega` differs across remeshes | Recycled `omega` diff | `benchmarks/fortran_mesa/recycled_omega/mesa_omega_tap.patch` + `compare_omega_reads.py` | Out-of-range reads past `prev_nz_old` matched in remesh order | Targets `binary_other_irot` remesh reads (`rotmix_oracles/` covers 1D diffusion) |
| Oscillation frequencies or astero tracks differ | Pulse taps and track wrapper | `gyre_pulse_data/compare_pulse_live_run.py`, `pulse_export_tap/`, `astero_track_tap/` | Live `GYRE`/`ADIPLS` call labels, exported `star_info` arrays, and per-track histories | Export comparison requires a compiled MESA tap run for `pulse_export_tap` |
| Mid-run windows or `profileN.data` files differ | Window planner and profile output | `scripts/windows/plan_windows.py` and `spyres trace --write-profiles` | `windows_e2e.toml` window rules and emitted `profileN.data` snapshots | Profile files and mid-run windows require manual comparison outside the history harness |
| Microphysics kernel shifts by 1 ULP or more | Module-hex gate and Fortran oracles | `python -m spyres.testing.probes.module_hex_gate` and `benchmarks/fortran_mesa/*_oracles/` | 0-ULP checks against `known_module_gaps.toml` and `LD_PRELOAD` hex vectors | Tests isolated inputs outside coupled evolution |
| Gap ledger or cross-host repeatability drifts | Known-gaps and determinism checks | `spyres.testing.harness.known_gaps_gate` and `scripts/check_strict_determinism.py` | Gap bijectivity, math hex vectors, 1-thread vs multi-thread, and cross-host bit identity | Measures internal consistency rather than MESA agreement |

## Run Diagnostic Workflows

### Triage Trajectories

To stream every accepted step to `LOGS/` or halt on the first divergent column, run:

```bash
spyres trace star 1.3M_ms_high_Z --out run_out
spyres harness run --cases star/1.3M_ms_high_Z --early-stop-on-divergence
```

Keep default optional-stage skipping to match stored references (`--full-stages` runs optional stages). Pass `--respect-intervals` only when matching inlist `history_interval` cadence. See [Defaults](../reference/defaults.md) and [Warnings](../reference/warnings.md) for common control caveats.

### Generate and Compare Solver Step Dumps

First build a MESA `26.4.1` step dump in an empty `--scratch` overlay (never edit `$MESA_DIR`):

```bash
python benchmarks/fortran_mesa/stepdumps/run_stepdumps.py \
    --mesa-dir "$MESA_DIR" \
    --mesasdk-root "$MESASDK_ROOT" \
    --scratch m_scratch \
    --out m_dumps \
    --steps 3 \
    --cases star/1.3M_ms_high_Z
```

To target a later crossing of model `F` in stage `S` while reusing the compiled overlay, pass `--reuse-overlay`:

```bash
python benchmarks/fortran_mesa/stepdumps/run_stepdumps.py \
    --mesa-dir "$MESA_DIR" \
    --mesasdk-root "$MESASDK_ROOT" \
    --scratch m_scratch \
    --reuse-overlay \
    --out m_dumps \
    --stage 2 --first-model 1 --occurrence 2 --steps 3 \
    --cases star/make_planets
```

Compare `SPYRES` against that `.stepdump` file (use `--ignore` to mask downstream columns once an earlier difference is understood):

```bash
spyres trace star make_planets --out fm_out --compare m_dumps/star/make_planets.stepdump
spyres trace star make_planets --out fm_out --compare m_dumps/star/make_planets.stepdump --ignore EQU xa
```

`spyres trace --compare` exits `0` when all compared records match, `2` when a difference appears, and `1` on execution errors. You can also run remote comparisons via GitHub Actions (`case-run.yml`) or summarize local directories:

```bash
gh workflow run case-run.yml --ref <branch> \
    -f cases="star/high_z star/ns_h" -f mode=compare [-f window=<window_id>]

python benchmarks/fortran_mesa/stepdumps/first_divergence_table.py \
    --dumps m_dumps \
    --work table_scratch \
    --markdown-out first_div.md \
    --json-out first_div.json
```

### Bisect Monotonic Stages (`spyres trace bisect`)

If divergence starts deep in a monotonic stage, run `spyres trace bisect` (rerunning the same `--work-dir` resumes from `state.json`):

```bash
spyres trace bisect star/1.3M_ms_high_Z --work-dir bisect_work
```

If cached bundles lack a needed interval, pass `--mesa-dir`, `--mesasdk-root`, and `--mesa-scratch` so bisect generates it. Otherwise bisect prints the `run_stepdumps.py` command and exits `3`. Exit codes differ from `spyres trace --compare`:

- `0`: First differing model found and reported.
- `1`: A run failed or hit `--timeout-sec` or `--max-rss-gb`.
- `3`: A MESA window is required and `--mesa-dir` was omitted.
- `4`: All searched windows matched up to the diverging model.
- `5`: Model numbers reset in-process (for example after relax); inspect windows manually with `spyres trace --compare --occurrence`.

When comparing another source checkout or batch runner, pass `--spyres-src <worktree>/src`, `--run-prefix`, `--mesa-prefix`, or `--skip-bundle mesa_stepdumps mesa_stepdump_windows` with `--mesa-dumps`.

### Inspect `XTRA`, Jacobian Blocks, and Binary RLOF

To dump extra solver scalars and Jacobian blocks (`JAC_L`, `JAC_D`, `JAC_U`), set `--xtra star` on MESA and `SPYRES_STEPDUMP_XTRA_JAC_ZONES` on `SPYRES`:

```bash
python benchmarks/fortran_mesa/stepdumps/run_stepdumps.py \
    --mesa-dir "$MESA_DIR" \
    --mesasdk-root "$MESASDK_ROOT" \
    --scratch m_xtra_scratch \
    --out m_xtra_dumps \
    --xtra star \
    --xtra-zones 36,37,262,474:481 \
    --xtra-corr-zones 1,262,474:481 \
    --stage 2 --first-model 9 --steps 3 \
    --cases star/make_planets

SPYRES_STEPDUMP_XTRA_JAC_ZONES=1,262,474:481 \
    spyres trace star make_planets --out fm_out \
    --compare m_xtra_dumps/star/make_planets.stepdump
```

!!! warning "Manual `XTRA` comparison"
    `spyres trace --compare` skips `XTRA` and `RESTART` records without diffing them. `SPYRES` emits `SCALAR_gradT_excess_alpha`, `JAC_L`/`D`/`U`, and `MLT_*` only. Match `MLT_*` derivatives by variable name, not slot index. `SPYRES` orders 24 AD slots differently from MESA's 33-slot array.

To inspect implicit RLOF, capture MESA `.xtra` logs over the target models and compare against `SPYRES` step logs:

```bash
python benchmarks/fortran_mesa/stepdumps/run_stepdumps.py \
    --mesa-dir "$MESA_DIR" \
    --mesasdk-root "$MESASDK_ROOT" \
    --scratch m_rlo_scratch \
    --out m_rlo_dumps \
    --xtra binary-rlo \
    --xtra-binary-models 102:102 \
    --cases binary/wind_fed_bhhmxb
```

### Replay Microphysics Calls (`spyres-replay`)

When `AUX` arrays differ on matching `STATE` records, capture `TDC`, `MLT`, `GETR`, and `EOS` calls from MESA and replay them in Rust:

```bash
python benchmarks/fortran_mesa/replay/run_capture.py \
    --mesa-dir "$MESA_DIR" \
    --mesasdk-root "$MESASDK_ROOT" \
    --scratch replay_scratch \
    --out replay_out \
    --models 1 \
    --cases star/conserve_angular_momentum

cargo run --release -p spyres-replay -- replay_out/star/conserve_angular_momentum.replay
```

To compare MESA and `SPYRES` captures directly, first build `spyres-star` (or the `spyres-py` extension) with the `replay-tap` Cargo feature (`--features replay-tap`, off by default), then set `SPYRES_REPLAY_TAP` (optionally scoped by `SPYRES_REPLAY_TAP_MODELS` and `SPYRES_REPLAY_TAP_FIRST`):

```bash
maturin develop --release --features replay-tap -m crates/spyres-py/Cargo.toml

SPYRES_REPLAY_TAP=fm.replay SPYRES_REPLAY_TAP_MODELS=1 \
    spyres trace star conserve_angular_momentum --out fm_out --max-steps 1

cargo run --release -p spyres-replay -- compare \
    replay_out/star/conserve_angular_momentum.replay fm.replay --all-diffs
```

### Inspect Pulsation, Recycled `omega`, Module Hex Oracles, and Determinism

- **Live oscillation calls:** Compare `GYRE`/`ADIPLS` call arguments and mode labels `(l, m, n_pg)` against MESA:

```bash
python benchmarks/fortran_mesa/gyre_pulse_data/compare_pulse_live_run.py \
    --suite astero --case example_astero \
    --histories path/to/mesa_histories \
    --work pulse_work --out pulse_cmp.tsv
```

- **Pulse exports and astero tracks:** Use `benchmarks/fortran_mesa/pulse_export_tap/` to dump `export_pulse_data` inputs and `astero_track_tap/run_tracks.sh` to keep every search track.
- **Recycled `omega` reads:** Match out-of-range remesh reads past `prev_nz_old` in order across MESA and `SPYRES` tap logs:

```bash
python benchmarks/fortran_mesa/recycled_omega/compare_omega_reads.py \
    MESA_TAP.txt SPYRES_TAP.txt --limit 145
```

- **Module-hex and gap gates:** Build Fortran oracle vectors under `benchmarks/fortran_mesa/` or check repository hex and gap conformance:

```bash
python -m spyres.testing.probes.module_hex_gate --check-summary
python -m spyres.testing.harness.known_gaps_gate --fail-on-imperative-skips
```

- **Cross-host and thread determinism:** Check `math_hex_vectors` conformance and multi-thread `"strict"` bit identity (see [Performance and Numerics](performance-and-numerics.md)):

```bash
python scripts/check_strict_determinism.py --json-out det_host_a.json
python scripts/check_strict_determinism.py --compare det_host_a.json det_host_b.json
```

- **Retry telemetry and cache isolation:** Set `SPYRES_STEP_TRACE` with `SPYRES_STEP_TRACE_FILE`, or disable runtime caches with `SPYRES_DISABLE_RUNTIME_CACHE=1`:

```bash
SPYRES_STEP_TRACE=780 SPYRES_STEP_TRACE_FILE=step_trace.jsonl \
    spyres trace star <case> --out fm_out
SPYRES_DISABLE_RUNTIME_CACHE=1 \
    spyres trace star <case> --out fm_nocache
```

## Avoid Common Diagnostic Traps

1. **Zone records come before solver records.** `spyres trace --compare` checks `STATE`, `DM`, `AUX`, and `EQU` before `CALL`, `CORR`, `NEWTON`, `FOLD`, `TRY`, and `RESID`. A timestep shift at model `m` appears first in `STATE`/`EQU` at model `m + 1`.
2. **Read mismatch categories accurately:**
   - `missing`: One engine stopped early or wrote fewer models, zones, or iterations.
   - `zone`: First bit difference in `STATE`, `DM`, `AUX`, or `EQU` across cells.
   - `control`: Solver step structure diverged (`CALL`, `CORR`, `TRY`, or `RESID` tag mismatch).
   - `value`: Identical solver steps with differing bits (`1` ULP suggests operation order; `> 10^6` ULP suggests a missing term).
   - `location`: Identical norm bits with a different argmax `(zone, index)` tie-break.
3. **Hex dumps distinguish `-0.0` from `+0.0`.** Step dumps print 16-digit `binary64` hex (`0000000000000000` vs `8000000000000000`), revealing sign-bit shifts that decimal readouts hide.
4. **MESA `sizequ` counts chemistry residuals twice.** When `do_burn` or `do_mix` is true, `sizequ` adds chemistry equations twice and divides by `(nvar + nvar_chem) * nz` (`star/private/solver_support.f90:219-275`). Compare `RESID_EQUSUM` against `RESID` to reproduce that weighting.
5. **Handle model-number resets carefully.** `--first-model F --occurrence K` counts upward crossings and post-relax drops onto or above `F`. For `--stage S`, MESA numbers each `./rn` executable entering `star_solver`, so avoid deduplicating restarted histories on `model_number` alone.
6. **Keep baseline and reference trees clean.** Never edit `$MESA_DIR` in place or keep unreviewed `run_star_extras.f90` edits inside reference bundles. Delete disposable scratch overlays after recording measurements.
