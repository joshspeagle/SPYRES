# Internal Testing & Benchmark API (`testing`, `bench`)

This internal reference page documents the upstream `test_output` reference and MESA `26.4.1` trajectory comparators (`spyres.testing`), inventory and dashboard generators (`spyres.testing.inventory`, `spyres.testing.dashboard`), and benchmark harnesses (`spyres.bench`). User-facing schema, bundle, and plotting APIs live on [I/O, Schemas & Plotting](io-plotting.md).

For workflow usage, see [Performance & Numerics](../../guides/performance-and-numerics.md), [Troubleshooting](../../guides/troubleshooting.md), and [Strict Validation & Harness](../../how-it-works/validation.md).

---

## Quick Usage Example

```python
from spyres.testing.compare import reference_output

val = reference_output.parse_fortran_float("1.98840987D+33")
print(f"parsed float={val:.6e}")
```

---

## Upstream Reference & Trajectory Harness (`spyres.testing`)

`spyres.testing` parses upstream MESA `<pkg>/test/test_output` reference files (including Fortran `1pe24.16` and missing-`E` three-digit exponents like `1.2345-102`), evaluates along-track history tolerances via `TrackToleranceSpec` (`compare_histories`, used by tolerance metrics and `spyres plot compare`), checks bit-identity and byte-level agreement across `LOGS/history.data`, `binary_history.data`, `.mod`, non-history artifacts, and restart outputs via `compare_run_artifacts`, `compare_case_runs`, `compare_restart`, and `spyres diff {mod,history,artifacts,restart}` (where `spyres diff artifacts` applies word masks only when `--masks` is passed), drives `spyres trace` (including `--photo` and arbitrary user case directories), and hosts the maintainer-only (`[dev]`) 106-case MESA `26.4.1` trajectory harness (`case_manifest.toml`, `known_gaps.toml`, `spyres harness`, `spyres dashboard`). The `[dev]` extra only works from a source checkout (`pip install -e '.[dev]'`), because built wheels omit the maintainer-only subpackages (`spyres.bench`, `spyres.testing.dashboard`, `spyres.testing.inventory`, `spyres.testing.probes`) and repository manifests. Each manifest entry declares MESA `26.4.1`'s reference rate-table cache state (`reference_rates_cache`, `"warm"` or `"cold"`, `#1656`), and the harness runs every case inside an isolated run-scoped `SPYRES_RATES_CACHE` directory matching that state without touching the user's persisted cache or retrying when runtime tables are created. For `"warm"`, the harness pre-warms every net the case names into that scoped directory (optionally seeded from an explicit `SPYRES_RATES_CACHE_SEED` or non-default `SPYRES_RATES_CACHE` directory) without evolving a model; `"cold"` and `spyres trace --rates-cache cold` start from an empty scoped directory instead. Every case record states the cache state it started from and any runtime table creations.

::: spyres.testing.compare

::: spyres.testing.harness

::: spyres.testing.dashboard

::: spyres.testing.inventory

::: spyres.testing.probes

::: spyres.testing.compare.reference_output

::: spyres.testing.harness.case_manifest

Cases whose upstream starting model MESA `26.4.1` itself cannot complete from declare a replacement in `[[cases.regenerated_inputs]]`; the harness stages a copy of the case directory with that model in place and refuses a missing file or a `SHA-256` mismatch:

::: spyres.testing.harness.regenerated_inputs

::: spyres.testing.compare.history_types

::: spyres.testing.compare.history_compare

The full-history bit-identity comparator compares parsed IEEE-754 `float64` values across every row, column, and part (`exact_row_match=True` by default, requiring identical row counts and `model_number` ordering with zero extra run files or asymmetric `stage_logs`), and checks every non-ignored MESA header scalar bit-for-bit (excluding only build/run provenance keys `date`, `compiler`, `build`, `MESA_SDK_version`, and `math_backend` unless `--strict-headers` is passed). Raw header text and column order are reported separately via `byte_identical`, and partial/subset modes (`--prefix-only`, `--no-exact-row-match`, `--no-astero-tracks`) exit with distinct code `3`:

::: spyres.testing.compare.history

::: spyres.testing.compare.history.types

::: spyres.testing.compare.history.loader

::: spyres.testing.compare.history.diff

::: spyres.testing.compare.history.case_diff

::: spyres.testing.compare.history.report

::: spyres.testing.compare.history.cli

::: spyres.testing.harness.runner_paths

::: spyres.testing.harness.harness_runner

`spyres.testing.harness.config_stage` stages a converted `spyres-config/1` file and provenance sidecar for `--via-config` harness runs without mutating source inputs, activating stub `[extras]` blocks only when a ported Python handler is bound.

::: spyres.testing.harness.config_stage

::: spyres.testing.harness.rust_extras_runner

::: spyres.testing.harness.report_sections

::: spyres.testing.harness.report_json

::: spyres.testing.harness.report_markdown

::: spyres.testing.harness.report_inventory

::: spyres.testing.harness.baseline_regression

`spyres.testing.harness.harness_shards` splits a harness campaign into disjoint shards (`spyres harness run --shard I/N`) and combines their reports for `spyres harness merge`. Without `--case-budgets`, shards are packed by MESA `26.4.1`'s own wall time on each case, read by `spyres.testing.harness.case_timings` from `benchmarks/history_harness/case_timings.toml`, and a case over one hour gets a shard of its own. Cases from a shard that sent no report are marked `untested`, and the gate judges the remaining cases.

::: spyres.testing.harness.harness_shards

::: spyres.testing.harness.case_timings

`spyres.testing.harness.testhub_counters` pairs SPYRES's run counters at the end of each `star` stage with the block MESA `26.4.1` wrote to `testhub.yml` for the same inlist, and checks agreement per counter. `spyres.testing.harness.photo_restart` reads upstream's restart directives from `do1_test_source`, prefers `upstream_restart_photo` recorded in `artifacts_manifest.json` (`mesa-artifacts-v2+`) over legacy v1 resolution, compares restarted final `.mod` and post-photo history rows (`history.data`, `binary_history.data`, and binary `LOGS1`/`LOGS2`) against uninterrupted MESA, checks termination and stage step counts, and verifies the restart photo passed the declared-artifact gate (`--photo-restart-check`, `--photo-restart-only`). `spyres.testing.harness.case_status_history` reads each case's verdict at each rebaseline from the git history of the committed baseline.

::: spyres.testing.harness.testhub_counters

::: spyres.testing.harness.photo_restart

::: spyres.testing.harness.case_status_history

`spyres.testing.harness.harness_budgets` derives per-case wall-time and step budgets for a campaign from recorded wall times and MESA step counts (`spyres harness run --budget-from-baseline`, `--mesa-step-factor`). `spyres.testing.harness.early_stop` stops a running `star` case once its partial history leaves an along-track tolerance (`--early-stop-on-divergence`). `spyres.testing.harness.stage_steps` pairs SPYRES's per-stage step counts with the stored MESA runs (`--enforce-step-counts`, `--stop-on-excess-steps`) and computes the `--step-cap-factor` step cap, stopping an overrun as `fail (step overrun)` based on MESA's `testhub.yml` counters.

::: spyres.testing.harness.harness_budgets

`spyres.testing.harness.case_budgets` reads the committed per-case wall-time budgets, generated from measured campaign and MESA wall times by `scripts/audit/case_budgets.py` (`spyres harness run --case-budgets`).

::: spyres.testing.harness.case_budgets

::: spyres.testing.harness.early_stop

::: spyres.testing.harness.stage_steps

::: spyres.testing.inventory.port_manifest

::: spyres.testing.dashboard.dashboard

::: spyres.testing.harness.cli

::: spyres.testing.harness.cli.common

::: spyres.testing.harness.cli.trace

::: spyres.testing.harness.cli.harness

::: spyres.testing.harness.cli.merge

`spyres.testing.compare.stepdump_compare` compares a SPYRES step dump with a MESA `26.4.1` step dump record by record for both the Henyey solver (`star_solver`) and the nonlinear radial pulsation solver (`RSP` `HYD`, covering `RSPAUX`, `RSP_TRY`, `RSP_RESID`, `RSP_SOLVE`, and `RSP_CORR`), and reports the first difference: step, solver record, zone, variable, and ULP distance (`spyres trace <suite> <case> --compare <dump>`).

::: spyres.testing.compare.stepdump_compare

`spyres.testing.compare.phase_tap_compare` parses and compares structured `SPYRES_PHASE_TAP` captures from stellar relaxations, standard remeshing, and split-merge AMR against a matching MESA `26.4.1` overlay (`phase_tap_patch.py`), aligning stage sequences and checking scalar and array digest bit patterns. Exit codes distinguish full `bit-identical` streams (`0`), `--prefix-only` matches (`3`, `prefix_identical`), value or digest mismatches (`2`), and I/O or CLI errors (`1`). Fortran emits `REMESH_ENTER` before planning (including planner error paths), whereas Rust emits `REMESH_ENTER` after planning succeeds; XOR digests summarize active arrays without localizing individual zones and can collide, and solver iterations, error paths without `*_EXIT`, intermediate state between taps, and unhashed solver/microphysics caches are outside tap visibility.

::: spyres.testing.compare.phase_tap_compare

`spyres.testing.harness.trace_bisect` finds the first model whose step dump differs from MESA's below the harness's first diverging history row, comparing windows of step dumps and generating at most the MESA windows missing on disk (`spyres trace bisect <suite>/<case> --work-dir <dir>`).

::: spyres.testing.harness.trace_bisect

`spyres.testing.compare.mod` compares two MESA or SPYRES ASCII `.mod` files at exact file-byte level (`byte_identical`, exit `0`) and IEEE-754 binary64 bit precision (`values_bit_identical`), reporting value/structural diffs, inline `!` computed core values, swapped column orders, and text/formatting differences (`text_differences`, exit `2`; usage/parse/I/O errors exit `1`) via `spyres diff mod <a.mod> <b.mod>`.

::: spyres.testing.compare.mod

::: spyres.testing.compare.mod.types

::: spyres.testing.compare.mod.parser

::: spyres.testing.compare.mod.diff

::: spyres.testing.compare.mod.report

::: spyres.testing.compare.mod.cli

::: spyres.testing.harness.gap_markers

::: spyres.testing.harness.known_gaps_gate

::: spyres.testing.harness.run_record_gate

::: spyres.testing.probes.module_hex_gate

::: spyres.testing.inventory.taxonomy_types

::: spyres.testing.inventory.taxonomy_scan

::: spyres.testing.inventory.test_taxonomy

`spyres.testing.inventory.routine_inventory` reads the committed list of every subroutine and function in the upstream MESA `26.4.1` Fortran files with its line span (`benchmarks/dashboard/routine_inventory.json`, generated from MESA sources by `scripts/dashboard/build_routine_inventory.py`). `spyres.testing.inventory.routine_gate` checks that every `routine_map` key in the port manifest is a routine of that upstream file and that every mapped target is an existing Rust `fn` item. `spyres.testing.inventory.routine_table` derives per-module and per-file routine counts (rendered in memory by `scripts/dashboard/build_routine_table.py`). `spyres.testing.inventory.routine_backlog` attributes unmapped routines to declared-gap cases. `spyres.testing.inventory.merge_registries` splits, validates, and merges per-module and `star__*` registry fragments in memory, sharing output checks via `spyres.testing.inventory.check_generated_outputs`.

::: spyres.testing.inventory.routine_inventory

::: spyres.testing.inventory.routine_gate

::: spyres.testing.inventory.routine_backlog

::: spyres.testing.inventory.routine_table

::: spyres.testing.inventory.routine_na

::: spyres.testing.inventory.merge_registries

::: spyres.testing.inventory.unported_branches

`spyres.testing.compare.artifact_compare` judges a case that takes zero steps and writes a result file (`star/rsp_check_2nd_crossing`): it parses the file and compares every field with the committed MESA `26.4.1` copy at the precision of the upstream format statement.

::: spyres.testing.compare.artifact_compare

`spyres.testing.compare.declared_artifacts` preserves and compares declared non-history case outputs (`.mod`, profiles, photos, RSP `map.data`, `astero` outputs, and extras files) byte-for-byte against `mesa_artifacts` under `--compare-artifacts` (`compare_case_artifacts`) or directly between two user run directories (`compare_run_artifacts` and `spyres diff artifacts`). The values of the provenance header fields (`date`, `compiler`, `build`, `MESA_SDK_version`, `math_backend`, the set the history comparison ignores) are skipped field by field by default, with every other header token and the line layout still compared; `--strict-headers` compares them too. Under `--compare-artifacts` (`compare_case_artifacts`), words that MESA itself does not write reproducibly are also skipped where `benchmarks/history_harness/artifact_masks.toml` declares them, each with its reason and tracking reference, and the case table lists every file that matched only with those skips. In user-directory mode (`compare_run_artifacts` and `spyres diff artifacts`), no word masks apply unless `--masks <TOML>` is explicitly passed.

::: spyres.testing.compare.declared_artifacts

::: spyres.testing.compare.artifact_masks

---

## Performance Benchmark Harness (`spyres.bench`)

`spyres.bench` executes standalone microphysics, solver, and stellar evolution kernel benchmarks and writes reproducible timing captures under `benchmarks/raw/26.4.1/`.

::: spyres.bench.harness

::: spyres.bench.kernels_micro

::: spyres.bench.kernels_solver

::: spyres.bench.kernels_wave2

::: spyres.bench.kernels_wave3a

::: spyres.bench.kernels_wave3b

::: spyres.bench.kernels_wave4

::: spyres.bench.kernels_wave5

---

## Lab Experiment Ledger (`spyres.lab`, `v0.3.0`)

`spyres.lab.ledger` writes and reads the `spyres-exp-ledger/1` experiment ledger of the `v0.3.0` lab (`#2212`): pre-registrations hashed before any run, run-start and run-end rows, and a summary of runs started against runs finished. The Rust writer in the `spyres-next-lab` crate emits byte-identical rows. The schema is described in [Experiment Ledger v1](../../design/experiment-ledger-v1.md).

::: spyres.lab.ledger

### Frozen-engine captures (`spyres.lab.capture`)

`python -m spyres.lab.capture` runs the frozen `mesa-26.4.1` engine with its existing step-dump switches over the windows of `benchmarks/v030/capture_targets.toml` and writes local snapshot directories with a `spyres-capture/1` manifest (`#2219`). The Rust crate `spyres-next-capture` loads snapshots into the new engine's state and block-tridiagonal layout. The format is described in [Capture Format v1](../../design/capture-v1.md).

::: spyres.lab.capture.recipe

::: spyres.lab.capture.plan

::: spyres.lab.capture.runner

::: spyres.lab.capture.stepdump

::: spyres.lab.capture.manifest

::: spyres.lab.capture.history

::: spyres.lab.capture.cli

### Frozen-engine profiles (`spyres.lab.profile`)

`python -m spyres.lab.profile` records `samply` sampling profiles of the frozen `mesa-26.4.1` engine from outside, from the start of a run or over a model window it attaches to, symbolicates them through `samply`'s own symbol server, folds them into component buckets with the symbol-to-component map `benchmarks/v030/profile_map.toml`, and writes ledger rows (`#2215`). The buckets follow the engine's `show_times` timers. The method is described in [Lab Profiles v1](../../design/lab-profile-v1.md).

::: spyres.lab.profile.samply

::: spyres.lab.profile.buckets

::: spyres.lab.profile.runner

::: spyres.lab.profile.cli

---

## Compiled Rust Extension Bridge (`spyres._rust`)

Low-level Safe Rust PyO3 bindings exposed via `spyres._rust` for tracing, log reading, and benchmark kernels (`_ArrF64` denotes a `float64` NumPy `ndarray`).

### `gyre_adipls_hex_probe_py`

- **`adipls_test_suite_values`** (`(mesa_test_inputs_dir: str) -> list[float]`): Evaluates the standalone MESA `adipls/test` recipe (`fgong-amdl.d`, `get-input`, `adipls.c.d`, `set-obs.d 16`) in `NumericsMode::Strict` and returns the 92 flattened `(frq_uhz, ekin)` eigenmode outputs.
- **`gyre_test_suite_values`** (`(mesa_test_inputs_dir: str) -> list[float]`): Evaluates the MESA `gyre/test` driver (`read_model` and `set_model`, `l = 0, 1`) in `NumericsMode::Strict` and returns the 136 flattened `(freq_uhz, e_norm)` eigenmode outputs.

### `interp_mtx_hex_probe_py`

- **`interp_1d_test_suite_values`** (`() -> list[float]`): Evaluates all 234 `interp_1d` test-suite outputs (`117 f64 + 117 f32` widened losslessly to `f64`) in `NumericsMode::Strict`.
- **`interp_2d_test_suite_values`** (`() -> list[float]`): Evaluates all 104 `interp_2d` test-suite outputs (`56 f64/f64_arr + 48 f32` widened losslessly to `f64`) in `NumericsMode::Strict`.
- **`mtx_dgemv`** (`(n: int, a_col_major: Sequence[float], vec_x: Sequence[float]) -> list[float]`): Evaluates $y = A x$ via `spyres_mtx::lapack::blas::dgemv('N', ...)` in `NumericsMode::Strict`.

### `num_hex_probe_py`

- **`num_test_suite_values`** (`() -> list[float]`): Evaluates all 570 MESA `26.4.1` `num/test` outputs (`test_newton`, `test_brent`, `test_support`, `test_integrate`) in `NumericsMode::Strict`.

### `star_hex_probe_py`

- **`star_test_suite_values`** (`(mesa_test_inputs_dir: str) -> list[float]`): Evaluates the MESA `star/test` driver in `NumericsMode::Strict` and returns the 386 console outputs.

### `trace_py`

- **`mesa_read_log_file`** (`(path: str) -> dict[str, Any]`): Reads a 6-line-header MESA ASCII table (`history.data`, `profileN.data`, or `binary_history.data`) into a dictionary of headers and 1D `float64` arrays.
- **`trace_astero_case`** (`(case_dir: str, out_target: str, max_steps_per_stage: int | None = None, skip_optional: bool = True, respect_intervals: bool = False, write_profiles: bool = False, is_logs_dir: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None) -> dict[str, Any]`): Runs an upstream `astero/test_suite/<case>` directory while streaming incremental MESA-format `LOGS/history.data` and asteroseismic tables.
- **`trace_astero_config`** (`(config_path: str, out_target: str, inputs_base_dir: str | None = None, max_steps_per_stage: int | None = None, skip_optional: bool = True, respect_intervals: bool = False, write_profiles: bool = False, is_logs_dir: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None, verify_input_files: bool = True) -> dict[str, Any]`): Executes a `spyres-config/1` astero configuration while streaming incremental MESA-format `LOGS/history.data` and asteroseismic tables and returning `run_record_json`.
- **`trace_binary_case`** (`(case_dir: str, out_target: str, max_steps: int | None = None, respect_intervals: bool = False, is_logs_dir: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None) -> dict[str, Any]`): Runs an upstream `binary/test_suite/<case>` directory while streaming incremental MESA-format `binary_history.data` and component `LOGS1/`/`LOGS2/`.
- **`trace_binary_config`** (`(config_path: str, out_target: str, inputs_base_dir: str | None = None, max_steps: int | None = None, respect_intervals: bool = False, is_logs_dir: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None, verify_input_files: bool = True) -> dict[str, Any]`): Executes a `spyres-config/1` binary configuration while streaming incremental MESA-format `binary_history.data` and component `LOGS1/`/`LOGS2/` and returning `run_record_json`.
- **`trace_binary_photo_restart`** (`(case_dir: str, photo_path: str, out_target: str, max_steps: int | None = None, respect_intervals: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None, final_model: str | None = None) -> dict[str, Any]`): Restarts a `binary/test_suite/<case>` directory from a MESA `b_<photo>` checkpoint set while streaming post-photo `binary_history.data`, component `LOGS/`, and verifying `final_model` (default `"final.mod"`).
- **`trace_binary_restart`** (`(case_dir: str, photo_path: str, out_target: str, max_steps: int | None = None, respect_intervals: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None) -> dict[str, Any]`): Restarts a coupled binary directory from a MESA `b_<photo>` checkpoint set using `./re` semantics, appending to existing `binary_history.data` and component `LOGS*/` files and copying generated artifacts back to `out_target`.
- **`trace_star_case`** (`(case_dir: str, out_target: str, max_steps_per_stage: int | None = None, skip_optional: bool = True, respect_intervals: bool = False, write_profiles: bool = False, is_logs_dir: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None) -> dict[str, Any]`): Runs an upstream `star/test_suite/<case>` directory while streaming incremental MESA-format `LOGS/history.data` (and optional profiles).
- **`trace_star_config`** (`(config_path: str, out_target: str, inputs_base_dir: str | None = None, max_steps_per_stage: int | None = None, skip_optional: bool = True, respect_intervals: bool = False, write_profiles: bool = False, is_logs_dir: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None, verify_input_files: bool = True) -> dict[str, Any]`): Executes a `spyres-config/1` star configuration while streaming incremental MESA-format `LOGS/history.data` (and optional profiles) and returning `run_record_json`.
- **`trace_star_photo_restart`** (`(case_dir: str, photo_path: str, out_target: str, max_steps: int | None = None, skip_optional: bool = True, respect_intervals: bool = True, write_profiles: bool = False, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None, final_model: str | None = None) -> dict[str, Any]`): Restarts the final `do_one` stage of an upstream `star/test_suite/<case>` directory from a MESA or SPYRES restart photo, emitting fresh `LOGS/` history rows and verifying `final_model` (default stage `output_mod` or `"final.mod"`).
- **`trace_star_restart`** (`(case_dir: str, photo_path: str, out_target: str, max_steps: int | None = None, skip_optional: bool = True, respect_intervals: bool = True, write_profiles: bool = True, numerics_mode: str | None = None, allow_unsupported_controls: bool = False, extras: Any = None, restart_stage: str | None = None) -> dict[str, Any]`): Restarts a star directory from a photo using `./re` semantics, resuming in `restart_stage` or the first active stage without its `output_mod`, continuing through later stages, appending to existing `LOGS/`, and copying generated artifacts back to `out_target`.

### `bench_batch_py`

- **`w5_eval_astero_seism`** (`(nz: int) -> float`): Evaluates the `w5_astero_seism` benchmark scalar digest for `nz` zones.
- **`w5_eval_binary_rlof_batch`** (`(nz: int, parallel: bool = False) -> _ArrF64`): Evaluates the `w5_binary_rlof` benchmark profile across `nz` binary configurations (shape `(nz,)`), dispatching across the persistent 4-thread worker team when `parallel` is `True`.
- **`w5_eval_riemann_rsp2_batch`** (`(nz: int, parallel: bool = False) -> _ArrF64`): Evaluates the `w5_riemann_rsp2` benchmark profile across `nz` zones (shape `(nz,)`), dispatching across the persistent 4-thread worker team when `parallel` is `True`.

## Lab Drift Scorer (`spyres.lab.drift`, `v0.3.0`)

`spyres.lab.drift` loads and pins the science-target notes of the `v0.3.0` lab, extracts their observables at physical clocks from a run directory, scores a run against the frozen-engine resolution ladder and perturbation ensemble, and writes Markdown and JSON scorecards (`#2216`). It is run as `python -m spyres.lab.drift` and is not part of the `spyres` command line. The note format and the scoring rule are described in [Science Targets and the Drift Scorer v1](../../design/drift-scorer-v1.md).

::: spyres.lab.drift

::: spyres.lab.drift.spec

::: spyres.lab.drift.expr

::: spyres.lab.drift.extract

::: spyres.lab.drift.score

::: spyres.lab.drift.scorecard

::: spyres.lab.drift.cli
