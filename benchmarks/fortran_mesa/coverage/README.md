# MESA 26.4.1 gcov Coverage Overlay & Runner

Builds an isolated instrumented MESA `26.4.1` overlay under `$GCOV_OVERLAY`
without modifying the pristine MESA source/library tree, runs cases from
`benchmarks/history_harness/case_manifest.toml` one at a time with `GCOV_PREFIX`
runtime isolation, and aggregates executed lines onto
`benchmarks/dashboard/routine_inventory.json`.

## Scripts

- `build_gcov_overlay.sh`
  - Copies only `utils/`, `star_data/`, and the 26 compiled package trees while
    symlinking read-only `*_test_suite/`, tarballs, preprocessors, and static
    data directories; creates real directories for `$GCOV_OVERLAY/data/` and
    every `data/*/cache/` subdir (isolating `eosPC_support_data`, which ignores
    `$MESA_CACHES_DIR`, alongside `colors_data`, `eosDT_data`,
    `ionization_data`, `kap_data`, and `rates_data` which honour
    `$MESA_CACHES_DIR` unless overridden by an inlist) so runtime table
    generation and binary `.bin` caches stay isolated in the overlay with an
    empty initial `cache/`.
  - Refuses to overwrite an existing overlay, rejects equal or nested
    `$GCOV_OVERLAY` / `$MESA_DIR` paths, and installs a guard against running
    top-level `./install` on symlinked `data/`.
  - Cleans copied `.o`/`.mod`/`.a`/`.gcno`/`.gcda` artifacts before adding
    `-fprofile-arcs -ftest-coverage -fprofile-update=$GCOV_PROFILE_UPDATE`
    (`GCOV_PROFILE_UPDATE` defaults to `single` for fast boolean line
    reachability `cnt > 0` without `lock addq` overhead; set `atomic` when
    exact counter multiplicity under OpenMP is required) and `--coverage`
    in `utils/makefile_header`, `adipls/make/makefile_adipls`,
    `adipls/make/makefile_adiajobs`, `gyre/gyre/build/Make.inc` (outside the
    `-fsyntax-only` dependency step), and `forum/forum/build/Make.inc`.
  - Records SHA-256 digests of core `$MESA_DIR` artifacts and walks the entire
    pristine `$MESA_DIR` tree before and after building, failing if any entry
    is added, removed, or modified. Also inspects every non-symlinked overlay
    source file against `benchmarks/dashboard/routine_inventory.json` SHA-256
    and writes provenance (`isolated_data_caches` included) into
    `$GCOV_OVERLAY/gcov_build_summary.json`.

- `run_gcov_cases.py`
  - Requires `--caches-dir` (or `$MESA_CACHES_DIR`) outside `$MESA_DIR` and
    `$GCOV_OVERLAY`, checks isolated `overlay/data/*/cache/` dirs, walks
    `$MESA_DIR` before and after runs so no MESA run can write caches into the
    pristine tree, and records per-case `caches_dir_started_empty`,
    `overlay_data_caches_started_empty`, `caches_dir_files_created`, and
    `overlay_cache_files_created` across every outcome (including failed,
    timed-out, and RSS-killed runs). Note that OP-mono caching
    (`$MESA_OP_MONO_DATA_CACHE_FILENAME` / `op_mono_data_cache_filename`)
    lives outside `$MESA_DIR` wherever the caller points it; neither the
    pristine `$MESA_DIR` check nor the cache provenance gate watches an
    external OP-mono cache path unless placed inside `$MESA_CACHES_DIR`.
  - Reads `benchmarks/history_harness/case_manifest.toml` and baseline wall
    timings from `benchmarks/history_harness/case_timings.toml` (supports
    `--order fastest`, `--skip-existing`, `--exclude-cases`, dynamic
    `--timeout-mult` timeouts, manifest `max_rss_gb` caps defaulting to
    `5.5` GiB, and automatic `../../..` relative host symlinks for cases such
    as `star/starspots`). `--skip-existing` skips only `ok` JSONs whose
    schema and provenance match the active overlay, and implicitly overwrites
    stale work directories for non-`ok` or stale cases.
  - Checks stage step counts, stage termination codes, and exception evidence
    against `benchmarks/history_harness/mesa_terminations.toml`
    (`status = "ref_mismatch"` on mismatch). Fails loudly on unset declared
    `data_bundles` env vars and requires prior `rn_exit_code` for `--parse-only`.
  - Builds `_overlay_gcno_catalog.json` via strict `$MESASDK_ROOT/bin/gcov --json-format --stdout`
    (no PATH fallback).
  - Copies each selected case into `$GCOV_WORK/<suite>__<case>`, links
    against `MESA_DIR=$GCOV_OVERLAY`, sets `MESA_CACHES_DIR`, runs `./rn` with
    `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, `MESA_SKIP_OPTIONAL=t`,
    passes through caller OP mono env vars (`MESA_OP_MONO_DATA_PATH`,
    `MESA_OP_MONO_DATA_CACHE_FILENAME`, `MESA_OP_MONO_MASTER_GRID`), and sets
    `GCOV_PREFIX=$GCOV_WORK/<suite>__<case>/gcda`, `GCOV_PREFIX_STRIP=0`.
  - Scans both runtime `.gcda` files and unpaired per-case `.gcno` objects in
    work dirs, maps executed `(file, line_number)` pairs (including
    single-site `.dek`/`.inc` crediting onto host routines, multi-site
    `qsort_inline.inc:<fragment>` rows, `forum/forum/` `functions` excluding
    compiler `__copy_`/`__final_` helpers, `.fypp` `--line-numbering`,
    `include/`, and `ofiles_blstio.f` splits) onto the innermost span in
    `benchmarks/dashboard/routine_inventory.json`, and writes `compiled_files`
    plus unhit per-case routine spans into provenance-stamped
    (`schema_version = 3`) per-case JSONs under `$GCOV_PARSED/`.

- `aggregate_gcov.py`
  - Requires `_overlay_gcno_catalog.json` (`schema_version = 3`), validates
    per-case JSON provenance against the active catalog (classifying stale
    runs solely under `stale` and ignoring non-`ok`/unexpected runs), merges
    per-case `compiled_files` and unhit per-case routine spans, and refuses to
    emit a TSV when any manifest case is missing, non-`ok`, or stale, or when
    `caches_dir_consistent`, `cold_cache_covered`, or `cache_provenance_clean`
    fails (checking live `$MESA_CACHES_DIR` and `$GCOV_OVERLAY/data/*/cache/`
    end-state attribution against `ok` runs), unless `--allow-incomplete` is
    passed.
  - Writes a 10-column TSV:
    `file\troutine\troutine_key\tmodule\tcoverage_status\tlines\tlines_executed\tpct_executed\tcases_count\tcases`
    (with `coverage_status` in `executed`, `not_executed`, `not_executed_incomplete`,
    `no_executable_lines`, `no_gcno`; `pct_executed = "-"` when `lines == 0`)
    alongside a `<out>.summary.json` sidecar reporting `cases_by_status`,
    `caches_dir_consistent`, `cold_cache_cases`, `cold_overlay_data_cache_cases`,
    `cold_cache_covered`, `non_ok_cache_creators`,
    `unattributed_cache_files`, `unattributed_overlay_cache_files`,
    `cache_provenance_clean`, and provenance.

## Usage

```bash
export MESA_DIR=/path/to/mesa-26.04.1
export MESASDK_ROOT=/path/to/mesasdk
export GCOV_OVERLAY=/path/to/gcov-overlay
export GCOV_WORK=/path/to/gcov-work
export GCOV_PARSED=/path/to/gcov-parsed
export MESA_CACHES_DIR=/path/to/mesa-gcov-caches

# 1. Build the overlay (without modifying $MESA_DIR)
./benchmarks/fortran_mesa/coverage/build_gcov_overlay.sh

# 2. Run one pilot case and emit a partial TSV + summary sidecar
python benchmarks/fortran_mesa/coverage/run_gcov_cases.py \
  --cases star/1.3M_ms_high_Z \
  --allow-incomplete \
  --out-tsv "$GCOV_PARSED/pilot_gcov_by_routine.tsv"

# 3. Re-aggregate existing parsed JSONs once all manifest cases are ok
python benchmarks/fortran_mesa/coverage/aggregate_gcov.py \
  --parsed-dir "$GCOV_PARSED" \
  --out "$GCOV_PARSED/r0_gcov_by_routine.tsv"
```

## Hosted runs

`.github/workflows/mesa-overlay.yml` runs the same scripts on GitHub-hosted
runners, one job per case (at most 16 per dispatch). A `build` dispatch
downloads the SDK and MESA `26.4.1` from Zenodo (SHA-256 pinned in the
workflow), runs MESA's `./install`, builds the overlay with
`build_gcov_overlay.sh`, and keeps the result as a 30-day artifact; later
dispatches name that run with `build_run_id`:

```bash
gh workflow run mesa-overlay.yml -f mode=build
gh workflow run mesa-overlay.yml -f mode=gcov -f build_run_id=<run id> \
  -f cases="star/1.3M_ms_high_Z star/timing"
```

Each case job runs `run_gcov_cases.py` with its own empty
`$MESA_CACHES_DIR` and uploads `<suite>__<case>.json`,
`_overlay_gcno_catalog.json` and the run logs. A case run cold executes the
routines that build MESA's binary caches, which a run in a warm local sweep
skips, so its JSON can hold more lines than one from a local sweep that
shared a caches directory. `aggregate_gcov.py` merges only JSONs whose
provenance matches one overlay build, so merge the JSONs of dispatches that
share a `build_run_id`, and do not mix them with local runs.

Coverage builds measure reachability only; IEEE bit-exact oracle dumps always
use uninstrumented pristine MESA `26.4.1` builds.

The same build also serves `mode=artifacts` (`#1024`), which runs
`scripts/mesa_reference/capture_mesa_artifacts.py` against the pristine tree,
not the overlay. Each case is staged as `run_gcov_cases.py` stages it
(`regenerated_inputs`, `../../..` cases inside a linked copy of the tree) and
run with `MESA_SKIP_OPTIONAL=t`. The job uploads every declared output
(profiles and `profiles.index`, photos, `.mod` files, `map.data`, astero and
extras outputs, per-stage snapshots) with an `artifacts_manifest.json`. It
fails unless the per-stage steps and codes match `mesa_terminations.toml` and
`mesa_stage_steps.json`, and unless every output the stored
`mesa-histories-v4` run of the case holds (`.mod` files and history files,
whose `date`, `compiler`, `build`, `MESA_SDK_version` and `math_backend`
header values may differ) is reproduced byte for byte: the job unpacks that
case from the `data-v1` release archive after checking the archive against
`bundles.toml`. A hosted run that does not reproduce the stored run is not a
reference. `case-run.yml` with `compare_artifacts=true` and
`artifacts_run_id=<that run>` compares a SPYRES run's outputs with them byte
for byte:

```bash
gh workflow run mesa-overlay.yml -f mode=artifacts -f build_run_id=<run id> \
  -f max_rss_gb=14 -f cases="star/timing binary/jdot_gr_check"
gh workflow run case-run.yml --ref <branch> -f mode=harness \
  -f compare_artifacts=true -f artifacts_run_id=<artifacts run id> \
  -f cases="star/timing binary/jdot_gr_check"
```

## Oracle reach reports (`#1520`)

`oracle_reach.py` measures which census-taken lines of each routine the
exact-oracle sources execute, and writes
`benchmarks/dashboard/reach/<module>.toml`. Subcommands:

* `run <module>`: run each Fortran driver (or MESA module test) under
  `--coverage` in a private copy of the MESA tree (needs `MESA_CACHES_DIR`
  and `GCOV_PREFIX` outside the overlay, a work directory of at most 100
  characters outside the overlay, and the overlay's caches, `lib/` and
  `*/make` unchanged afterwards);
* `report <module>`: combine the hits with the census;
* `census`: write `reach/census.toml` (target case ids from the case
  manifest, finished ids, hash); `check` and `census --check` compare with
  the committed files.

Reach counts lines executed, not lines whose output a row compares. A module
test credits every line the tester runs. A source whose rows differ under
coverage, or with no Fortran driver, reaches nothing. The routine table gate
(`_oracle_reach.py`) demotes ids that are missing, stale, unmeasured,
unreached, or judged against an incomplete census.
