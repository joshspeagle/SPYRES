# MESA 26.4.1 gcov Coverage Overlay & Runner

Builds an isolated instrumented MESA `26.4.1` overlay under `$GCOV_OVERLAY`
without modifying the pristine MESA source/library tree, runs cases from
`benchmarks/history_harness/case_manifest.toml` one at a time with `GCOV_PREFIX`
runtime isolation, and aggregates executed lines onto
`benchmarks/dashboard/routine_inventory.json`.

## Scripts

- `build_gcov_overlay.sh`
  - Copies only `utils/`, `star_data/`, and the 26 compiled package trees while
    symlinking read-only `data/`, `*_test_suite/`, tarballs, and preprocessors.
  - Refuses to overwrite an existing overlay and installs a guard against running
    top-level `./install` on symlinked `data/`.
  - Cleans copied `.o`/`.mod`/`.a`/`.gcno`/`.gcda` artifacts before adding
    `-fprofile-arcs -ftest-coverage -fprofile-update=$GCOV_PROFILE_UPDATE`
    (`GCOV_PROFILE_UPDATE` defaults to `single` for fast boolean line
    reachability `cnt > 0` without `lock addq` overhead; set `atomic` when
    exact counter multiplicity under OpenMP is required) and `--coverage`
    in `utils/makefile_header`, `adipls/make/makefile_adipls`,
    `adipls/make/makefile_adiajobs`, `gyre/gyre/build/Make.inc` (outside the
    `-fsyntax-only` dependency step), and `forum/forum/build/Make.inc`.
  - Records SHA-256 digests of `utils/makefile_header`, `lib/libstar.a`,
    `lib/libbinary.a`, and `lib/libastero.a` in `$MESA_DIR` before and after
    building and fails if any pristine digest changes.

- `run_gcov_cases.py`
  - Reads `benchmarks/history_harness/case_manifest.toml` and baseline wall
    timings from `benchmarks/history_harness/case_timings.toml` (supports
    `--order fastest`, `--skip-existing`, `--exclude-cases`, dynamic
    `--timeout-mult` timeouts, manifest `max_rss_gb` caps defaulting to
    `8.0` GiB, and automatic `../../..` relative host symlinks for cases such
    as `star/starspots`).
  - Builds `_overlay_gcno_catalog.json` via `$MESASDK_ROOT/bin/gcov --json-format --stdout`.
  - Copies each selected case into `$GCOV_WORK/<suite>__<case>`, links
    against `MESA_DIR=$GCOV_OVERLAY`, runs `./rn` with
    `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, `MESA_SKIP_OPTIONAL=t`,
    passes through caller OP mono env vars (`MESA_OP_MONO_DATA_PATH`,
    `MESA_OP_MONO_DATA_CACHE_FILENAME`, `MESA_OP_MONO_MASTER_GRID`), and sets
    `GCOV_PREFIX=$GCOV_WORK/<suite>__<case>/gcda`, `GCOV_PREFIX_STRIP=0`.
  - Maps executed `(file, line_number)` pairs (including `.dek`, `.inc`, `.fypp`
    `--line-numbering`, `include/`, and `ofiles_blstio.f` splits) onto the
    innermost span in `benchmarks/dashboard/routine_inventory.json` and writes
    compact per-case JSONs under `$GCOV_PARSED/`.

- `aggregate_gcov.py`
  - Merges `_overlay_gcno_catalog.json` and per-case JSONs from `--parsed-dir`
    (or `$GCOV_PARSED`) into a TSV with header:
    `file\troutine\troutine_key\tmodule\tlines\tlines_executed\tpct_executed\tcases_count\tcases`.

## Usage

```bash
export MESA_DIR=/path/to/mesa-26.04.1
export MESASDK_ROOT=/path/to/mesasdk
export GCOV_OVERLAY=/path/to/gcov-overlay
export GCOV_WORK=/path/to/gcov-work
export GCOV_PARSED=/path/to/gcov-parsed

# 1. Build the overlay (without modifying $MESA_DIR)
./benchmarks/fortran_mesa/coverage/build_gcov_overlay.sh

# 2. Run one pilot case and emit TSV
python benchmarks/fortran_mesa/coverage/run_gcov_cases.py \
  --cases star/1.3M_ms_high_Z \
  --out-tsv "$GCOV_PARSED/pilot_gcov_by_routine.tsv"

# 3. Re-aggregate existing parsed JSONs
python benchmarks/fortran_mesa/coverage/aggregate_gcov.py \
  --parsed-dir "$GCOV_PARSED" \
  --out "$GCOV_PARSED/r0_gcov_by_routine.tsv"
```

Coverage builds measure reachability only; IEEE bit-exact oracle dumps always
use uninstrumented pristine MESA `26.4.1` builds.
