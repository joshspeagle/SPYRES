#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Shared Rust (`cargo llvm-cov`) and Python (`pytest --cov`) line-coverage
# runner invoked by `.github/workflows/dashboard.yml` (#174, #345).
#
# Rust unit coverage runs as shards (`rust-shard`) sized from measured runs so
# no shard hits the job limit; instrumented strict case-run coverage builds one
# wheel (`rust-case-build`) and executes strict harness shards (`rust-case-shard`);
# `merge_lcov.py` combines shard LCOV files (#345, S6-1).

set -euo pipefail

MODE="${1:?Usage: run_coverage.sh rust-shard <package|rest> <index> <total> <out.lcov> | rust-case-build <wheel-dir> | rust-case-shard <short|canary|all> <index> <total> <out.lcov> | python <output-json> | python-shard <index> <total> <out-cov>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Multi-hundred-step evolutions are left out under instrumentation; they run
# uninstrumented in the CI test shards.
RUST_SKIPS=(
  test_just_call_my_extras_
  test_all_pinned_raw_eos_slices_fit_without_non_finite_entries
  test_all_eight_astero_cases_bounded_eight_steps_pass
  test_surface_effects_case_recovers_synthetic_targets_and_bison_solar_fits
  test_coupled_double_bh_35_steps_preserves_star_controls
  test_recursive_binary_inlists_and_all_8_cases_capped_4_steps
  test_uncapped_
  test_rsp_hyd_multicycle_period_save_load_and_photo_restart_parity
  test_rsp_hyd_step1_matches_all_7_mesa_26_4_1_reference_models
  test_rsp_lina_and_steffen_edges_match_mesa_26_4_1_5m_reference
  test_rsp_build_and_lina_match_all_7_mesa_26_4_1_reference_models
  test_rsp_check_2nd_crossing_on_7m_mesa_test_suite
  test_default_am_d_mix_zero_omega_transport_and_gold2_chem_increment_convergence
  test_relax_composition_with_henyey_low_metallicity_equilibration
  test_point_mass_rlof_binary_is_bit_identical_across_thread_counts
  test_two_star_coupled_binary_is_bit_identical_across_thread_counts
  test_binary_checkpoint_restart_in_child_process_is_bit_exact
)

case "$MODE" in
  rust-shard)
    # One shard of the Rust coverage run (#345, S6-1). `scripts/ci/cargo_test_shard.py`
    # splits `spyres-star`, `spyres-binary`, `spyres-gyre`, `spyres-astero`,
    # and `spyres-runner`; `rest` covers every remaining workspace crate except
    # `spyres-py`.
    # Each shard writes an LCOV report; `scripts/dashboard/merge_lcov.py` merges them.
    PACKAGE="${2:?package or rest}"
    INDEX="${3:?shard index}"
    TOTAL="${4:?shard total}"
    OUT_LCOV="${5:?output LCOV path}"
    mkdir -p "$(dirname "$OUT_LCOV")"
    cd "$REPO_ROOT"
    # Instrumented builds through plain `cargo test`, so the shard script
    # partitions exactly as in CI. The `ci` profile (no LTO, 16 codegen
    # units) replaces `--release` (fat LTO, one codegen unit).
    eval "$(cargo llvm-cov show-env --sh)"
    # Coverage counters are plain memory shared by all threads, so worker
    # threads that run the same code contend for the same cache lines. On
    # one instrumented test binary, four rayon threads took 682 s of CPU and
    # 178 s wall against 69 s and 55 s with one (#345). Line coverage does
    # not depend on the thread count; cargo still runs tests in parallel.
    export RAYON_NUM_THREADS=1
    cargo llvm-cov clean --workspace
    TARGET_DIR="${CARGO_LLVM_COV_TARGET_DIR:-$REPO_ROOT/target}"
    BUILD_DIR="${CARGO_LLVM_COV_BUILD_DIR:-$TARGET_DIR}"
    python3 scripts/dashboard/export_shard_lcov.py clean-stale \
      --repo-root "$REPO_ROOT" \
      --build-dir "$BUILD_DIR" \
      --profile ci \
      --exclude-crate spyres-py
    if [ "$PACKAGE" = "rest" ]; then
      SKIP_ARGS=()
      for name in "${RUST_SKIPS[@]}"; do SKIP_ARGS+=(--skip "$name"); done
      ALL=$(ls crates | grep -vxE 'spyres-(py|star|astero|binary|gyre|runner)')
      A='spyres-(adipls|atm|autodiff|bench|chem|colors|const|crlibm-sys|data)'
      B='spyres-(eos|hdf5|interp1d|interp2d|ionization)'
      case "$INDEX" in
        1) SEL=$(grep -xE "$A" <<<"$ALL") ;;
        2) SEL=$(grep -xE "$B" <<<"$ALL") ;;
        3) SEL=$(grep -vxE "$A|$B" <<<"$ALL") ;;
      esac
      echo "packages: $SEL"
      # shellcheck disable=SC2046
      cargo test --no-fail-fast $(printf -- '-p %s ' $SEL) --profile ci -- "${SKIP_ARGS[@]}"
    else
      SHARD_SKIPS=()
      for name in "${RUST_SKIPS[@]}"; do SHARD_SKIPS+=(--skip "$name"); done
      python3 scripts/ci/cargo_test_shard.py --package "$PACKAGE" \
        --index "$INDEX" --total "$TOTAL" --profile ci "${SHARD_SKIPS[@]}"
    fi
    # Export each instrumented binary separately and union line hits via
    # `merge_lcov.py` so multi-object LLVM function deduplication cannot zero
    # inlined routines across crates (#345).
    python3 scripts/dashboard/export_shard_lcov.py export \
      --repo-root "$REPO_ROOT" \
      --target-dir "$TARGET_DIR" \
      --build-dir "$BUILD_DIR" \
      --profile ci \
      --exclude-crate spyres-py \
      --out-lcov "$OUT_LCOV"
    ;;
  rust-case-build)
    WHEEL_DIR="${2:?Usage: run_coverage.sh rust-case-build <wheel-dir>}"
    mkdir -p "$WHEEL_DIR"
    cd "$REPO_ROOT"
    eval "$(cargo llvm-cov show-env --sh --no-cfg-coverage)"
    BUILD_PROF_DIR="${RUNNER_TEMP:-/tmp}/spyres-cov-build-profraw"
    mkdir -p "$BUILD_PROF_DIR"
    export LLVM_PROFILE_FILE="${BUILD_PROF_DIR}/build-%p-%m.profraw"
    export MATURIN_PEP517_ARGS="--profile=ci"
    python3 -m pip wheel --no-build-isolation --no-deps -w "$WHEEL_DIR" .
    python3 - "$WHEEL_DIR" <<'PY'
import pathlib, subprocess, sys, tempfile, zipfile
wheels = list(pathlib.Path(sys.argv[1]).glob("*.whl"))
assert len(wheels) == 1, f"Expected 1 wheel in {sys.argv[1]}, got {wheels}"
with zipfile.ZipFile(wheels[0]) as zf:
    sos = [n for n in zf.namelist() if "spyres/_rust" in n and n.endswith(".so")]
    assert sos, f"Wheel {wheels[0]} missing spyres._rust shared object"
    with tempfile.TemporaryDirectory() as td:
        so_path = pathlib.Path(zf.extract(sos[0], td))
        out = subprocess.check_output(["readelf", "-SW", str(so_path)], text=True)
        assert "__llvm_covmap" in out or "__llvm_cov" in out, (
            f"Instrumented section missing in {sos[0]}:\n{out}"
        )
        print(f"Verified LLVM coverage instrumentation in {wheels[0].name} ({sos[0]})")
PY
    ;;
  rust-case-shard)
    CASE_MODE="${2:?mode (short|canary|all)}"
    INDEX="${3:?shard index}"
    TOTAL="${4:?shard total}"
    OUT_LCOV="${5:?output LCOV path}"
    mkdir -p "$(dirname "$OUT_LCOV")"
    cd "$REPO_ROOT"
    SYSROOT="$(rustc --print sysroot)"
    HOST="$(rustc -vV | awk '/host:/ {print $2}')"
    LLVM_BIN="${SYSROOT}/lib/rustlib/${HOST}/bin"
    LLVM_PROFDATA="${LLVM_BIN}/llvm-profdata"
    LLVM_COV="${LLVM_BIN}/llvm-cov"
    if [ ! -x "$LLVM_PROFDATA" ] || [ ! -x "$LLVM_COV" ]; then
      echo "Missing llvm-profdata/llvm-cov at ${LLVM_BIN}; install llvm-tools-preview" >&2
      exit 1
    fi
    SO_PATH="$(python3 -c 'import spyres._rust as r; print(r.__file__)')"
    PROFRAW_DIR="${RUNNER_TEMP:-/tmp}/spyres-case-profraw-${CASE_MODE}-${INDEX}"
    WORK_DIR="${RUNNER_TEMP:-/tmp}/spyres-case-work-${CASE_MODE}-${INDEX}"
    PROFDATA="${RUNNER_TEMP:-/tmp}/spyres-case-${CASE_MODE}-${INDEX}.profdata"
    mkdir -p "$PROFRAW_DIR" "$WORK_DIR"
    export LLVM_PROFILE_FILE="${PROFRAW_DIR}/case-%p-%m.profraw"
    # Keep 1 Rayon/BLAS thread per worker while running up to 2 worker
    # processes concurrently so instrumented coverage counters avoid atomic
    # cache-line contention (#345).
    export RAYON_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    mapfile -t HARNESS_ARGS < <(
      python3 scripts/dashboard/case_coverage_plan.py harness-args \
        --mode "$CASE_MODE" --shard "$INDEX" --total "$TOTAL" \
        | tr ' ' '\n'
    )
    python3 -m spyres.cli harness run \
      "${HARNESS_ARGS[@]}" \
      --jobs 2 \
      --max-rss-gb 5.5 \
      --case-rss-ceilings \
      --work-dir "$WORK_DIR/logs" \
      --json-out "$WORK_DIR/shard_${INDEX}.json"
    python3 - "$WORK_DIR/shard_${INDEX}.json" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
cases = payload.get("cases", [])
assert cases, f"No cases recorded in {sys.argv[1]}"
allowed = frozenset({"pass", "pass (history only)"})
non_pass = [
    f"{c.get('suite')}/{c.get('case')}: {c.get('verdict')}"
    for c in cases
    if c.get("verdict") not in allowed
]
assert not non_pass, f"Non-pass verdicts in instrumented coverage shard: {non_pass}"
print(f"All {len(cases)} instrumented cases passed bit-identically.")
PY
    shopt -s nullglob
    PROFRAWS=("${PROFRAW_DIR}"/*.profraw)
    if [ "${#PROFRAWS[@]}" -eq 0 ]; then
      echo "No .profraw files produced in ${PROFRAW_DIR}" >&2
      exit 1
    fi
    "$LLVM_PROFDATA" merge -sparse "${PROFRAWS[@]}" -o "$PROFDATA"
    "$LLVM_COV" export --format=lcov \
      --instr-profile="$PROFDATA" \
      --ignore-filename-regex='(/\.cargo/|/rustc/|(^|/)crates/spyres-py/|(^|/)(unit_tests/|tests/|tests\.rs$|[^/]*_tests\.rs$))' \
      "$SO_PATH" > "$OUT_LCOV"
    if ! grep -q '^DA:' "$OUT_LCOV"; then
      echo "Exported LCOV ${OUT_LCOV} contains no DA records" >&2
      exit 1
    fi
    ;;
  python)
    OUT_JSON="${2:?Usage: run_coverage.sh python <output-json>}"
    mkdir -p "$(dirname "$OUT_JSON")"
    PYTEST_BIN="${PYTEST_BIN:-pytest}"
    PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
      "$PYTEST_BIN" -c "$REPO_ROOT/pyproject.toml" \
      "$REPO_ROOT/src" \
      "$REPO_ROOT/tests" \
      --ignore="$REPO_ROOT/tests/dashboard_docs/test_docs_snippets.py" \
      --ignore="$REPO_ROOT/tests/dashboard_docs/test_mesa_paper_figures.py" \
      --ignore-glob="$REPO_ROOT/tests/harness/test_e2e_*.py" \
      -k "not test_dashboard_freshness_gate_matches_committed_outputs" \
      --cov="$REPO_ROOT/src/spyres" \
      --cov-report="json:$OUT_JSON" \
      -q
    ;;
  python-shard)
    INDEX="${2:?Usage: run_coverage.sh python-shard <index> <total> <out-cov>}"
    TOTAL="${3:?shard total}"
    OUT_COV="${4:?output .coverage file}"
    mkdir -p "$(dirname "$OUT_COV")"
    OUT_COV="$(cd "$(dirname "$OUT_COV")" && pwd)/$(basename "$OUT_COV")"
    PYTEST_BIN="${PYTEST_BIN:-pytest}"
    cd "$REPO_ROOT"
    mapfile -t SHARD_TARGETS < <(
      python3 "$REPO_ROOT/scripts/ci/pytest_shard.py" \
        --index "$INDEX" --total "$TOTAL" --include-history-harness \
        | tr ' ' '\n'
    )
    PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
      COVERAGE_FILE="$OUT_COV" \
      "$PYTEST_BIN" -c "$REPO_ROOT/pyproject.toml" \
      "${SHARD_TARGETS[@]}" \
      -k "not test_dashboard_freshness_gate_matches_committed_outputs" \
      --cov="$REPO_ROOT/src/spyres" \
      --cov-report= \
      -q
    ;;
  *)
    echo "Unknown coverage mode: $MODE (expected 'rust-shard', 'rust-case-build', 'rust-case-shard', 'python', or 'python-shard')" >&2
    exit 2
    ;;
esac
