# Warnings & Diagnostics

`SPYRES` fails loudly by default when inputs, unported namelist controls, or missing data bundles prevent an exact comparison against MESA `26.4.1`. Use this reference to interpret diagnostic tags, test-suite warnings, and validation errors. For step-failure debugging, see [Troubleshooting](../guides/troubleshooting.md).

---

## 1. Strict Input Rejection vs. Diagnostic Mode (`allow_unsupported_controls`)

By default, `allow_unsupported_controls=False` on `star.parse_inlist_bundle`, `star_read_controls`, `star_run_test_suite_case`, `binary_run_test_suite_case`, `star_run_astero_test_suite_case`, and `trace_*_case`. When an inlist sets an unrecognized or unported `&controls` key, strict validation stops with `InvalidInput` or `ValueError`.

If you pass `allow_unsupported_controls=True` or the harness `--allow-unsupported-controls` flag, `SPYRES` ignores unported keys and records the run as `diagnostic (N controls ignored)`.

- **`diagnostic (N controls ignored)`**: Strict validation stopped the run, and a diagnostic rerun ignored `N` unsupported controls.
- **`diagnostic (extras unported: #NNN)`**: The upstream `run_star_extras` or `run_binary_extras` hook is tracked under issue `#NNN` and did not execute.
- **`diagnostic (numerics_mode=fast)`**: The run executed in hardware-dependent `"fast"` mode rather than `"strict"` mode.

Diagnostic runs expose solver progress for development. They never execute what the unmodified inlist requests and never count as MESA `26.4.1` validation passes (see [Tolerance & Discrepancy Ledger](../benchmarks/tolerance-and-discrepancy-ledger.md)).

---

## 2. Missing Data Warnings (`SPYRES_REQUIRE_ZERO_SKIPS`)

`SPYRES_REQUIRE_ZERO_SKIPS` defaults to `True`. When required local bundles such as `mesa_histories`, `mesa_module_hex`, or `mesa-pulse-export-v1` are absent, integration checks fail instead of silently skipping.

If you set `SPYRES_REQUIRE_ZERO_SKIPS=0`, skipped checks emit `NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out)` warnings. Run `spyres data fetch` or set `SPYRES_DATA_DIR` to resolve missing bundles.

---

## 3. External Capture Notices (`SPYRES_ADIPLS_CAPTURES`)

The ADIPLS upstream capture-reference tests of `spyres-adipls` (`modes_parity.rs`, `taps_parity.rs`, `captures_parity.rs`; legacy filenames retained pending a separate Rust test rename) have two kinds of input. The tap comparisons of `modes_parity.rs` and `taps_parity.rs` run from five stored models committed with the oracle data (`adipls_oracles/data/tap_inputs/`), so they need no download. The 2,165-call replay (`modes_parity.rs`, which computes the modes) and the checks of `captures_parity.rs` (control derivation and the decoding of MESA's own `obs_st` and `csummm`, no mode computed) need the `mesa_adipls_captures` bundle, found through `SPYRES_ADIPLS_CAPTURES` or, when that is unset, the fetched copy in the data directory. When the bundle is missing they fail with a message naming the fix (run `spyres data fetch --include-test-inputs` or set `SPYRES_ADIPLS_CAPTURES`). Only with `SPYRES_REQUIRE_ZERO_SKIPS=0` do they print `NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out)` and check nothing. A bundle that is present always fails loudly on missing files or any bit mismatch.

Rebuilding the stored models from their FGONG arrays is not tested because it needs `store_*.bin` files omitted from the bundle; see [Known Gaps](../benchmarks/known-gaps.md).

---

## 4. Configuration & Mid-Run Controls Errors

- **Invalid `SPYRES_NUMERICS_MODE`**: Setting `SPYRES_NUMERICS_MODE` to anything other than `"strict"` or `"fast"` raises `ValueError` during module import.
- **Overlapping data and cache directories**: Setting `SPYRES_CACHE_DIR` inside or overlapping `SPYRES_DATA_DIR` raises `ValueError` to keep downloaded bundles immutable.
- **Missing namelist state in `star_read_controls`**: Calling `star_read_controls` on a `StarModel` not constructed from an inlist raises `StarError::InvalidInput`.
- **Step diagnostics (`StarError::StepFailure` and `report_ierr`)**: Failed Newton iterations return structured residual diagnostics in `StarError::StepFailure`. Setting `report_ierr = True` prints diagnostic messages to stderr.
