# Standalone Rust Extras Workspace (`examples/extras/`)

This standalone Cargo workspace demonstrates the `v0.2.0` user extras build and
loading model described in `docs/design/rust-extras-loading.md`. It lives
outside the root `Cargo.toml` workspace members list so example handlers never
enter `crates/spyres-*`.

## Contents

- `src/lib.rs`: Static dispatch functions for `StarExtras`, `BinaryExtras`,
  and `AsteroExtras` (`AsteroCaseHooks`), failing closed on unknown handlers,
  `language = "python"`, or `status = "unported_fortran_stub"`.
- `src/t_tau_gradr.rs`: Safe Rust port of
  `star/test_suite/T_tau_gradr/src/run_star_extras.f90` using
  `StarModel::apply_extras_controls_diff` to record `CFG-RTW-002` `ExtrasHook`
  updates.
- `src/rsp_format.rs`: GNU Fortran edit descriptors (`fortran_d`, `fortran_e`,
  `fmt_d`, `fmt_list_real`) and `list_directed_real`.
- `src/rsp_period_limit.rs`: `RspPeriodLimitExtras` (LINA summary file,
  period-limit termination, 8 RSP history columns, `sign_Lc` profile column).
- `src/rsp_gyre.rs`: `RspGyreExtras` (`other_rsp_linear_analysis`, `GyreMesa`,
  `eigfunc.<n_pg>.dat`, `n_pg < 1` error `#169`, `rsp_LINA_*` untouched
  `#1727`).
- `src/rsp_check_2nd_crossing.rs`: `RspCheck2ndCrossingExtras`
  (`other_rsp_build_model`, list-directed track parser, `do1_rsp_build` calls,
  red/blue edge interpolation via `interpolate_vector_pm`, report flush on
  error).
- `src/twin_studies.rs`: `TwinStudiesExtras` wrapping `RspPeriodLimitExtras`
  with all three optional outputs disabled.
- `src/star.rs`: per-case constructors for the ten RSP and multi-star handlers
  ported from `tests/case_extras/rsp_extras.py`.
- `src/main.rs`: Minimal CLI binary (`spyres-examples-extras`) listing linked
  handlers and running dispatched star cases.
- `tests/t_tau_gradr_oracle.rs`: Integration check comparing `T_tau_gradr`
  `LOGS/history.data` byte-for-byte against stored MESA `26.4.1` output on every
  line outside the five toolchain-provenance strings on header line 3
  (`compiler`, `build`, `MESA_SDK_version`, `math_backend`, `date`).
- `tests/extras_tests.rs`: Dispatch, formatting, hook, and failure-path tests
  for `LINKED_STAR_HANDLERS` and the ten RSP and multi-star handlers.

## Linked `StarExtras` Handlers (11)

| Handler Key | Implementation | 8 hist cols | `LINA` file | `sign_Lc` | Extra Hooks |
|---|---|---:|---:|---:|---|
| `examples_extras::TTauGradrExtras` | `TTauGradrExtras` | no | no | no | `extras_controls`, `extras_finish_step`, `apply_extras_controls_diff` |
| `examples_extras::star::rsp_BEP` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_BLAP` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_Cepheid` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_Delta_Scuti` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_RR_Lyrae` | `RspPeriodLimitExtras` | no | yes | no | none |
| `examples_extras::star::rsp_Type_II_Cepheid` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_save_and_load_file` | `RspPeriodLimitExtras` | no | yes | no | none |
| `examples_extras::star::rsp_gyre` | `RspGyreExtras` | no | no | no | `other_rsp_linear_analysis` |
| `examples_extras::star::rsp_check_2nd_crossing` | `RspCheck2ndCrossingExtras` | no | no | no | `other_rsp_build_model` |
| `examples_extras::star::twin_studies` | `TwinStudiesExtras` | no | no | no | `extras_finish_step` (`multi_stars_extras.inc` runs in `spyres_star::run_multi_stars_stage`) |

## RSP Notes and Open Gaps (`#1834`)

1. `StarExtras::other_rsp_linear_analysis` does not pass `case_dir` or
   `mesa_dir`. `RspGyreExtras` relies on `set_staged_case_dir` (invoked by
   `spyres_runner::star`, not by `spyres_star::run_do_one_stage`) and
   `MESA_DIR` (or `RspGyreExtras::with_mesa_dir`), failing loudly if
   `set_staged_case_dir` was never called.
2. `StarExtras::other_rsp_build_model` receives `bundle.case_dir` and relies on
   `set_output_dir` for `work_dir` (invoked by `spyres_runner::star`, not by
   `spyres_star::run_do_one_stage`).
3. `RspBuildOutcome` has no dedicated variant for `rsp_check_2nd_crossing`
   when no blue edge is found (`ierr = 0` with no model built); returning
   `Ok(None)` currently causes `rsp/driver.rs` to report that
   `other_rsp_build_model` is missing.
4. `RspState::lina_periods` and `RspState::lina_growth_rates` have fixed
   length 3, while upstream `RSP_nmodes` permits up to 15.
   `RspPeriodLimitExtras::extras_start_step` returns `ExtrasDirective::Error`
   when `model.controls.rsp.nmodes > 3`.
5. `run_multi_stars_stage` shares one `&mut dyn StarExtras` instance across
   every star in `multi_stars_job`. `twin_studies` holds no per-star mutable
   state today, though future multi-star cases with mutable state will need a
   per-star factory.
6. `RspPeriodLimitExtras::extras_start_step` requires `set_staged_case_dir`
   before writing `x_character_ctrl(10)` and fails with
   `ExtrasDirective::Error` rather than silently skipping the write.

## Commands

```bash
cargo fmt --manifest-path examples/extras/Cargo.toml --all -- --check
cargo clippy --manifest-path examples/extras/Cargo.toml --all-targets --profile ci -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path examples/extras/Cargo.toml --no-deps
cargo test --manifest-path examples/extras/Cargo.toml --profile ci
```

See `docs/reference/rust-extras-api.md` for the frozen crate-root API surface.
