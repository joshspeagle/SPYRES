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
- `src/star.rs`: per-case constructors for the twenty `star/*` handlers
  ported from `tests/case_extras/rsp_extras.py`,
  `tests/case_extras/star_ns_wd_simplex.py`, and
  `tests/case_extras/star_mixing_init.py`.
- `src/star_ns_wd_simplex.rs`: `NeutronStarEnvStarExtras`,
  `WdCool06MStarExtras`, `WdNovaBurstStarExtras`, `PreMs1MToWdStarExtras`, and
  `SimplexSolarCalibrationStarExtras`.
- `src/star_mixing_init.rs`: `ExtendedConvectivePenetrationStarExtras`,
  `MakeEnvStarExtras`, and `TzoStarExtras` (including shared TOV
  `other_cgrav`).
- `src/main.rs`: Minimal CLI binary (`spyres-examples-extras`) listing linked
  handlers and running dispatched star, binary, and astero cases.
- `tests/t_tau_gradr_oracle.rs`: Integration check comparing `T_tau_gradr`
  `LOGS/history.data` byte-for-byte against stored MESA `26.4.1` output on every
  line outside the five toolchain-provenance strings on header line 3
  (`compiler`, `build`, `MESA_SDK_version`, `math_backend`, `date`).
- `tests/extras_tests.rs`: Dispatch, formatting, hook, and failure-path tests
  for `LINKED_STAR_HANDLERS` and the ten RSP and multi-star handlers.
- `tests/star_ns_wd_mix_tests.rs`: Dispatch and unit tests for the ten
  `star_ns_wd_simplex` and `star_mixing_init` handlers.

## Linked `StarExtras` Handlers (22)

| Handler Key | Implementation | 8 hist cols | `LINA` file | `sign_Lc` | Extra Hooks |
|---|---|---:|---:|---:|---|
| `examples_extras::TTauGradrExtras` | `TTauGradrExtras` | no | no | no | `extras_controls`, `extras_finish_step`, `apply_extras_controls_diff` |
| `examples_extras::star::1M_pre_ms_to_wd` | `PreMs1MToWdStarExtras` | no | no | no | `extras_controls`, `other_mesh_delta_coeff_factor` |
| `examples_extras::star::T_tau_gradr` | `TTauGradrExtras` (alias) | no | no | no | `extras_controls`, `extras_finish_step`, `apply_extras_controls_diff` |
| `examples_extras::star::extended_convective_penetration` | `ExtendedConvectivePenetrationStarExtras` | no | no | no | `extras_controls`, `other_adjust_mlt_gradt_fraction`, `other_overshooting_scheme`, `extras_after_evolve` |
| `examples_extras::star::make_env` | `MakeEnvStarExtras` | no | no | no | `extras_controls` (`star_lib` envelope builder writing `start.mod`) |
| `examples_extras::star::ns_c` | `NeutronStarEnvStarExtras` | no | no | no | `other_cgrav` |
| `examples_extras::star::ns_h` | `NeutronStarEnvStarExtras` | no | no | no | `other_cgrav` |
| `examples_extras::star::ns_he` | `NeutronStarEnvStarExtras` | no | no | no | `other_cgrav` |
| `examples_extras::star::rsp_BEP` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_BLAP` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_Cepheid` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_Delta_Scuti` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_RR_Lyrae` | `RspPeriodLimitExtras` | no | yes | no | none |
| `examples_extras::star::rsp_Type_II_Cepheid` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_save_and_load_file` | `RspPeriodLimitExtras` | no | yes | no | none |
| `examples_extras::star::rsp_gyre` | `RspGyreExtras` | no | no | no | `other_rsp_linear_analysis` |
| `examples_extras::star::rsp_check_2nd_crossing` | `RspCheck2ndCrossingExtras` | no | no | no | `other_rsp_build_model` |
| `examples_extras::star::simplex_solar_calibration` | `SimplexSolarCalibrationStarExtras` | no | no | no | `extras_controls`, `other_mesh_functions`, `extras_check_model`, `extras_finish_step`, `extras_after_evolve` |
| `examples_extras::star::twin_studies` | `TwinStudiesExtras` | no | no | no | `extras_finish_step` (`multi_stars_extras.inc` runs in `spyres_star::run_multi_stars_stage`) |
| `examples_extras::star::tzo` | `TzoStarExtras` | no | no | no | `extras_controls`, `other_cgrav`, `extras_start_step`, `extras_check_model` |
| `examples_extras::star::wd_cool_0.6M` | `WdCool06MStarExtras` | no | no | no | `extra_profile_columns` (`zbar_div_abar`, `eosPC_fraction`) |
| `examples_extras::star::wd_nova_burst` | `WdNovaBurstStarExtras` | no | no | no | `extras_startup`, `other_photo_read`, `other_photo_write`, `extras_check_model`, `extra_profile_columns` |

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

## `star_ns_wd_simplex` and `star_mixing_init` Notes and Open Gaps (`#1834`)

1. `MakeEnvStarExtras`, `PreMs1MToWdStarExtras`, and
   `SimplexSolarCalibrationStarExtras` rely on `set_staged_case_dir` because
   `StarExtras::extras_controls` does not receive `case_dir`. `make_env` fails
   loudly if `x_logical_ctrl(1)` is true and `set_staged_case_dir` was not
   called; `1M_pre_ms_to_wd` fails loudly if
   `use_other_mesh_delta_coeff_factor` is true and `set_staged_case_dir` was
   not called.
2. `SimplexSolarCalibrationStarExtras` matches the single-sample
   (`just_do_first_values = .true.`) port from `tests/case_extras/`:
   multi-sample simplex optimization and `save_info_for_last_model` remain
   unported and return explicit errors referencing `#162`.
3. `SimplexSolarCalibrationStarExtras::calc_current_rms` reads
   `data/star_data/solar_csound.data` from `with_mesa_dir(...)` or `MESA_DIR`,
   failing loudly if neither is configured.
4. `TzoStarExtras::extras_check_model` returns
   `ExtrasDirective::Terminate("PASS: Have reached requested NS mass")`, as
   `ExtrasDirective::Terminate(String)` does not carry an explicit `t_xtra1`
   slot identifier separate from `t_extras_check_model`.

## Commands

```bash
cargo fmt --manifest-path examples/extras/Cargo.toml --all -- --check
cargo clippy --manifest-path examples/extras/Cargo.toml --all-targets --profile ci -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path examples/extras/Cargo.toml --no-deps
cargo test --manifest-path examples/extras/Cargo.toml --profile ci
```

See `docs/reference/rust-extras-api.md` for the frozen crate-root API surface.
