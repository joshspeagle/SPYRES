# Standalone Rust Extras Examples (`examples/extras/`)

Standalone Cargo workspace holding worked-example Safe Rust translations of
upstream MESA `run_star_extras.f90` handlers, kept outside the root
`Cargo.toml` members list so `crates/spyres-*` never contain test-case names
or depend on example code (`docs/design/rust-extras-loading.md`, `#1834`).

## Layout

- `Cargo.toml`: standalone `[workspace]` with `publish = false`,
  `[workspace.lints.rust] unsafe_code = "forbid"`, `[profile.ci]` matching the
  root workspace, and path dependencies on only the crates used here
  (`spyres-const`, `spyres-gyre`, `spyres-interp1d`, `spyres-math`,
  `spyres-star`). `spyres-binary`, `spyres-astero`, and `spyres-runner` will be
  added when binary, astero, and staged harness execution land (`#1834`,
  `#1835`).
- `src/lib.rs`: exports `LINKED_STAR_HANDLERS` and
  `dispatch_star_handler(handler)` (fail-closed static dispatch).
- `src/main.rs`: minimal static-dispatch binary (`--list` or `<handler>`).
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
- `src/star.rs`: per-case constructors for all ten handlers.
- `tests/extras_tests.rs`: dispatch, formatting, hook, and failure-path tests.

## Covered Cases (10 from `tests/case_extras/rsp_extras.py`)

| Handler Key | Implementation | 8 hist cols | `LINA` file | `sign_Lc` | Extra Hooks |
|---|---|---:|---:|---:|---|
| `star/rsp_BEP` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `star/rsp_BLAP` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `star/rsp_Cepheid` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `star/rsp_Delta_Scuti` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `star/rsp_RR_Lyrae` | `RspPeriodLimitExtras` | no | yes | no | none |
| `star/rsp_Type_II_Cepheid` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `star/rsp_save_and_load_file` | `RspPeriodLimitExtras` | no | yes | no | none |
| `star/rsp_gyre` | `RspGyreExtras` | no | no | no | `other_rsp_linear_analysis` |
| `star/rsp_check_2nd_crossing` | `RspCheck2ndCrossingExtras` | no | no | no | `other_rsp_build_model` |
| `star/twin_studies` | `TwinStudiesExtras` | no | no | no | `extras_finish_step` (`multi_stars_extras.inc` runs in `spyres_star::run_multi_stars_stage`) |

## Trait and Runner Gaps Noted for `#1833`

1. `StarExtras::other_rsp_linear_analysis` does not pass `case_dir` or
   `mesa_dir`. `RspGyreExtras` relies on `set_staged_case_dir` (invoked by
   `spyres_runner::star`, not by `spyres_star::run_do_one_stage`) and
   `MESA_DIR` (or `RspGyreExtras::with_mesa_dir`), failing loudly if
   `set_staged_case_dir` was never called.
2. `StarExtras::other_rsp_build_model` receives `bundle.case_dir`, and relies
   on `set_output_dir` for `work_dir` (again invoked by `spyres_runner::star`,
   not by `spyres_star::run_do_one_stage`).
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
6. `spyres-examples-extras` currently resolves and validates handler names
   only; `spyres-config/1` parsing and stage execution live in `#1828` and
   `#1835`.
7. `RspPeriodLimitExtras::extras_start_step` requires `set_staged_case_dir`
   before writing `x_character_ctrl(10)` and fails with
   `ExtrasDirective::Error` rather than silently skipping the write.

## Checks

```bash
cargo clippy --manifest-path examples/extras/Cargo.toml --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path examples/extras/Cargo.toml --no-deps
cargo test --manifest-path examples/extras/Cargo.toml --profile ci -j 4
python scripts/audit/check_no_crate_case_names.py --check
```
