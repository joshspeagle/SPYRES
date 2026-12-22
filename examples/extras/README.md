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
- `src/star_relax_hydro.rs`: Safe Rust ports of
  `star/relax_composition_j_entropy`, `star/accreted_material_j`,
  `star/make_sdb`, `star/conserve_angular_momentum`, and `star/hse_riemann`
  from `tests/case_extras/star_relax_hydro.py`.
- `src/star_winds_hooks.rs`: Safe Rust ports of `star/other_physics_hooks`
  (including `other_winds`, double-exponential overshooting,
  `other_timestep_limit`, `xtrans_mesh_factor`, and `other_kap_get` /
  `other_screening` / `other_rate_get` handles) and `star/magnetic_braking`
  from `tests/case_extras/star_winds_hooks.py`.
- `src/star_extras_cases.rs`: Safe Rust port of `star/check_redo` from
  `tests/case_extras/star_extras.py`.
- `src/star.rs`: per-case constructors for the linked `star/*` handlers
  ported from `tests/case_extras/rsp_extras.py`, `star_relax_hydro.py`,
  `star_winds_hooks.py`, and `star_extras.py`.
- `src/main.rs`: Minimal CLI binary (`spyres-examples-extras`) listing linked
  handlers and running dispatched star cases.
- `tests/t_tau_gradr_oracle.rs`: Integration check comparing `T_tau_gradr`
  `LOGS/history.data` byte-for-byte against stored MESA `26.4.1` output on every
  line outside the five toolchain-provenance strings on header line 3
  (`compiler`, `build`, `MESA_SDK_version`, `math_backend`, `date`).
- `tests/extras_tests.rs`: Dispatch, formatting, hook, and failure-path tests
  for `LINKED_STAR_HANDLERS` and the ten RSP and multi-star handlers.
- `tests/star_relax_winds_tests.rs`: Behavior and failure-path tests for the
  eight relaxation, angular-momentum, sdB, Riemann-shock, wind/hook, magnetic
  braking, and redo handlers.

## Linked `StarExtras` Handlers (20)

| Handler Key | Implementation | 8 hist cols | `LINA` file | `sign_Lc` | Extra Hooks |
|---|---|---:|---:|---:|---|
| `examples_extras::TTauGradrExtras` | `TTauGradrExtras` | no | no | no | `extras_controls`, `extras_finish_step`, `apply_extras_controls_diff` |
| `examples_extras::star::T_tau_gradr` | `TTauGradrExtras` (alias) | no | no | no | `extras_controls`, `extras_finish_step`, `apply_extras_controls_diff` |
| `examples_extras::star::accreted_material_j` | `AccretedMaterialJStarExtras` | no | no | no | `extras_controls`, `other_adjust_mdot`, `extras_check_model`, `apply_extras_controls_diff` |
| `examples_extras::star::check_redo` | `CheckRedoStarExtras` | no | no | no | `extras_startup`, `extras_check_model`, `extras_finish_step` |
| `examples_extras::star::conserve_angular_momentum` | `ConserveAngularMomentumStarExtras` | no | no | no | `extras_controls`, `extras_check_model`, `extras_after_evolve` |
| `examples_extras::star::hse_riemann` | `HseRiemannStarExtras` | no | no | no | `extras_finish_step`, `extras_after_evolve` (`compute_pmax_history_columns`) |
| `examples_extras::star::magnetic_braking` | `MagneticBrakingStarExtras` | no | no | no | `extras_controls`, `apply_other_torque`, `other_timestep_limit`, `extra_profile_columns`, `extras_after_evolve` |
| `examples_extras::star::make_sdb` | `MakeSdbStarExtras` | no | no | no | `extras_startup`, `extras_check_model`, `apply_extras_controls_diff` |
| `examples_extras::star::other_physics_hooks` | `OtherPhysicsHooksStarExtras` | no | no | no | `extras_controls`, `other_kap_get`, `other_screening`, `other_rate_get`, `other_overshooting_scheme`, `other_mesh_delta_coeff_factor`, `other_timestep_limit`, `other_wind`, `apply_extras_controls_diff` |
| `examples_extras::star::relax_composition_j_entropy` | `RelaxCompositionJEntropyStarExtras` | no | no | no | `extras_controls`, `extras_check_model`, `extras_finish_step`, `apply_extras_controls_diff` |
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
7. `RelaxCompositionJEntropyStarExtras` requires `set_staged_case_dir` to load
   `initial_mass.dat` / `target_vals.dat` in part 2 (`extras_controls`) and to
   write the five relaxation `.dat` files in part 1 (`extras_finish_step`);
   it fails loudly if `set_staged_case_dir` was never called.
8. `OtherPhysicsHooksStarExtras` requires `set_staged_case_dir` before
   `extras_controls` to read the four sub-inlists (`inlist_other_winds`,
   `inlist_overshoot_dbl_exp`, `inlist_other_timestep_limit`,
   `inlist_xtrans_mesh_factor`). `other_wind` fails loudly if
   `inlist_other_winds` was never loaded.
9. `ExtrasDirective::Terminate` carries only a reason string, so
   `AccretedMaterialJStarExtras` cannot separately encode the upstream
   `termination_code` slot (`t_xa_central_lower_limit` vs
   `t_extras_check_model`).
10. `MagneticBrakingStarExtras` overrides `StarExtras::apply_other_torque`
    instead of `other_torque` so it can call
    `spyres_star::io::report::star_surface_omega_crit` and cache `j_tot` and
    `t_spindown` for `other_timestep_limit`.
11. `OtherPhysicsHooksStarExtras` uses `spyres-rates` directly inside
    `examples/extras/Cargo.toml` to implement `OtherScreening` and
    `OtherRateGet` without modifying `crates/`.

## Commands

```bash
rustfmt --edition 2021 --config-path rustfmt.toml --check examples/extras/src/*.rs examples/extras/tests/*.rs
cargo clippy --manifest-path examples/extras/Cargo.toml --all-targets --profile ci -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path examples/extras/Cargo.toml --no-deps
cargo test --manifest-path examples/extras/Cargo.toml --profile ci
```

See `docs/reference/rust-extras-api.md` for the frozen crate-root API surface.
