# Rust Extras API Reference (`v0.2.0`, `#1833`)

This page documents the frozen crate-root Rust extras API for external user
Cargo crates ([Rust Extras Build and Loading Model](../design/rust-extras-loading.md)). All four crates enforce
`#![forbid(unsafe_code)]`, and downstream crates can import the traits,
handles, config loaders, field accessors, and runners directly from crate
roots without depending on internal module paths.

## 1. Suite Hook Traits

| Crate | Trait | Default Implementation | Key Required Methods |
| :--- | :--- | :--- | :--- |
| `spyres-star` | `StarExtras` | `DefaultStarExtras` | None (all methods default to upstream null hooks) |
| `spyres-binary` | `BinaryExtras` | `DefaultBinaryExtras` | None (all methods default to upstream null hooks) |
| `spyres-astero` | `AsteroCaseHooks` (aliased as `AsteroExtras`) | None | `set_param`, `set_constraint_value` |

### Control Directives and Outcomes

- `spyres_star::ExtrasDirective`: `KeepGoing`, `Redo`, `Retry`,
  `Terminate(String)`, `TerminateBlank`, `Error(String)`.
- `spyres_star::RspBuildOutcome`: `Built`, `Terminate(String)`.
- `spyres_star::StarError`: shared error enum returned across `star`, `binary`,
  `astero`, and `runner`.
- `spyres_binary::BinaryExtrasAction`: `KeepGoing`, `Redo`, `Retry`,
  `Terminate(String)`, `Error(String)`.

### Signature Notes

- `StarExtras::other_wind` takes `&self`, whereas
  `BinaryExtras::other_wind_msun_yr` takes `&mut self`.
- `BinaryExtras::other_binary_photo_write` takes `&self`, whereas
  `other_binary_photo_read` takes `&mut self`.
- `AsteroExtras` is a crate-root type alias for `AsteroCaseHooks`; both names
  refer to the exact same trait.
- All companion handle and callback trait types returned by
  `StarExtras::*_handle()` and `BinaryExtras::ce_other_hooks()` are re-exported
  at their respective crate roots.

## 2. Crate-Root Entry Points

### `spyres_star`

- **Traits and directives:** `StarExtras`, `DefaultStarExtras`,
  `ExtrasDirective`, `RspBuildOutcome`, `StarError`.
- **Handle types and callback traits:** `OtherAccretingStateHandle`,
  `OtherAccretingStateHook`, `OtherAdjustMltGradtFractionHandle`,
  `OtherAdjustMltGradtFractionHook`, `OtherAfterSolverSetmatrix`,
  `OtherAfterSolverSetmatrixHandle`, `OtherAfterStructBurnMix`,
  `OtherAfterStructBurnMixHandle`, `OtherBeforeStructBurnMix`,
  `OtherBeforeStructBurnMixHandle`, `OtherCloseGapsHandle`,
  `OtherCloseGapsHook`, `OtherEvalFpFtHandle`, `OtherEvalFpFtHook`,
  `OtherEvalIRotHandle`, `OtherEvalIRotHook`, `OtherJForAdjustJLost`,
  `OtherJForAdjustJLostHandle`, `OtherKapGetHandle`, `OtherKapGetHook`,
  `OtherMltResultsHandle`, `OtherMltResultsHook`, `OtherNeuHandle`,
  `OtherNeuHook`, `OtherOvershootingSchemeHandle`,
  `OtherOvershootingSchemeHook`, `OtherRateGetHandle`, `OtherScreeningHandle`,
  `OtherSolverMonitor`, `OtherSolverMonitorHandle`, `OtherSplitBurn`,
  `OtherSplitBurnHandle`, `OtherSurfacePtHandle`, `OtherSurfacePtHook`,
  `SetOpMonoFactorsHandle`, `SetOpMonoFactorsHook`, `StarModelHook`,
  `StarModelHookHandle`, `BinaryOtherTorqueHandle`, `BinaryOtherTorqueHook`,
  `TidalDeformationHandle`, `TidalDeformationHook`, `TidalShellDeformation`.
- **Options and config loading:** `StarLogsOptions`, `InlistLoadOptions`,
  `ConfigLoadOptions`, `ConfigV1`, `ConfigV1Error`, `StarConfigBundle`,
  `StarConfigStage`, `MultiStarConfigBundle`, `load_star_config`.
- **Stage runners:** `run_do_one_stage`, `run_do_one_stage_from_config_stage`,
  `run_multi_stars_stage`, `run_multi_stars_stage_from_config`.

### `spyres_binary`

- **Traits and actions:** `BinaryExtras`, `BinaryExtrasAction`,
  `DefaultBinaryExtras`, `BinaryCeOtherHooks`.
- **Options and config loading:** `BinaryLogsOptions`, `BinaryConfigBundle`,
  `load_binary_config`.
- **Runners:** `run_binary_case`,
  `run_binary_case_from_config_with_logs_and_record`.

### `spyres_astero`

- **Traits and controls:** `AsteroCaseHooks`, `AsteroExtras` (alias of
  `AsteroCaseHooks`), `AsteroSearchControls`.
- **Config loading:** `AsteroConfigBundle`, `load_astero_config`.
- **Runners:** `run_star_astero_with_case_hooks`,
  `run_star_astero_from_bundle_with_case_hooks`.

### `spyres_runner`

Layer-4 staging, environment resolution, and `spyres-run-record/1` runners:

- **Config-driven runners:** `run_star_config_with_run_record`,
  `run_binary_config_with_run_record`, `run_astero_config_with_run_record`.
- **Test-suite runners:** `run_test_suite_case_with_extras`,
  `run_test_suite_case_with_logs`, `run_test_suite_case_with_options`,
  `run_test_suite_case_with_run_record`,
  `run_binary_test_suite_case_with_extras`,
  `run_binary_test_suite_case_with_logs`,
  `run_binary_test_suite_case_with_options`,
  `run_binary_test_suite_case_with_run_record`,
  `run_astero_test_suite_case_with_case_hooks`,
  `run_astero_test_suite_case_with_logs`,
  `run_astero_test_suite_case_with_options`,
  `run_astero_test_suite_case_with_run_record`.

## 3. Read-Only Field Accessors (`#1832`)

Both `StarModel` and `BinarySystem` expose case-insensitive read-only field
lookups keyed by MESA `26.4.1` names (with or without `"star:"` / `"binary:"`
prefixes):

| Crate | Method / Function | Types and Catalog Constants |
| :--- | :--- | :--- |
| `spyres-star` | `StarModel::get_field(&self, name)`, `star_get_field`, `star_field_catalog`, `normalize_mesa_field_name` | `StarFieldValue`, `FieldDescriptor`, `FieldLookupError`, `STAR_FIELD_CATALOG` (1,079 rows) |
| `spyres-binary` | `BinarySystem::get_field(&self, name)`, `binary_get_field`, `binary_field_catalog` | `StarFieldValue`, `FieldDescriptor`, `FieldLookupError`, `BINARY_FIELD_CATALOG` (169 rows) |

Post-load control updates flow through audited methods on `StarModel` (for
example `override_control`, `apply_extras_control_write`,
`apply_extras_controls_diff`) rather than mutable field access, recording
`CFG-RTW-002` entries in `run_record.json`.

## 4. Standalone `examples/extras/` Workspace

`examples/extras/` is a standalone Cargo workspace (`spyres-examples-extras`,
`publish = false`, `unsafe_code = "forbid"`) outside the root `Cargo.toml`
members list. It demonstrates:

- explicit static dispatch across `StarExtras`, `BinaryExtras`, and
  `AsteroExtras`, failing closed on unknown handlers, `language = "python"`,
  or `status = "unported_fortran_stub"`;
- `examples_extras::TTauGradrExtras` (`star/test_suite/T_tau_gradr`), updating
  `controls.atm_t_tau_relation` through `StarModel::apply_extras_controls_diff`
  and emitting the `T_check` profile column;
- an integration test checking `LOGS/history.data` byte-for-byte against the
  stored MESA `26.4.1` reference run on every line outside the five
  toolchain-provenance strings on header line 3 (`compiler`, `build`,
  `MESA_SDK_version`, `math_backend`, `date`).

```bash
cargo clippy --manifest-path examples/extras/Cargo.toml --all-targets --profile ci -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path examples/extras/Cargo.toml --no-deps
cargo test --manifest-path examples/extras/Cargo.toml --profile ci
```
