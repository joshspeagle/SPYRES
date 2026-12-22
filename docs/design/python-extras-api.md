# Public Python Extras API (`v0.2.0`, `#2003`)

- **Status:** Accepted part 1 (`#2003`; `#1827` `ca227656d` and `#1833` `c197de63c` merged on `main`; follow-up wiring listed in Section 6)
- **Decision Date:** 2026-12-19 (project lead decision recorded in `#2003`)
- **Companions:** [Rust Extras Build and Loading Model](rust-extras-loading.md) (`#2002`), [Rust Extras API Reference](../reference/rust-extras-api.md) (`#1833`), [Config Schema v1](config-schema-v1.md) (`#1824`), [Settings & Conflict Contract](settings-contract.md) (`#1810`)
- **Downstream Work:** `spyres run` (`#1828`), `tests/case_extras/` migration onto `spyres.extras`, `hooks.toml` `python_name` population (merged in `#2065` at `6382f1aa4`; `#2056` merged at `8e502eea0`), and `python_name` enforcement in `spyres map check` (`#2004`)

---

## 1. Decision and Rejected Alternative

Today Python extras handlers exist only under `tests/case_extras/` and inside the internal `spyres-py` PyO3 adapters. Users have no public base module under `src/spyres/` (outside `spyres.testing`) to subclass, so the Python stubs emitted by `spyres extras skeleton` (`#1830`) target an API that is neither public nor frozen.

### Adopted Model (`v0.2.0`)

Per the project lead decision recorded on 2026-12-19 in `#2003`:

- **Public module:** `spyres.extras` (lazily exported at top level via `spyres.extras`).
- **One class per suite:** `StarExtras`, `BinaryExtras`, and `AsteroExtras`, with **one method per hook**, mirroring the Rust traits frozen in `#1833`.
- **Read-only field access:** state reads go through `s.get(name)` / `b.get(name)` by MESA field name, matching the `StarFieldView` and `BinaryFieldView` bindings added under `#1832`. Writes stay on explicit, recorded return dictionaries or control-override paths rather than mutating state fields in place.
- **Alternative not taken:** a function registry decorator API was considered and not taken.

Per the `V2-M3` (`#1820`) decision recorded on 2026-12-20, `status` in `benchmarks/migration_map/hooks.toml` tracks Rust engine fidelity to MESA `26.4.1`, while Python exposure is tracked only by `python_name`. Populating `python_name` for every implemented (`ported`, `partial`, or `inert_unless_enabled`) row in `hooks.toml` merged in `#2065` (`6382f1aa4`, after `#2056` at `8e502eea0`), unblocking `#2004` (`spyres map check` enforcement). This initial design PR kept the mapping inside `src/spyres/extras/registry.py` and Section 3 below without modifying `benchmarks/migration_map/hooks.toml`.

---

## 2. Package Layout and Read-Only Field Protocol

The pure-Python package imports no `spyres._rust` symbol, so users and documentation tooling can import `spyres.extras` without a compiled extension:

```text
src/spyres/extras/
  __init__.py   # public exports and __all__
  types.py      # SuiteName, return-value aliases, FieldReadable protocol
  star.py       # StarExtras (70 methods covering 76 hooks.toml rows)
  binary.py     # BinaryExtras (33 methods covering 37 rows + other_wind_msun_yr)
  astero.py     # AsteroExtras (11 methods covering 13 hooks.toml rows)
  registry.py   # HOOK_REGISTRY mapping all 133 implemented hooks.toml rows
  loader.py     # parse_handler_spec, validate_handler, load_handler, exceptions
```

### `FieldReadable` (`s.get(name)` / `b.get(name)`)

`FieldReadable` is a `@runtime_checkable` `typing.Protocol` requiring one method:

- `get(self, name: str) -> object`: looks up a bare or scoped MESA `26.4.1` field name (for example `"teff"` or `"star:log_surface_radius"`), returning an immutable Python scalar, tuple, or read-only `float64` NumPy array in upstream MESA units (CGS unless the field name carries solar units).
- **Failure semantics (`#1832`):** `KeyError` when `name` is absent from the field catalog; `ValueError` when `name` is catalogued but unavailable on the current state snapshot.
- **No implicit mutation:** `FieldReadable` defines no `set(...)` or `__setitem__` method. Hooks that modify controls, parameters, or extra records return explicit mappings (`ControlUpdates`, `StarDirective`, `BinaryAction`, `AdjustMdotResult`, `AfterEvolveResult`) or record payloads (`PhotoRecords`, `list[HistoryColumn]`, `list[ProfileColumn]`), keeping every mutation visible to the runner and provenance log.

---

## 3. Proposed `hooks.toml` to `python_name` Mapping (133 Rows)

`benchmarks/migration_map/hooks.toml` holds `148` rows total: `118` `ported`, `15` `partial`, `0` `inert_unless_enabled`, `8` `unimplemented`, `3` `unused`, `3` `headless_plotting`, and `1` `deferred`. The `133` implemented rows (`ported`, `partial`, `inert_unless_enabled`) partition as follows:

- `StarExtras`: `76` rows mapped to `70` unique methods (`extras_startup` and `star:extras_startup` share one method, and five count+data pairs each merge into one method).
- `BinaryExtras`: `37` rows mapped to `33` unique methods (including the two `star:` aliases for `extra_binary_history_columns` and the `extra_binary_history_header_items` pair), plus the live `other_wind_msun_yr` callback exposed by `PyBinaryExtrasAdapter` without its own `binary:` row in `hooks.toml` (`34` methods total).
- `AsteroExtras`: `13` rows mapped to `11` unique methods (two count+data pairs merge).
- Internal binary-to-star bridge: `7` rows (`star:binary_*`, `star:data_for_binary_history_columns`, `star:how_many_binary_history_columns`) have no user override method.

Every row that already carries a non-empty `python_name` (`56` rows) keeps that exact name in `HOOK_REGISTRY`.

| `mesa_name` | `status` | Target Class | Proposed `python_name` | Current `hooks.toml` `python_name` |
| --- | --- | --- | --- | --- |
| `extras_startup` | `ported` | `StarExtras` | `extras_startup` | `extras_startup` |
| `star:binary_deformation_switch_fraction` | `ported` | internal bridge | (none) | (empty) |
| `star:binary_other_fp_ft` | `ported` | internal bridge | (none) | (empty) |
| `star:binary_other_irot` | `ported` | internal bridge | (none) | (empty) |
| `star:binary_other_torque` | `ported` | internal bridge | (none) | (empty) |
| `star:binary_other_torque_implicit` | `ported` | internal bridge | (none) | (empty) |
| `star:data_for_binary_history_columns` | `ported` | internal bridge | (none) | (empty) |
| `star:data_for_extra_binary_history_columns` | `ported` | `BinaryExtras` | `extra_binary_history_columns` | `extra_binary_history_columns` |
| `star:data_for_extra_history_columns` | `ported` | `StarExtras` | `extra_history_columns` | `extra_history_columns` |
| `star:data_for_extra_history_header_items` | `ported` | `StarExtras` | `extra_history_header_items` | `extra_history_header_items` |
| `star:data_for_extra_profile_columns` | `ported` | `StarExtras` | `extra_profile_columns` | `extra_profile_columns` |
| `star:data_for_extra_profile_header_items` | `ported` | `StarExtras` | `extra_profile_header_items` | `extra_profile_header_items` |
| `star:extras_after_evolve` | `ported` | `StarExtras` | `extras_after_evolve` | `extras_after_evolve` |
| `star:extras_check_model` | `ported` | `StarExtras` | `extras_check_model` | `extras_check_model` |
| `star:extras_controls` | `ported` | `StarExtras` | `extras_controls` | `extras_controls` |
| `star:extras_finish_step` | `ported` | `StarExtras` | `extras_finish_step` | `extras_finish_step` |
| `star:extras_start_step` | `ported` | `StarExtras` | `extras_start_step` | `extras_start_step` |
| `star:extras_startup` | `ported` | `StarExtras` | `extras_startup` | `extras_startup` |
| `star:finish_relax_step` | `ported` | `StarExtras` | `finish_relax_step` | (empty) |
| `star:finished_relax` | `ported` | `StarExtras` | `finished_relax` | (empty) |
| `star:how_many_binary_history_columns` | `ported` | internal bridge | (none) | (empty) |
| `star:how_many_extra_binary_history_columns` | `ported` | `BinaryExtras` | `extra_binary_history_columns` | `extra_binary_history_columns` |
| `star:how_many_extra_history_columns` | `ported` | `StarExtras` | `extra_history_columns` | `extra_history_columns` |
| `star:how_many_extra_history_header_items` | `ported` | `StarExtras` | `extra_history_header_items` | `extra_history_header_items` |
| `star:how_many_extra_profile_columns` | `ported` | `StarExtras` | `extra_profile_columns` | `extra_profile_columns` |
| `star:how_many_extra_profile_header_items` | `ported` | `StarExtras` | `extra_profile_header_items` | `extra_profile_header_items` |
| `star:how_many_other_mesh_fcns` | `ported` | `StarExtras` | `other_mesh_functions` | `other_mesh_functions` |
| `star:other_accreting_state` | `ported` | `StarExtras` | `other_accreting_state` | (empty) |
| `star:other_adjust_mdot` | `ported` | `StarExtras` | `other_adjust_mdot` | `other_adjust_mdot` |
| `star:other_adjust_mlt_gradT_fraction` | `ported` | `StarExtras` | `other_adjust_mlt_gradt_fraction` | `other_adjust_mlt_gradt_fraction` |
| `star:other_after_set_mixing_info` | `ported` | `StarExtras` | `other_after_set_mixing_info` | (empty) |
| `star:other_after_solver_setmatrix` | `ported` | `StarExtras` | `other_after_solver_setmatrix` | (empty) |
| `star:other_after_struct_burn_mix` | `ported` | `StarExtras` | `other_after_struct_burn_mix` | (empty) |
| `star:other_alpha_mlt` | `ported` | `StarExtras` | `other_alpha_mlt` | `other_alpha_mlt` |
| `star:other_am_mixing` | `partial` | `StarExtras` | `other_am_mixing` | (empty) |
| `star:other_before_struct_burn_mix` | `ported` | `StarExtras` | `other_before_struct_burn_mix` | `other_before_struct_burn_mix` |
| `star:other_brunt` | `ported` | `StarExtras` | `other_brunt` | (empty) |
| `star:other_brunt_smoothing` | `ported` | `StarExtras` | `other_brunt_smoothing` | (empty) |
| `star:other_build_initial_model` | `ported` | `StarExtras` | `other_build_initial_model` | `other_build_initial_model` |
| `star:other_cgrav` | `ported` | `StarExtras` | `other_cgrav` | `other_cgrav` |
| `star:other_close_gaps` | `ported` | `StarExtras` | `other_close_gaps` | (empty) |
| `star:other_compton_opacity` | `partial` | `StarExtras` | `other_compton_opacity` | (empty) |
| `star:other_D_mix` | `ported` | `StarExtras` | `other_d_mix` | (empty) |
| `star:other_edit_pulse_data` | `partial` | `StarExtras` | `other_edit_pulse_data` | (empty) |
| `star:other_elect_cond_opacity` | `partial` | `StarExtras` | `other_elect_cond_opacity` | (empty) |
| `star:other_energy` | `ported` | `StarExtras` | `other_energy` | `other_energy` |
| `star:other_energy_implicit` | `ported` | `StarExtras` | `other_energy_implicit` | (empty) |
| `star:other_eos_component` | `partial` | `StarExtras` | `other_eos_component` | (empty) |
| `star:other_eos_frac` | `partial` | `StarExtras` | `other_eos_frac` | (empty) |
| `star:other_eos_results` | `partial` | `StarExtras` | `other_eos_results` | (empty) |
| `star:other_eval_fp_ft` | `partial` | `StarExtras` | `other_eval_fp_ft` | (empty) |
| `star:other_eval_i_rot` | `partial` | `StarExtras` | `other_eval_i_rot` | (empty) |
| `star:other_export_pulse_data` | `partial` | `StarExtras` | `other_export_pulse_data` | (empty) |
| `star:other_get_pulse_data` | `partial` | `StarExtras` | `other_get_pulse_data` | (empty) |
| `star:other_gradr_factor` | `ported` | `StarExtras` | `other_gradr_factor` | (empty) |
| `star:other_j_for_adjust_J_lost` | `ported` | `StarExtras` | `other_j_for_adjust_j_lost` | (empty) |
| `star:other_kap_get` | `ported` | `StarExtras` | `other_kap_get` | `other_kap_get` |
| `star:other_mesh_delta_coeff_factor` | `ported` | `StarExtras` | `other_mesh_delta_coeff_factor` | `other_mesh_delta_coeff_factor` |
| `star:other_mesh_fcn_data` | `ported` | `StarExtras` | `other_mesh_functions` | `other_mesh_functions` |
| `star:other_mlt_results` | `ported` | `StarExtras` | `other_mlt_results` | (empty) |
| `star:other_momentum` | `ported` | `StarExtras` | `other_momentum` | (empty) |
| `star:other_momentum_implicit` | `ported` | `StarExtras` | `other_momentum_implicit` | (empty) |
| `star:other_neu` | `ported` | `StarExtras` | `other_neu` | (empty) |
| `star:other_new_generation` | `ported` | `StarExtras` | `other_new_generation` | (empty) |
| `star:other_opacity_factor` | `ported` | `StarExtras` | `other_opacity_factor` | `other_opacity_factor` |
| `star:other_overshooting_scheme` | `ported` | `StarExtras` | `other_overshooting_scheme` | `other_overshooting_scheme` |
| `star:other_photo_read` | `ported` | `StarExtras` | `other_photo_read` | `other_photo_read` |
| `star:other_photo_write` | `ported` | `StarExtras` | `other_photo_write` | `other_photo_write` |
| `star:other_pressure` | `ported` | `StarExtras` | `other_pressure` | (empty) |
| `star:other_radiative_opacity` | `partial` | `StarExtras` | `other_radiative_opacity` | (empty) |
| `star:other_rate_get` | `ported` | `StarExtras` | `other_rate_get` | `other_rate_get` |
| `star:other_remove_surface` | `ported` | `StarExtras` | `other_remove_surface` | (empty) |
| `star:other_rsp_build_model` | `ported` | `StarExtras` | `other_rsp_build_model` | `other_rsp_build_model` |
| `star:other_rsp_linear_analysis` | `ported` | `StarExtras` | `other_rsp_linear_analysis` | `other_rsp_linear_analysis` |
| `star:other_screening` | `ported` | `StarExtras` | `other_screening` | `other_screening` |
| `star:other_set_current_to_old` | `ported` | `StarExtras` | `other_set_current_to_old` | (empty) |
| `star:other_solver_monitor` | `ported` | `StarExtras` | `other_solver_monitor` | (empty) |
| `star:other_split_burn` | `ported` | `StarExtras` | `other_split_burn` | (empty) |
| `star:other_surface_PT` | `ported` | `StarExtras` | `other_surface_pt` | `other_surface_pt` |
| `star:other_timestep_limit` | `ported` | `StarExtras` | `other_timestep_limit` | `other_timestep_limit` |
| `star:other_torque` | `ported` | `StarExtras` | `other_torque` | `other_torque` |
| `star:other_torque_implicit` | `ported` | `StarExtras` | `other_torque_implicit` | (empty) |
| `star:other_wind` | `ported` | `StarExtras` | `other_wind` | `other_wind` |
| `star:set_op_mono_factors` | `ported` | `StarExtras` | `set_op_mono_factors` | `set_op_mono_factors` |
| `star:set_rate_factors` | `ported` | `StarExtras` | `set_rate_factors` | `set_rate_factors` |
| `binary:data_for_extra_binary_history_columns` | `ported` | `BinaryExtras` | `extra_binary_history_columns` | `extra_binary_history_columns` |
| `binary:data_for_extra_binary_history_header_items` | `ported` | `BinaryExtras` | `extra_binary_history_header_items` | (empty) |
| `binary:extras_binary_after_evolve` | `ported` | `BinaryExtras` | `extras_binary_after_evolve` | `extras_binary_after_evolve` |
| `binary:extras_binary_check_model` | `ported` | `BinaryExtras` | `check_model` | `check_model` |
| `binary:extras_binary_controls` | `ported` | `BinaryExtras` | `extras_binary_controls` | (empty) |
| `binary:extras_binary_finish_step` | `ported` | `BinaryExtras` | `finish_step` | `finish_step` |
| `binary:extras_binary_start_step` | `ported` | `BinaryExtras` | `extras_binary_start_step` | `extras_binary_start_step` |
| `binary:extras_binary_startup` | `ported` | `BinaryExtras` | `extras_binary_startup` | `extras_binary_startup` |
| `binary:how_many_extra_binary_history_columns` | `ported` | `BinaryExtras` | `extra_binary_history_columns` | `extra_binary_history_columns` |
| `binary:how_many_extra_binary_history_header_items` | `ported` | `BinaryExtras` | `extra_binary_history_header_items` | (empty) |
| `binary:other_accreted_material_j` | `ported` | `BinaryExtras` | `other_accreted_material_j` | (empty) |
| `binary:other_adjust_mdots` | `ported` | `BinaryExtras` | `other_adjust_mdots` | (empty) |
| `binary:other_binary_photo_read` | `ported` | `BinaryExtras` | `other_binary_photo_read` | (empty) |
| `binary:other_binary_photo_write` | `ported` | `BinaryExtras` | `other_binary_photo_write` | (empty) |
| `binary:other_binary_wind_transfer` | `ported` | `BinaryExtras` | `other_binary_wind_transfer` | (empty) |
| `binary:other_CE_binary_evolve_step` | `ported` | `BinaryExtras` | `other_ce_binary_evolve_step` | (empty) |
| `binary:other_CE_binary_finish_step` | `ported` | `BinaryExtras` | `other_ce_binary_finish_step` | (empty) |
| `binary:other_CE_init` | `ported` | `BinaryExtras` | `other_ce_init` | (empty) |
| `binary:other_CE_rlo_mdot` | `ported` | `BinaryExtras` | `other_ce_rlo_mdot` | (empty) |
| `binary:other_check_implicit_rlo` | `ported` | `BinaryExtras` | `other_check_implicit_rlo` | (empty) |
| `binary:other_edot_enhance` | `ported` | `BinaryExtras` | `other_edot_enhance` | (empty) |
| `binary:other_edot_tidal` | `ported` | `BinaryExtras` | `other_edot_tidal` | (empty) |
| `binary:other_extra_edot` | `ported` | `BinaryExtras` | `other_extra_edot` | (empty) |
| `binary:other_extra_jdot` | `ported` | `BinaryExtras` | `other_extra_jdot` | (empty) |
| `binary:other_implicit_function_to_solve` | `ported` | `BinaryExtras` | `other_implicit_function_to_solve` | (empty) |
| `binary:other_jdot_gr` | `ported` | `BinaryExtras` | `other_jdot_gr` | (empty) |
| `binary:other_jdot_ls` | `ported` | `BinaryExtras` | `other_jdot_ls` | (empty) |
| `binary:other_jdot_mb` | `ported` | `BinaryExtras` | `other_jdot_mb` | (empty) |
| `binary:other_jdot_missing_wind` | `ported` | `BinaryExtras` | `other_jdot_missing_wind` | (empty) |
| `binary:other_jdot_ml` | `ported` | `BinaryExtras` | `other_jdot_ml` | (empty) |
| `binary:other_mdot_edd` | `ported` | `BinaryExtras` | `other_mdot_edd` | (empty) |
| `binary:other_rlo_mdot` | `ported` | `BinaryExtras` | `other_rlo_mdot` | (empty) |
| `binary:other_sync_spin_to_orbit` | `partial` | `BinaryExtras` | `other_sync_spin_to_orbit` | (empty) |
| `binary:other_tidal_deformation_switch_function` | `ported` | `BinaryExtras` | `other_tidal_deformation_switch_function` | (empty) |
| `binary:other_tsync` | `partial` | `BinaryExtras` | `other_tsync` | (empty) |
| `astero:data_for_extra_history_columns` | `ported` | `AsteroExtras` | `extra_history_columns` | `extra_history_columns` |
| `astero:data_for_extra_profile_columns` | `ported` | `AsteroExtras` | `extra_profile_columns` | (empty) |
| `astero:extras_after_evolve` | `ported` | `AsteroExtras` | `extras_after_evolve` | `extras_after_evolve` |
| `astero:extras_check_model` | `ported` | `AsteroExtras` | `extras_check_model` | (empty) |
| `astero:extras_controls` | `ported` | `AsteroExtras` | `extras_controls` | `extras_controls` |
| `astero:extras_finish_step` | `ported` | `AsteroExtras` | `extras_finish_step` | (empty) |
| `astero:extras_startup` | `ported` | `AsteroExtras` | `extras_startup` | `extras_startup` |
| `astero:how_many_extra_history_columns` | `ported` | `AsteroExtras` | `extra_history_columns` | `extra_history_columns` |
| `astero:how_many_extra_profile_columns` | `ported` | `AsteroExtras` | `extra_profile_columns` | (empty) |
| `astero:other_adipls_mode_info` | `partial` | `AsteroExtras` | `other_adipls_mode_info` | (empty) |
| `astero:other_after_get_chi2` | `ported` | `AsteroExtras` | `other_after_get_chi2` | (empty) |
| `astero:set_constraint_value` | `ported` | `AsteroExtras` | `set_constraint_value` | `set_constraint_value` |
| `astero:set_param` | `ported` | `AsteroExtras` | `set_param` | `set_param` |

### Non-Implemented Rows (15 Rows, Excluded from `spyres.extras`)

- `unimplemented` (8): `star:other_astero_freq_corr`, `star:other_diffusion`, `star:other_diffusion_coefficients`, `star:other_diffusion_factor`, `star:other_eps_grav`, `star:other_kap_get_op_mono`, `star:other_net_derivs`, `star:other_net_get`.
- `unused` (3): `star:other_get_pulsation_info`, `star:other_write_pulsation_info`, `binary:other_e2`.
- `headless_plotting` (3): `star:other_pgstar_plots_info`, `star:other_set_pgstar_controls`, `binary:other_pgbinary_plots_info`.
- `deferred` (1): `star:binary_get_roche_potential`.

---

## 4. Handler Loading Contract (`handler = "pkg.mod:factory"`)

`spyres.extras.loader.load_handler(spec, *, expected_suite=None, search_paths=None, require_astero_callbacks=True)` validates Python handlers before step 1 without falling back to default hooks:

1. **Spec parsing (`parse_handler_spec`):** requires a non-empty `str` without surrounding whitespace, containing exactly one `:`, with valid dotted Python identifiers on both sides.
2. **Module import:** temporarily prepends `search_paths` to `sys.path` inside a `finally`-restored context manager and calls `importlib.import_module(module_name)`.
3. **Factory lookup and call:** walks dotted attributes on the module, confirms the target is callable, and invokes `factory()`.
4. **Suite and signature validation (`validate_handler`):**
   - confirms the returned object is an instance of `StarExtras`, `BinaryExtras`, or `AsteroExtras`;
   - rejects mismatches against `expected_suite`;
   - inspects every public hook overridden on the subclass or instance dict via `inspect.signature(...).bind(...)`, allowing renamed positional parameters and extra optional defaulted parameters while rejecting non-callables, wrong arity, extra required parameters, and keyword-only mismatches;
   - when `suite == "astero"` and `require_astero_callbacks=True`, requires `set_param` and `set_constraint_value` to be overridden.

### Exception Hierarchy

| Exception | Base Classes | Raised When |
| --- | --- | --- |
| `ExtrasError` | `Exception` | Base class for every loader or validation failure |
| `ExtrasSpecError` | `ExtrasError`, `ValueError` | Malformed `pkg.mod:factory` spec or unknown `expected_suite` |
| `ExtrasImportError` | `ExtrasError`, `ImportError` | Target module or a transitive dependency cannot be imported |
| `ExtrasFactoryError` | `ExtrasError`, `AttributeError` | Missing factory attribute, non-callable factory, exception raised by factory, or non-handler return object |
| `ExtrasSuiteMismatchError` | `ExtrasError`, `TypeError` | Returned handler subclasses a different suite base class than `expected_suite` |
| `ExtrasSignatureError` | `ExtrasError`, `TypeError` | Overridden hook is non-callable, fails `inspect.signature.bind`, or omits required `AsteroExtras` callbacks |

---

## 5. Settled Decisions and Adapter Reconciliation (`#1833` Merged)

`#1827` (`ca227656d`, `spyres-config/1` intake) and `#1833` (`c197de63c`, frozen `StarExtras`, `BinaryExtras`, and `AsteroCaseHooks` / `AsteroExtras` traits in [Rust Extras API Reference](../reference/rust-extras-api.md)) are merged on `main`.

### Settled Post-`#1833` Decisions

- **`require_astero_callbacks: bool = True` default in `load_handler`:** matches `PyAsteroCaseHooksAdapter::new`, rejecting `AsteroExtras` subclasses that omit `set_param` or `set_constraint_value` unless a caller explicitly passes `require_astero_callbacks=False` to inspect partial handlers.
- **Short binary lifecycle names `check_model` and `finish_step`:** kept on `BinaryExtras` to match both `PyBinaryExtrasAdapter` (`binary_extras_adapter_py.rs:82-83`) and existing `benchmarks/migration_map/hooks.toml` entries, while `extras_binary_startup`, `extras_binary_start_step`, and `extras_binary_after_evolve` keep the `extras_binary_` prefix.

### Adapter Reconciliation Items for Follow-Up

Cross-checking `crates/spyres-py` against `src/spyres/migrate/extras_skeleton.py` surfaced the remaining divergences to reconcile in the `#2003` follow-up PRs (none require changes to `crates/` in part 1):

1. **`other_build_initial_model`:** `PyStarExtrasAdapter` calls `(py_ctx,)` with one `PyRspBuildContext` object (`extras_adapter_trait_py.rs:516-519`), matching `StarExtras.other_build_initial_model`; `extras_skeleton.py` still documents `(model, bundle)`.
2. **`other_rsp_build_model`:** `PyStarExtrasAdapter` calls `(py_ctx,)` with one `PyRspBuildContext` object, matching `StarExtras.other_rsp_build_model`; `extras_skeleton.py` still documents `(model, bundle)`.
3. **`other_rsp_linear_analysis`:** `PyStarExtrasAdapter` calls `(snap, gyre_str, case_dir, log_dir_opt)` (4 arguments), matching `StarExtras.other_rsp_linear_analysis`; `extras_skeleton.py` still documents `(model, chem, log_dir)` (3 arguments).
4. **`other_wind_msun_yr`:** `PyBinaryExtrasAdapter` calls `(snap, star_idx, ignore_rlof_flag, l1, m1, r1, t1)` (`binary_extras_adapter_py.rs:293-296`), matching `BinaryExtras.other_wind_msun_yr`; this live callback has no dedicated `binary:` row in `hooks.toml`.
5. **`PyAsteroCaseHooksAdapter` signatures:** live adapter calls `extras_controls(snap)`, `set_param(snap, name, val)`, `set_constraint_value(snap, name)`, and `extras_after_evolve(snap)` (matching `AsteroExtras`, and also checks optional `set_rate_factors`, `astero_case_hooks_py.rs:51`); `extras_skeleton.py` still emits `(bundle, ctrl)` / `(model, ctrl, name)` shapes.
6. **Side-channel handler attributes:** live adapters inspect `extra_iwork`, `extra_work`, `extra_star_history_columns`, `binary_xtra` / `set_binary_xtra`, `wants_star_model`, `supports_photo_xtra`, and `other_torque_calls_star_surface_omega_crit` (`extras_adapter_setup_py.rs:199-230`, `binary_extras_adapter_py.rs:68-87`). Follow-up work will decide whether to expose these on the base classes or keep them internal to the harness.
7. **Internal bridge rows in `#2004` (closed in `#2065`, `6382f1aa4`):** `HOOK_REGISTRY` marks the 7 internal binary-to-star bridge rows as `("internal", "")`, and `test_hooks_toml_python_name_matches_hook_registry` enforces that mapping against `benchmarks/migration_map/hooks.toml`.

---

## 6. Remaining `#2003` Follow-Up Scope

With `#1827` (`ca227656d`) and `#1833` (`c197de63c`) merged on `main`, finishing `#2003` requires four follow-up steps outside this T0 PR:

1. **Wire `spyres run` (`#1828`):** call `spyres.extras.load_handler` when `[extras] language = "python"`, failing loudly on any `ExtrasError` before step 1.
2. **Migrate `tests/case_extras/`:** subclass `StarExtras`, `BinaryExtras`, or `AsteroExtras` across all `106` handlers with unchanged behavior (and align `src/spyres/migrate/extras_skeleton.py` with Section 5), then run the T1 gate plus one full strict campaign against the committed baseline.
3. **Populate `hooks.toml` (merged in `#2065` at `6382f1aa4`; `#2056` merged at `8e502eea0`):** wrote the finalized `python_name` values into `benchmarks/migration_map/hooks.toml`, unblocking `#2004` enforcement.
4. **Add CI negative control:** assert in the harness/CI gate that a deliberately broken Python handler fails before step 1 rather than silently falling back.
