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
- `src/star_atm_pulse.rs`: Safe Rust ports of the eight remaining
  `tests/case_extras/star_atm_pulse.py` handlers (`GyreInMesaStarExtras` shared
  by six `gyre_in_mesa_*` cases, `CheckPulseAtmStarExtras`, and
  `MsOpMonoStarExtras`), reusing `eval_t_tau_q`, `cycle_atm_t_tau_relation`,
  `fortran_e`, `spyres_star::export_fgong`, and `spyres_gyre::mesa::GyreMesa`.
- `src/star_agb_hb.rs`: Safe Rust ports of the four
  `tests/case_extras/star_agb_hb.py` handlers (`C13PocketStarExtras`,
  `Hb2MStarExtras`, `LowZStarExtras`, `RCrBStarExtras`) and shared
  little-endian photo-record helpers.
- `src/star_burn_flame.rs`: Safe Rust ports of the six
  `tests/case_extras/star_burn_flame.py` handlers (`CepheidBlueLoopStarExtras`,
  `CburnInwardStarExtras`, `ConductiveFlameStarExtras`, `CarbonKhStarExtras`,
  `PisnStarExtras`, `AdjustNetStarExtras`).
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
- `src/star_core_collapse.rs`: `CoreCollapseFeInfallExtras`,
  `SplitBurnBigNetExtras`, `MakePreCcsn13bvnExtras`, and
  `compute_alpha_mlt_vector` ported from
  `tests/case_extras/star_core_collapse.py`.
- `src/star_ccsn_iip.rs`: `CcsnIIpExtras`, `StellaParams`,
  `read_inlist_stella_into`, `fortran_1pe`, `write_stella_files`,
  `set_nico_mass_arrays`, `enable_magnetar`, and `compute_adjusted_v_center`
  ported from `tests/case_extras/star_ccsn_iip.py` and
  `tests/case_extras/star_ccsn_stella.py`.
- `src/star_ppisn.rs`: `PpisnExtras`, `compute_gamma1_integral`, and
  `eval_roche_fp_ft` ported from `tests/case_extras/star_ppisn.py`.
- `src/star_wd_hooks.rs`: `WdAccSmallDmExtras`, `WdAicExtras`,
  `MakeONeWdExtras`, `MakeCoWdExtras`, `center_avg_x`, and
  `make_co_wd_envelope_cut_cell` ported from
  `tests/case_extras/star_wd_hooks.py`.
- `src/star.rs`: per-case constructors for the RSP, multi-star, core-collapse,
  CCSN, PPISN, and white-dwarf handlers ported from `tests/case_extras/`.
- `src/main.rs`: Minimal CLI binary (`spyres-examples-extras`) listing linked
  handlers (`--list-handlers`, `--list-handlers-json`) and running dispatched
  `star`, `binary`, and `astero` cases for the harness (`--case-dir`,
  `--output-dir` / `--out-target`, `--run-record-path`, `--report-json`).
- `tests/t_tau_gradr_oracle.rs`: Integration check comparing `T_tau_gradr`
  `LOGS/history.data` byte-for-byte against stored MESA `26.4.1` output on every
  line outside the five toolchain-provenance strings on header line 3
  (`compiler`, `build`, `MESA_SDK_version`, `math_backend`, `date`).
- `tests/extras_tests.rs`: Dispatch, formatting, hook, and failure-path tests
  for `LINKED_STAR_HANDLERS` and the ten RSP and multi-star handlers.
- `tests/star_atm_pulse_tests.rs`: Unit and dispatch tests for the eight
  `star_atm_pulse` handlers (`1.4M_ms_op_mono`, `check_pulse_atm`, and the six
  `gyre_in_mesa_*` cases).
- `tests/star_agb_burn_tests.rs`: Unit, photo round-trip, and dispatch tests
  for the ten `star_agb_hb` and `star_burn_flame` handlers.
- `tests/star_ccsn_wd_tests.rs`: Unit and failure-path tests for the eleven
  core-collapse, `ccsn_IIp`, `ppisn`, and white-dwarf handlers.

## Linked `StarExtras` Handlers (41)

| Handler Key | Implementation | 8 hist cols | `LINA` file | `sign_Lc` | Extra Hooks |
|---|---|---:|---:|---:|---|
| `examples_extras::TTauGradrExtras` | `TTauGradrExtras` | no | no | no | `extras_controls`, `extras_finish_step`, `apply_extras_controls_diff` |
| `examples_extras::star::T_tau_gradr` | `TTauGradrExtras` (alias) | no | no | no | `extras_controls`, `extras_finish_step`, `apply_extras_controls_diff` |
| `examples_extras::star::12M_pre_ms_to_core_collapse` | `CoreCollapseFeInfallExtras` | no | no | no | `other_alpha_mlt`, `extra_profile_columns`, `extras_finish_step` |
| `examples_extras::star::20M_pre_ms_to_core_collapse` | `CoreCollapseFeInfallExtras` | no | no | no | `other_alpha_mlt`, `extra_profile_columns`, `extras_finish_step` |
| `examples_extras::star::ccsn_IIp` | `CcsnIIpExtras` | no | no | no | `other_wind`, `other_photo_write`/`read`, `extras_startup`, `extras_finish_step`, STELLA writer |
| `examples_extras::star::make_co_wd` | `MakeCoWdExtras` | no | no | no | `extras_startup`, `extras_check_model`, `extras_finish_step` |
| `examples_extras::star::make_o_ne_wd` | `MakeONeWdExtras` | no | no | no | `extras_finish_step` |
| `examples_extras::star::make_pre_ccsn_13bvn` | `MakePreCcsn13bvnExtras` | no | no | no | `other_alpha_mlt`, `extra_history_columns`, `extra_profile_columns`, `extras_finish_step` |
| `examples_extras::star::ppisn` | `PpisnExtras` | no | no | no | `other_wind`, `other_adjust_mdot`, `other_kap_get`, `other_before_struct_burn_mix`, 22 hist cols, 1 or 8 profile cols, `supports_photo_xtra` |
| `examples_extras::star::rsp_BEP` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_BLAP` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_Cepheid` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_Delta_Scuti` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_RR_Lyrae` | `RspPeriodLimitExtras` | no | yes | no | none |
| `examples_extras::star::rsp_Type_II_Cepheid` | `RspPeriodLimitExtras` | yes | yes | yes | none |
| `examples_extras::star::rsp_save_and_load_file` | `RspPeriodLimitExtras` | no | yes | no | none |
| `examples_extras::star::rsp_gyre` | `RspGyreExtras` | no | no | no | `other_rsp_linear_analysis` |
| `examples_extras::star::rsp_check_2nd_crossing` | `RspCheck2ndCrossingExtras` | no | no | no | `other_rsp_build_model` |
| `examples_extras::star::split_burn_big_net` | `SplitBurnBigNetExtras` | no | no | no | `extra_history_columns` |
| `examples_extras::star::twin_studies` | `TwinStudiesExtras` | no | no | no | `extras_finish_step` (`multi_stars_extras.inc` runs in `spyres_star::run_multi_stars_stage`) |
| `examples_extras::star::wd_acc_small_dm` | `WdAccSmallDmExtras` | no | no | no | `other_photo_write`/`read`, `extras_startup`, `extras_finish_step` |
| `examples_extras::star::wd_aic` | `WdAicExtras` | no | no | no | `extras_check_model`, `extras_finish_step` |
| `examples_extras::star::zams_to_cc_80` | `CoreCollapseFeInfallExtras` | no | no | no | `other_alpha_mlt`, `extra_profile_columns`, `extras_finish_step` |
| `examples_extras::star::1.4M_ms_op_mono` | `MsOpMonoStarExtras` | no | no | no | `extras_controls`, `extra_profile_columns` (`dlnkap_dlnd`, `dlnkap_dlnT`) |
| `examples_extras::star::check_pulse_atm` | `CheckPulseAtmStarExtras` | no | no | no | `extras_startup`, `extras_check_model`, `extra_profile_columns`, `extras_after_evolve`, `export_fgong`, `apply_extras_controls_diff` |
| `examples_extras::star::gyre_in_mesa_bcep` | `GyreInMesaStarExtras` | no | no | no | `extras_startup`, `extras_finish_step`, `extras_after_evolve`, `GyreMesa` |
| `examples_extras::star::gyre_in_mesa_envelope` | `GyreInMesaStarExtras` | no | no | no | `extras_startup`, `extras_finish_step`, `extras_after_evolve`, `GyreMesa` |
| `examples_extras::star::gyre_in_mesa_ms` | `GyreInMesaStarExtras` | no | no | no | `extras_startup`, `extras_finish_step`, `extras_after_evolve`, `GyreMesa` |
| `examples_extras::star::gyre_in_mesa_rsg` | `GyreInMesaStarExtras` | no | no | no | `extras_startup`, `extras_finish_step`, `extras_after_evolve`, `GyreMesa` |
| `examples_extras::star::gyre_in_mesa_spb` | `GyreInMesaStarExtras` | no | no | no | `extras_startup`, `extras_finish_step`, `extras_after_evolve`, `GyreMesa` |
| `examples_extras::star::gyre_in_mesa_wd` | `GyreInMesaStarExtras` | no | no | no | `extras_startup`, `extras_finish_step`, `extras_after_evolve`, `GyreMesa` |
| `examples_extras::star::R_CrB_star` | `RCrBStarExtras` | no | no | no | `extras_after_evolve` (`inlist_nzhi`) |
| `examples_extras::star::c13_pocket` | `C13PocketStarExtras` | no | no | no | `extras_startup`, `extras_finish_step`, `extras_after_evolve`, `other_photo_{read,write}` |
| `examples_extras::star::hb_2M` | `Hb2MStarExtras` | no | no | no | `extras_startup`, `extras_finish_step`, `extras_after_evolve`, `extra_{history,profile}_columns`, `other_photo_{read,write}` |
| `examples_extras::star::low_z` | `LowZStarExtras` | no | no | no | `extra_{history,profile}_header_items` |
| `examples_extras::star::5M_cepheid_blue_loop` | `CepheidBlueLoopStarExtras` | no | no | no | `extras_startup`, `extras_check_model`, `extras_finish_step`, `extra_info`, `supports_photo_xtra` |
| `examples_extras::star::adjust_net` | `AdjustNetStarExtras` | no | no | no | `extras_after_evolve` |
| `examples_extras::star::carbon_kh` | `CarbonKhStarExtras` | no | no | no | `extras_startup`, `extras_finish_step`, `extra_{history,profile}_columns`, `other_photo_{read,write}` |
| `examples_extras::star::cburn_inward` | `CburnInwardStarExtras` | no | no | no | `extras_startup`, `extras_finish_step`, `extras_after_evolve`, `extra_history_columns`, `other_photo_{read,write}` |
| `examples_extras::star::conductive_flame` | `ConductiveFlameStarExtras` | no | no | no | `other_build_initial_model`, `other_surface_pt_handle`, `extras_startup`, `extras_finish_step`, `extras_after_evolve`, `extra_history_{columns,header_items}`, `other_photo_{read,write}` |
| `examples_extras::star::pisn` | `PisnStarExtras` | no | no | no | `extras_controls`, `extras_startup`, `extras_start_step`, `extras_finish_step`, `extras_after_evolve`, `extra_history_columns`, `other_photo_{read,write}`, `other_remove_surface` (`#153`) |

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
7. `GyreInMesaStarExtras` and `CheckPulseAtmStarExtras` likewise rely on
   `set_staged_case_dir` (invoked by `spyres_runner::star`, not by
   `spyres_star::run_do_one_stage`) and fail loudly if unset.
8. `GyreInMesaStarExtras` returns `ExtrasDirective::Error` when
   `x_logical_ctrl(2)` requests eigenfunction output (`#170`), matching the
   Python handler.
9. `CheckPulseAtmStarExtras` uses the upstream defaults `keep_surface_point_for_pulse_data = false`
   and `atm_build_tau_outer = 1.0e-3`, matching `tests/case_extras/star_atm_pulse.py`.
10. `RCrBStarExtras::extras_after_evolve` requires `set_staged_case_dir` when
    `x_logical_ctrl(1)` is true and fails with `StarError::InvalidInput` if
    unset.
11. `PisnStarExtras` rejects `use_other_remove_surface = true` and
    `get_ejecta_mass(model) > 0.1 * MSUN` inside `other_remove_surface` because
    `star_remove_surface_at_cell_k` is not yet implemented (`#153`).
12. `C13PocketStarExtras`, `CburnInwardStarExtras`, `ConductiveFlameStarExtras`,
    and `PisnStarExtras` emit their upstream termination strings via
    `ExtrasDirective::Terminate(String)` (no separate `t_xtra1` slot field on
    `ExtrasDirective`).

## CCSN / PPISN / WD Notes and Open Gaps (`#1834`)

1. **`ppisn` helium-ZAMS `relax_uniform_omega(kind_of_relax = 1)`**:
   `spyres_star::relax_uniform_omega`
   (`crates/spyres-star/src/evolve/support.rs:1332-1346`) hardcodes
   `RelaxOmegaKind::NewOmega`. `RelaxOmegaKind::NewOmegaDivOmegaCrit` and
   `do_relax_uniform_omega`
   (`crates/spyres-star/src/init/relax_driver.rs:779-882`) are `pub(crate)`.
   `PpisnExtras::extras_start_step` returns `ExtrasDirective::Error` on that
   branch rather than substituting `NewOmega`.
2. **`ppisn` `other_eval_fp_ft` (`#159`)**: `inlist_ppisn` sets
   `use_other_eval_fp_ft = .false.`, and `PpisnExtras::extras_controls` fails
   closed if it is enabled. The pure `eval_roche_fp_ft` helper is exported.
3. **Termination slot codes (`t_xtra1..4`)**: `ExtrasDirective::Terminate`
   carries the upstream termination message string, while `StarExtras` has no
   separate `termination_code_slot` enum (`wd_aic`, `ppisn`, `make_co_wd`,
   `ccsn_IIp`).
4. **`ccsn_IIp` deferred upstream branches and stage directory**:
   `enable_magnetar` errors when `x_ctrl[54] > 0.0` (`#245`), `check_rti`
   preserves the double `net_iso(net_iso(ih1))` lookup error (`#246`),
   `extras_startup` reports explicit errors for part `-3` velocity zeroing
   (`#152`) and part `5` `add_csm` (`#154`), and `adjust_delta_lgL` preserves
   `#949`. `CcsnIIpExtras::extras_controls` requires `set_staged_case_dir` to
   read `inlist_stella`.
5. **`make_co_wd` unset `bottom_mass` (`#810`)**:
   `make_co_wd_envelope_cut_cell` returns an explicit error when no cell has
   `X(k) > he_core_boundary_h1_fraction`.
6. **STELLA writer (`star_ccsn_iip.rs`)**: `crates/spyres-star/src/pulse/stella.rs`
   is a simplified approximation rather than a line-for-line port of
   `stella.inc`, so `write_stella_files` ports `tests/case_extras/star_ccsn_stella.py`
   directly using `spyres_interp1d::{interp_pm, interp_values}`.

## Commands

```bash
cargo fmt --manifest-path examples/extras/Cargo.toml --all -- --check
cargo clippy --manifest-path examples/extras/Cargo.toml --all-targets --profile ci -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path examples/extras/Cargo.toml --no-deps
cargo test --manifest-path examples/extras/Cargo.toml --profile ci
```

See `docs/reference/rust-extras-api.md` for the frozen crate-root API surface.
