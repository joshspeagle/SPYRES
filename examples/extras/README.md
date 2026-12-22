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
- `src/star_post_checks.rs`: Safe Rust ports of the five
  `tests/case_extras/star_post_checks.py` handlers (`HotCoolWindStarExtras`,
  `ConvCoreCpmStarExtras`, `WdDiffusionStarExtras`,
  `HighRotDarkeningStarExtras`, `SemiconvectionStarExtras`).
- `src/star_rot_mix_checks.rs`: Safe Rust ports of the five
  `tests/case_extras/star_rot_mix_checks.py` handlers (`Dynamo15MStarExtras`,
  `Thermohaline1MStarExtras`, `HighRotation20MZ2m2StarExtras`,
  `DiffusionSmoothnessStarExtras`, `RadiativeLevitationStarExtras`).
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
- `src/binary_extras.rs`: Safe Rust ports of the five custom binary handlers
  from `tests/case_extras/binary_extras.py` (`double_bh`, `jdot_gr_check`,
  `jdot_ls_check`, `jdot_ml_check`, `wind_fed_bhhmxb`).
- `src/astero_extras.rs`: Safe Rust ports of the eight astero handlers from
  `tests/case_extras/astero_extras.py` (`astero_adipls`, `astero_gyre`,
  `example_astero`, `fast_from_file`, `fast_newuoa`, `fast_scan_grid`,
  `fast_simplex`, `surface_effects`).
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
- `src/star.rs`: per-case constructors for the thirty-nine `star/*` handlers
  ported from `tests/case_extras/rsp_extras.py`, `star_relax_hydro.py`,
  `star_winds_hooks.py`, `star_extras.py`, `star_ns_wd_simplex.py`,
  `star_mixing_init.py`, `star_core_collapse.py`, `star_ccsn_iip.py`,
  `star_ppisn.py`, and `star_wd_hooks.py`.
- `src/star_ns_wd_simplex.rs`: `NeutronStarEnvStarExtras`,
  `WdCool06MStarExtras`, `WdNovaBurstStarExtras`, `PreMs1MToWdStarExtras`, and
  `SimplexSolarCalibrationStarExtras`.
- `src/star_mixing_init.rs`: `ExtendedConvectivePenetrationStarExtras`,
  `MakeEnvStarExtras`, and `TzoStarExtras` (including shared TOV
  `other_cgrav`).
- `src/main.rs`: CLI binary (`spyres-examples-extras`) supporting
  `--list-handlers`, `--list-handlers-json`, and running dispatched `star`,
  `binary`, and `astero` cases for the `--rust-extras` harness mode (`#1835`).
- `tests/t_tau_gradr_oracle.rs`: Integration check comparing `T_tau_gradr`
  `LOGS/history.data` byte-for-byte against stored MESA `26.4.1` output on every
  line outside the five toolchain-provenance strings on header line 3
  (`compiler`, `build`, `MESA_SDK_version`, `math_backend`, `date`).
- `tests/extras_tests.rs`: Dispatch, formatting, hook, and failure-path tests
  for `LINKED_STAR_HANDLERS`, `LINKED_BINARY_HANDLERS`,
  `LINKED_ASTERO_HANDLERS`, and the ten RSP and multi-star handlers.
- `tests/star_relax_winds_tests.rs`: Behavior and failure-path tests for the
  eight relaxation, angular-momentum, sdB, Riemann-shock, wind/hook, magnetic
  braking, and redo handlers.
- `tests/star_ns_wd_mix_tests.rs`: Dispatch and unit tests for the ten
  `star_ns_wd_simplex` and `star_mixing_init` handlers.
- `tests/binary_astero_tests.rs`: Dispatch, `--list-handlers-json`, hook,
  audited control-write, failure-path, and stock-digest tests for the five
  custom binary handlers, eight astero handlers, and 25 no-custom stock cases.
- `tests/star_atm_pulse_tests.rs`: Unit and dispatch tests for the eight
  `star_atm_pulse` handlers (`1.4M_ms_op_mono`, `check_pulse_atm`, and the six
  `gyre_in_mesa_*` cases).
- `tests/star_agb_burn_tests.rs`: Unit, photo round-trip, and dispatch tests
  for the ten `star_agb_hb` and `star_burn_flame` handlers.
- `tests/star_post_rot_tests.rs`: Unit and dispatch tests for the ten
  `star_post_checks` and `star_rot_mix_checks` handlers.
- `tests/star_ccsn_wd_tests.rs`: Unit and failure-path tests for the eleven
  core-collapse, `ccsn_IIp`, `ppisn`, and white-dwarf handlers.

## Linked `StarExtras` Handlers (69)

| Handler Key | Implementation | 8 hist cols | `LINA` file | `sign_Lc` | Extra Hooks |
|---|---|---:|---:|---:|---|
| `examples_extras::TTauGradrExtras` | `TTauGradrExtras` | no | no | no | `extras_controls`, `extras_finish_step`, `apply_extras_controls_diff` |
| `examples_extras::star::1M_pre_ms_to_wd` | `PreMs1MToWdStarExtras` | no | no | no | `extras_controls`, `other_mesh_delta_coeff_factor` |
| `examples_extras::star::T_tau_gradr` | `TTauGradrExtras` (alias) | no | no | no | `extras_controls`, `extras_finish_step`, `apply_extras_controls_diff` |
| `examples_extras::star::12M_pre_ms_to_core_collapse` | `CoreCollapseFeInfallExtras` | no | no | no | `other_alpha_mlt`, `extra_profile_columns`, `extras_finish_step` |
| `examples_extras::star::20M_pre_ms_to_core_collapse` | `CoreCollapseFeInfallExtras` | no | no | no | `other_alpha_mlt`, `extra_profile_columns`, `extras_finish_step` |
| `examples_extras::star::accreted_material_j` | `AccretedMaterialJStarExtras` | no | no | no | `extras_controls`, `other_adjust_mdot`, `extras_check_model`, `apply_extras_controls_diff` |
| `examples_extras::star::ccsn_IIp` | `CcsnIIpExtras` | no | no | no | `other_wind`, `other_photo_write`/`read`, `extras_startup`, `extras_finish_step`, STELLA writer |
| `examples_extras::star::check_redo` | `CheckRedoStarExtras` | no | no | no | `extras_startup`, `extras_check_model`, `extras_finish_step` |
| `examples_extras::star::conserve_angular_momentum` | `ConserveAngularMomentumStarExtras` | no | no | no | `extras_controls`, `extras_check_model`, `extras_after_evolve` |
| `examples_extras::star::extended_convective_penetration` | `ExtendedConvectivePenetrationStarExtras` | no | no | no | `extras_controls`, `other_adjust_mlt_gradt_fraction`, `other_overshooting_scheme`, `extras_after_evolve` |
| `examples_extras::star::hse_riemann` | `HseRiemannStarExtras` | no | no | no | `extras_finish_step`, `extras_after_evolve` (`compute_pmax_history_columns`) |
| `examples_extras::star::magnetic_braking` | `MagneticBrakingStarExtras` | no | no | no | `extras_controls`, `apply_other_torque`, `other_timestep_limit`, `extra_profile_columns`, `extras_after_evolve` |
| `examples_extras::star::make_co_wd` | `MakeCoWdExtras` | no | no | no | `extras_startup`, `extras_check_model`, `extras_finish_step` |
| `examples_extras::star::make_env` | `MakeEnvStarExtras` | no | no | no | `extras_controls` (`star_lib` envelope builder writing `start.mod`) |
| `examples_extras::star::make_o_ne_wd` | `MakeONeWdExtras` | no | no | no | `extras_finish_step` |
| `examples_extras::star::make_pre_ccsn_13bvn` | `MakePreCcsn13bvnExtras` | no | no | no | `other_alpha_mlt`, `extra_history_columns`, `extra_profile_columns`, `extras_finish_step` |
| `examples_extras::star::make_sdb` | `MakeSdbStarExtras` | no | no | no | `extras_startup`, `extras_check_model`, `apply_extras_controls_diff` |
| `examples_extras::star::ns_c` | `NeutronStarEnvStarExtras` | no | no | no | `other_cgrav` |
| `examples_extras::star::ns_h` | `NeutronStarEnvStarExtras` | no | no | no | `other_cgrav` |
| `examples_extras::star::ns_he` | `NeutronStarEnvStarExtras` | no | no | no | `other_cgrav` |
| `examples_extras::star::other_physics_hooks` | `OtherPhysicsHooksStarExtras` | no | no | no | `extras_controls`, `other_kap_get`, `other_screening`, `other_rate_get`, `other_overshooting_scheme`, `other_mesh_delta_coeff_factor`, `other_timestep_limit`, `other_wind`, `apply_extras_controls_diff` |
| `examples_extras::star::ppisn` | `PpisnExtras` | no | no | no | `other_wind`, `other_adjust_mdot`, `other_kap_get`, `other_before_struct_burn_mix`, 22 hist cols, 1 or 8 profile cols, `supports_photo_xtra` |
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
| `examples_extras::star::simplex_solar_calibration` | `SimplexSolarCalibrationStarExtras` | no | no | no | `extras_controls`, `other_mesh_functions`, `extras_check_model`, `extras_finish_step`, `extras_after_evolve` |
| `examples_extras::star::split_burn_big_net` | `SplitBurnBigNetExtras` | no | no | no | `extra_history_columns` |
| `examples_extras::star::twin_studies` | `TwinStudiesExtras` | no | no | no | `extras_finish_step` (`multi_stars_extras.inc` runs in `spyres_star::run_multi_stars_stage`) |
| `examples_extras::star::tzo` | `TzoStarExtras` | no | no | no | `extras_controls`, `other_cgrav`, `extras_start_step`, `extras_check_model` |
| `examples_extras::star::wd_acc_small_dm` | `WdAccSmallDmExtras` | no | no | no | `other_photo_write`/`read`, `extras_startup`, `extras_finish_step` |
| `examples_extras::star::wd_aic` | `WdAicExtras` | no | no | no | `extras_check_model`, `extras_finish_step` |
| `examples_extras::star::wd_cool_0.6M` | `WdCool06MStarExtras` | no | no | no | `extra_profile_columns` (`zbar_div_abar`, `eosPC_fraction`) |
| `examples_extras::star::wd_nova_burst` | `WdNovaBurstStarExtras` | no | no | no | `extras_startup`, `other_photo_read`, `other_photo_write`, `extras_check_model`, `extra_profile_columns` |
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
| `examples_extras::star::conv_core_cpm` | `ConvCoreCpmStarExtras` | no | no | no | `extras_after_evolve` |
| `examples_extras::star::high_rot_darkening` | `HighRotDarkeningStarExtras` | no | no | no | `extras_finish_step` |
| `examples_extras::star::hot_cool_wind` | `HotCoolWindStarExtras` | no | no | no | `extras_after_evolve` |
| `examples_extras::star::semiconvection` | `SemiconvectionStarExtras` | no | no | no | `extras_after_evolve` |
| `examples_extras::star::wd_diffusion` | `WdDiffusionStarExtras` | no | no | no | `extras_after_evolve` |
| `examples_extras::star::15M_dynamo` | `Dynamo15MStarExtras` | no | no | no | `extras_after_evolve` |
| `examples_extras::star::1M_thermohaline` | `Thermohaline1MStarExtras` | no | no | no | `extras_after_evolve` |
| `examples_extras::star::20M_z2m2_high_rotation` | `HighRotation20MZ2m2StarExtras` | no | no | no | `extra_profile_columns` (`zbar_div_abar`) |
| `examples_extras::star::diffusion_smoothness` | `DiffusionSmoothnessStarExtras` | no | no | no | `extras_after_evolve` |
| `examples_extras::star::radiative_levitation` | `RadiativeLevitationStarExtras` | no | no | no | `extras_controls`, `set_op_mono_factors_handle`, `extras_after_evolve` |

## Linked `BinaryExtras` Handlers (5)

| Handler Key | Implementation | Extra Hooks |
|---|---|---|
| `examples_extras::binary::double_bh` | `DoubleBhBinaryExtras` | `other_wind_msun_yr`, `other_wind_msun_yr_with_surface`, `finish_step`, `apply_extras_control_write` |
| `examples_extras::binary::jdot_gr_check` | `JdotGrCheckBinaryExtras` | `extra_binary_history_columns`, `check_model`, `binary_xtra`/`set_binary_xtra` |
| `examples_extras::binary::jdot_ls_check` | `JdotLsCheckBinaryExtras` | `extra_star_history_columns` (`spin_orital_period_ratio` spelling preserved) |
| `examples_extras::binary::jdot_ml_check` | `JdotMlCheckBinaryExtras` | `extra_binary_history_columns`, `check_model`, `binary_xtra`/`set_binary_xtra` |
| `examples_extras::binary::wind_fed_bhhmxb` | `WindFedBhHmxbBinaryExtras` | `startup`, `finish_step`, `after_evolve`, `binary_xtra`/`set_binary_xtra` |

The remaining three binary cases (`evolve_both_stars`, `star_plus_point_mass`,
`star_plus_point_mass_explicit_mdot`) and 22 star cases (25 total) match
`STOCK_EXTRAS_DIGESTS` in `tests/case_extras/__init__.py` and run with
`language = "none"`.

## Linked `AsteroExtras` Handlers (8)

| Handler Key | Implementation | Extra Hooks |
|---|---|---|
| `examples_extras::astero::astero_adipls` | `AsteroAdiplsExtras` | `AsteroExtras` + `StarExtras` (`AsteroAdipls`, `extras_startup`, `extras_check_model`, `extras_after_evolve`) |
| `examples_extras::astero::astero_gyre` | `AsteroGyreExtras` | `AsteroExtras` + `StarExtras` (`AsteroGyre`, `extras_startup`, `extras_check_model`, `extras_after_evolve`) |
| `examples_extras::astero::example_astero` | `ExampleAsteroExtras` | `set_param`, `set_constraint_value`, `extras_after_evolve` (`"xtra1"`) |
| `examples_extras::astero::fast_from_file` | `FastFromFileAsteroExtras` | `set_param` (+`semiconv`/`thermohal`/`diffusion`), `set_constraint_value`, `extras_after_evolve_for_sample` |
| `examples_extras::astero::fast_newuoa` | `SearchAsteroExtras` | `set_param`, `set_constraint_value` |
| `examples_extras::astero::fast_scan_grid` | `SampleFilesAsteroExtras` | `set_param`, `set_constraint_value`, `extras_after_evolve_for_sample` |
| `examples_extras::astero::fast_simplex` | `SampleFilesAsteroExtras` | `set_param`, `set_constraint_value`, `extras_after_evolve_for_sample` |
| `examples_extras::astero::surface_effects` | `SurfaceEffectsExtras` | `AsteroExtras` + `StarExtras` (`targets.inc`, `freqs.dat`, surface corrections) |

## Binary and Astero Notes and Open Gaps (`#1834`)

1. **`astero_just_call_my_extras_check_model` dispatch wiring**:
   `dispatch_astero_star_extras` supplies `StarExtras` for `astero_adipls`,
   `astero_gyre`, and `surface_effects`, and `examples/extras/src/main.rs`
   passes both `astero_hooks` (via `dispatch_astero_handler_with_case_dir`) and
   `star_extras` (with `set_staged_case_dir`) to
   `run_astero_test_suite_case_with_run_record`.
2. **`AsteroCaseHooks::extras_startup` has no `case_dir` argument**:
   `AsteroGyreExtras`, `AsteroAdiplsExtras`, and `SurfaceEffectsExtras`
   require `set_staged_case_dir` (via `StarExtras`) or `set_case_dir` before
   `extras_startup` when invoked directly outside `main.rs`.
3. **`jdot_gr_check` and `jdot_ml_check` history column mutability**:
   `BinaryExtras::extra_binary_history_columns` takes `&self`, so
   `separation_error` (`b% xtra(1)`) is updated inside
   `update_expected_separation(&mut self, bin)` and `check_model(&mut self, bin)`
   rather than inside `extra_binary_history_columns(&self, bin)`.
4. **`DoubleBhBinaryExtras::finish_step` termination order**:
   When `point_mass_i` switches from `0` to `1` or `2`, `set_point_mass_i` runs
   before `set_eq_initial_bh_mass` so `eq_initial_bh_mass` matches `b% m(i)`.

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
   `AccretedMaterialJStarExtras` encodes the upstream `termination_code` slot
   name (`xa_central_lower_limit` or `extras_check_model`) directly in that
   string and prints the prose message on `stderr`.
10. `MagneticBrakingStarExtras` overrides `StarExtras::apply_other_torque`
    instead of `other_torque` so it can call
    `spyres_star::io::report::star_surface_omega_crit` and cache `j_tot` and
    `t_spindown` for `other_timestep_limit`.
11. `OtherPhysicsHooksStarExtras` uses `spyres-rates` directly inside
    `examples/extras/Cargo.toml` to implement `OtherScreening` and
    `OtherRateGet` without modifying `crates/`.
12. `GyreInMesaStarExtras` and `CheckPulseAtmStarExtras` likewise rely on
    `set_staged_case_dir` (invoked by `spyres_runner::star`, not by
    `spyres_star::run_do_one_stage`) and fail loudly if unset.
13. `GyreInMesaStarExtras` returns `ExtrasDirective::Error` when
    `x_logical_ctrl(2)` requests eigenfunction output (`#170`), matching the
    Python handler.
14. `CheckPulseAtmStarExtras` uses the upstream defaults `keep_surface_point_for_pulse_data = false`
    and `atm_build_tau_outer = 1.0e-3`, matching `tests/case_extras/star_atm_pulse.py`.
15. `RCrBStarExtras::extras_after_evolve` requires `set_staged_case_dir` when
    `x_logical_ctrl(1)` is true and fails with `StarError::InvalidInput` if
    unset.
16. `PisnStarExtras` rejects `use_other_remove_surface = true` and
    `get_ejecta_mass(model) > 0.1 * MSUN` inside `other_remove_surface` because
    `star_remove_surface_at_cell_k` is not yet implemented (`#153`).
17. `C13PocketStarExtras`, `CburnInwardStarExtras`, `ConductiveFlameStarExtras`,
    and `PisnStarExtras` emit their upstream termination strings via
    `ExtrasDirective::Terminate(String)` (no separate `t_xtra1` slot field on
    `ExtrasDirective`).
18. `DiffusionSmoothnessStarExtras::extras_after_evolve` reproduces upstream's
    `N200 = N2m1; N2p1 = N200` loop verbatim (`diffusion_smoothness/src/run_star_extras.f90:85-86`).
19. `RadiativeLevitationStarExtras::extras_controls` installs
    `model.aux.set_op_mono_factors` only when `x_ctrl(1) > 0` and fails loudly
    when `op_mono_data_path` is blank or lacks `a06.140`.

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
rustfmt --edition 2021 --config-path rustfmt.toml --check examples/extras/src/*.rs examples/extras/tests/*.rs
cargo clippy --manifest-path examples/extras/Cargo.toml --all-targets --profile ci -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path examples/extras/Cargo.toml --no-deps
cargo test --manifest-path examples/extras/Cargo.toml --profile ci
```

See `docs/reference/rust-extras-api.md` for the frozen crate-root API surface.
