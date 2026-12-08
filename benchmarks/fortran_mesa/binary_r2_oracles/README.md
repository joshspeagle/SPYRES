# MESA 26.4.1 Binary Module Parity Oracles (`#1570`)

This directory generates bit-exact IEEE-754 binary64 hex reference vectors
(`Z16.16`) directly from compiled MESA `26.4.1` `libbinary.a` (and `libstar.a`)
for `spyres-binary` (`crates/spyres-binary/tests/r2_binary.rs`).

## Scope

- Pure & unit physics kernels:
  - `binary_utils`: `eval_rlobe` (plus `binary_lib::binary_eval_rlobe`)
  - `binary_disk`: `eval_L2_mass_loss_fraction`, `f1_the_T_fL2`, `kap`,
    `f2_the_T_fL2`, `T_the_nofL2`, `T_the`, `fL2_the` (plus
    `binary_lib::binary_L2_mass_loss_fraction`)
  - `binary_wind`: `Bondi_Hoyle_wind_transfer`, `Tout_enhance_wind`,
    `eval_wind_xfer_fractions` (plus `binary_lib::binary_eval_wind_xfer_fractions`)
  - `binary_mdot`: `eval_mdot_edd`, `eval_accreted_material_j`,
    `get_info_for_ritter`, `get_info_for_ritter_eccentric`,
    `calculate_kolb_mdot_thick`, `get_info_for_kolb`,
    `get_info_for_kolb_eccentric`, `get_info_for_arras`, `rlo_mdot`,
    `adjust_mdots`, `set_accretion_composition`, `check_implicit_rlo`,
    `pick_mdot_for_implicit_rlo`
  - `binary_tides`: `f2`, `f3`, `f4`, `f5`, `k_div_T`, `get_tsync`,
    `sync_spin_orbit_torque`, `sync_spin_to_orbit`
  - `binary_edot`: `edot_tidal_Hut`, `edot_enhancement_Isotropic`, `edot_tidal`,
    `get_edot`
  - `binary_roche_deformation`: `build_roche_interpolators`, `eval_fp`, `eval_ft`,
    `eval_irot`, `eval_psi`, `roche_fp_ft`, `roche_irot`, `assign_stars`,
    `synchronicity` (excluding `roche_psi` due to upstream uninitialized local
    `this_star`/`other_star` index UB)
  - `binary_ce`: `CE_init`, `CE_rlo_mdot`, `CE_binary_evolve_step`,
    `CE_binary_finish_step`
- System, evolution, IO & default hooks:
  - `binary_jdot`: `default_jdot_{gr,ml,ls,missing_wind,mb}`,
    `check_jdot_mb_conditions`, `get_jdot`
  - `binary_irradiation`: `adjust_irradiation`
  - `binary_timestep`: `binary_pick_next_timestep`, `set_star_timesteps`
  - `binary_utils` + `binary_lib` mutators: `set_angular_momentum_j`,
    `set_period_eccentricity`, `set_separation_eccentricity`, `set_m1`, `set_m2`,
    `set_ignore_rlof_flag`, `set_point_mass_i`, `set_model_twins_flag`
  - `binary_evolve`: `binarydata_init`, `set_donor_star`,
    `binary_evolve_step`, `binary_check_model`, `binary_finish_step`,
    `binary_prepare_to_redo`, `binary_prepare_to_retry`,
    `binary_set_current_to_old`
  - `binary_history` & `binary_history_specs`: `add_binary_history_columns`,
    `do1_binary_history_spec`, `set_binary_history_columns`,
    `how_many_binary_history_columns`, `data_for_binary_history_columns`,
    `do_get_data_for_binary_history_columns`, `binary_history_getval`,
    `get_binary_history_specs`, `get_binary_history_values`,
    `get1_binary_hist_value`, `do_binary_history_info`,
    `write_binary_history_info`
  - `binary_ctrls_io`, `binary_job_ctrls_io`, `binary_photos`,
    `binary_private_def`, `run_binary_support`, `binary/other/mod_other_*`

## Regenerating

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/binary_r2_oracles \
  MESA_DIR="$MESA_DIR" MESASDK_ROOT="$MESASDK_ROOT" \
  all generate clean
```

## Provenance

- Recipe manifest: `benchmarks/fortran_mesa/recipes/binary_r2_oracles.toml`
- Dataset: `benchmarks/fortran_mesa/binary_r2_oracles/mesa_26_4_1_binary_r2_oracles.tsv`
