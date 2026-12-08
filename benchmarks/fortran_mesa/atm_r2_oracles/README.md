# MESA 26.4.1 `atm` Round-2 Hex Oracles

Generates `mesa_26_4_1_atm_r2_oracles.tsv` by linking directly against compiled
MESA `26.4.1` `libatm.a` (and transitive dependencies under `CRMATH`). All
floating-point inputs and outputs are recorded in big-endian 64-bit IEEE-754
hexadecimal (`Z16.16`).

## Scope

- **`T(tau)` relations (`atm_t_tau_relations`)**: `get_T_tau_base`,
  `eval_T_tau`, `eval_T_tau_dq_dtau`, and all four relations (`Eddington`,
  `solar_Hopf`, `Krishna_Swamy`, `Trampedach_solar`) across interior grids and
  IEEE-754 edges (`+/-0`, subnormals, `+/-tiny`, `+/-huge`, `+/-Inf`, `qNaN`,
  `-qNaN`, negative bounds).
- **`atm_utils` & `atm_lib`**: `init`, `create_E2_interpolant`, `eval_E2`
  across `[0, 30]` knots, midpoints, and clamped/edge inputs, `eval_Teff_g`,
  `eval_Paczynski_gradr`, `atm_Teff`, `atm_L`, and `atm_black_body_T`.
- **`table_atm` & `atm_table`**: `table_atm_init`, `load_table_summary`, and
  `load_atm_table` metadata/spline verification across all 7 MESA tables and
  14 metallicity slices plus a deterministic synthetic ASCII fixture;
  `get_table_values` (`do_interp`) across all Z windows and edge inputs;
  `get_table_alfa_beta`, `get_table_base`, and `eval_table` across all
  blending regions (including hot low-g / hot high-g `blend_corner_out` and
  `blend_in_x`), `skip_partials`, and error paths.
- **`atm_t_tau_uniform`**: `eval_T_tau_uniform` (`eval_data`) across all 4
  `T(tau)` relations, `fixed`/`iterated`, `Pextra_factor`, `skip_partials`, and
  error checks; `build_T_tau_uniform` (`build_data`, `build_fcn`,
  `build_solout`) across all 4 `T(tau)` relations, all 19 `atm_structure`
  columns, `npts > 100` reallocation (`realloc_double2`), `tau_outer > tau_surf`,
  and intermediate `solout` cutoff.
- **`atm_t_tau_varying`**: `eval_T_tau_varying` (`eval_data`, `eval_data_try`,
  `eval_fcn`) across all 4 `T(tau)` relations, `MAX_TRIES` retries,
  `skip_partials`, and error checks; `build_T_tau_varying` (`build_data`,
  `build_fcn`, `build_solout`) across all 4 `T(tau)` relations, all 19
  `atm_structure` columns, `npts > 100` reallocation, and intermediate `solout`
  cutoff.
- **`atm_irradiated`**: `eval_irradiated` (`eval_data`) across `T_eq = 0`,
  `T_eq > 0`, `gamma` variations, `skip_partials`, `max_iters`, callback errors,
  and non-positive `L`/`R`/`M` checks.

## Regeneration

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/atm_r2_oracles MESA_DIR="$MESA_DIR" all generate clean
```
