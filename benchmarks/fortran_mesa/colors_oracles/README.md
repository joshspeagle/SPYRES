# MESA 26.4.1 Colors Parity Hex Oracles

Generates `mesa_26_4_1_colors_oracles.tsv` by linking directly against compiled
MESA `26.4.1` `libcolors.a`, `libmath.a` (`CRMATH`), and dependencies
(`-march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off
-fprotect-parens -fno-sign-zero -fno-range-check -fopenmp`).

Every floating-point input and output value is recorded as exact 64-bit
IEEE-754 big-endian hexadecimal (`Z16.16`). Hermetic synthetic fixture inputs
live under `fixtures/` so Rust and Python tests can verify every routine
without `$MESA_DIR`.

## Scope

- **`colors_utils`**: `dilute_flux`, `trapezoidal_integration`,
  `simpson_integration`, `remove_dat`, `basename`, `resolve_path`,
  `find_interval` (endpoints, exact dummy axes, `[1e-31, 2e-31]`, duplicate
  knots, `NaN`), `find_bracket_index`, `find_nearest_point` (`minloc` `NaN` /
  ties), `find_containing_cell`, `interp_linear_internal`, `load_*`,
  `build_unique_grids`, `build_grid_to_lu_map`, `load_stencil`,
  `load_sed_cached`, `read_strings_from_file`.
- **`knn_interp`**: `linear_interpolate` / `interpolate_array`,
  `get_closest_grid_points`, `get_closest_stellar_models`, `construct_sed_knn`
  (cube + file-stencil + `Kurucz2003all`).
- **`linear_interp`**: `trilinear_interp`, `trilinear_interp_vector`,
  `construct_sed_linear` (cube + file-stencil + `Kurucz2003all`, `NaN`
  corners/coords, `tiny_value` floor, fallback).
- **`hermite_interp`**: `h00`/`h10`/`h01`/`h11`, `hermite_tensor_interp3d`,
  `compute_derivatives_at_point[_4d]`, `hermite_interp_vector`,
  `construct_sed_hermite` (cube + file-stencil + `Kurucz2003all`).
- **`bolometric`**: `calculate_bolometric`, `calculate_bolometric_phot`,
  `flux_to_magnitude`, `compute_interp_radius` (`n=0` -> `huge`, exact dummy
  axes, `[1e-31, 2e-31]`, `NaN`).
- **`synthetic`**: `calculate_synthetic`, `calculate_synthetic_flux`,
  `compute_{vega,ab,st}_zero_point` (`-1.0`/`huge` sentinels, negative fluxes,
  `NaN`, `make_sed` CSV failure).
- **`colors_history` & `colors_lib`**: `alloc_colors_handle_using_inlist`,
  `colors_setup_tables`, `how_many_colors_history_columns`,
  `data_for_colors_history_columns` (solar, `t_eff < 0` `ierr=1`, CSV error).

## Regeneration

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make -C benchmarks/fortran_mesa/colors_oracles MESA_DIR="$MESA_DIR" all generate clean
```
