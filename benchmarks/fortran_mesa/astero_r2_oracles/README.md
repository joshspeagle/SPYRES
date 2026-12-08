# MESA 26.4.1 `astero` R2 Oracle Driver (#1571)

Generates exact IEEE-754 binary64 hex (`Z16.16`) reference vectors by linking directly against compiled MESA `26.4.1` libraries (`libastero.a`, `libadipls.a`, `libstar.a`, `libstar_data.a`, `libgyre_mesa.a`, `libgyre.a`, and MESA base modules) with `-march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off -fprotect-parens -fno-sign-zero` and `MESASDK_MATH_SLOT=crmath`.

## Covered Upstream Files (`astero`)

- `astero/public/astero_lib.f90`: `astero_interpolate_l0_inertia`, `astero_get_kjeldsen_radial_freq_corr`, `adipls_get_one_el_info`, `astero_get_one_el_info`.
- `astero/public/astero_def.f90`: `store_new_oscillation_results`, `read_astero_search_controls`, `read1_astero_search_inlist`, `write_astero_search_controls`, `set_sample_index_by_chi2`, `show_sample_header`, `show1_sample_results`, `show_all_sample_results`, `save_sample_results_to_file`, `read_samples_from_file`, `read1_sample_from_file`, `show_best`, `show_best_el_info`, `show_best_r010_ratios_info`, `show_best_r02_ratios_info`.
- `astero/private/astero_support.f90`: `check_search_controls`, `get_max_sequence`, `get_frequency_ratios`, `get_r02_frequency_ratios`, `interpolate_ratio_r010`, `interpolate_ratio_r02`, `init_obs_data`, `interpolate_l0_inertia`, `get_kjeldsen_radial_freq_corr`, `get_kjeldsen_nonradial_freq_corr`, `get_kjeldsen_freq_corr*`, `get_no_freq_corr*`, `get_cubic_*`, `get_combined_*`, `power_law`, `get_power_law_*`, `sonoi`, `get_sonoi_*`, `get_freq_corr`, `get_chi2`, `get_one_el_info` (+ contained helpers).
- `astero/private/adipls_support.f90` & `adipls_support_procs.f90`: `set_adipls_controls`, `fgong_amdl`, `store_amdl`, `check_arg_data` / `is_bad`, `read_fgong_file`, `read_and_store`, `dump`, `run_adipls` / `setup_adipls` / `do_adipls_get_one_el_info` / `adipls_mode_info` / `spcout_adi` / `show_adipls_results`.
- `astero/private/extras_support.f90`: `get_chi2_spectro`, `store_best_info`, `set_current_from_best`, `write_best`, `astero_extras_controls`, `astero_extras_startup`, `astero_extras_finish_step`, `astero_how_many_extra_{history,profile}_columns`, `astero_data_for_extra_{history,profile}_columns`.
- `astero/private/astero_run_support.f90`: `bobyqa_param`, `simplex_param`, `simplex_inverse`, `set_sample_averages`, `zero_best_info`.

Fixture: `data/fast_scan_grid__call_000210.amdl.tsv` (solar-like ADIPLS TAP call 210 interior snapshot).

## Regenerate

```bash
MESA_DIR=/path/to/mesa-26.04.1 MESASDK_ROOT=/path/to/mesasdk \
  make -C benchmarks/fortran_mesa/astero_r2_oracles all generate clean
```

Outputs `mesa_26_4_1_astero_r2_oracles.tsv`.
