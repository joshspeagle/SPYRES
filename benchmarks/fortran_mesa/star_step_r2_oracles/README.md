# MESA 26.4.1 `star__step` R2 Oracles (`#1574`)

Standalone Fortran generator (`gen_star_step_r2_oracles.f90` and included
category modules `star_step_r2_*.inc`), build recipe (`Makefile`), and
IEEE-754 big-endian binary64 oracle table
(`mesa_26_4_1_star_step_r2_oracles.tsv`) captured directly against compiled MESA
release `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`)
with `MESA SDK x86_64-linux-26.6.1` (`gfortran 15.2.0`, `CRMATH`).

## Coverage

- `hydro_rotation` (`hr_*`, `jf_*`): `A`, `C`, `w_div_w_roche_omega`,
  `w_div_w_roche_jrot`, `eval_i_rot`, `set_rotation_info`, `set_i_rot`,
  `set1_i_rot`, `eval_fp_ft`, `rpsi_from_re_factor`, `re_from_rpsi_factor`,
  `sigmoid`, `set_omega`, `set_j_rot`, `use_xh_to_update_i_rot`,
  `use_xh_to_update_i_rot_and_j_rot`, `set_i_rot_from_omega_and_j_rot`,
  `update1_i_rot_from_xh`, `set_uniform_omega`, `get_rotation_sigmas`,
  `get1_am_sig`, `compute_j_fluxes_and_extra_jdot`.
- `overshoot`, `overshoot_exp`, `overshoot_step`, `overshoot_utils` (`ov_*`):
  `add_overshooting`, `eval_overshoot_exp`, `eval_overshoot_step`,
  `eval_over_bdy_params`, `eval_conv_bdy_k`, `eval_conv_bdy_Hp`,
  `eval_conv_bdy_r`.
- `gravity_darkening` (`gd_*`): `GD_init`, `GD_coeff`,
  `gravity_darkening_Teff_coeff`, `gravity_darkening_L_coeff`.
- `turb_info` (`ti_*`): `set_gradT_excess_alpha`.
- `evolve` (`ev_*`): `set_age`.
- `mix_info` (`mx_*`): `set_mixing_info`, `remove_tiny_mixing`,
  `remove_mixing_singletons`, `close_convection_gaps`,
  `close_thermohaline_gaps`, `close_gaps`, `remove_thermohaline_dropouts`,
  `close_semiconvection_gaps`, `remove_embedded_semiconvection`,
  `do_mix_envelope`, `set_cz_boundary_info`, `locate_convection_boundaries`,
  `locate_mixing_boundaries`, `set_cz_bdy_mass`, `get_convection_sigmas`,
  `set_dxdt_mix`.
- `diffusion_procs` & `element_diffusion` (`df_*`): `fixup`,
  `fix_negative_masses`, `fix_species_conservation`,
  `fix_single_point_extremes`, `get_limit_coeffs`, `set_new_xa`,
  `finish_element_diffusion`.
- `rotation_mix_info`, `magnetic_diffusion`, `mix_info::update_rotation_mixing_info`
  (`rm_*`): `set_rotation_mixing_info` (all instability terms, smoothing,
  `set_ST`, `mix_D_omega`, `zero_if_tiny`), `calc_eta`, `calc_sige`, `sige1`,
  `sige2`, and `update_rotation_mixing_info`.
- `winds` (`wn_*`): `set_mdot` and scheme dispatch (`Reimers`, `Dutch`).
- `do_one_utils` (`cl_*`): `do_check_limits` (`compare_to_target`,
  `get_species_mass`).
- `timestep` (`ts_*`): `timestep_controller`, `do_timestep_limits`,
  `eval_varcontrol`, `check_varcontrol_limit`, `filter_dt_next`,
  `check_integer_limit` wrappers, all cell/central delta checks, and
  `check_dX_nuc_drop`.

## Regeneration

```bash
cd benchmarks/fortran_mesa/star_step_r2_oracles
make MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk all generate clean
```
