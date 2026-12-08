# MESA 26.4.1 `star__solver` R2 Oracle Vectors

Regenerable IEEE-754 big-endian hex (`Z16.16`) reference vectors generated directly
against compiled MESA `26.4.1` (`libstar.a`) for `star__solver` modules:

- `auto_diff_support`: all 33-lane `auto_diff_real_star_order1` wrappers (`wrap_*`, `unwrap`,
  `shift_m1`, `shift_p1`, `get_face_weights_ad_support`, `get_etrb*`, `get_w*`,
  `get_RSP2_conv_velocity`), time-centered `tdc_hydro` wrappers, `momentum`/`energy`
  cell wrappers, and `RSP2` cell/face wrappers.
- `atm_support`, `brunt`, `mod_typical_charge`, `ionization_potentials`, `neu`: surface
  boundary condition prescriptions (`T_tau` fixed/iterated/varying, `table` in/off-table,
  `irradiated_grey` fixed/iterated, legacy grey+kap, `get_atm_tau_base`, `build_atm`),
  Brunt-Vaisala composition gradient and buoyancy frequency (`do_brunt_B`, `do_brunt_N2`,
  `smooth_brunt_B`), ionization potentials, typical charge, and thermal neutrino clear/eval.
- `eos_support`, `kap_support`, `micro`, `net`: direct and inverse EOS routines, `do_eos`,
  `do_eos_for_cell`, `set_eos_with_mask`, `prepare_kap`, `frac_op_mono`, `do_kap_for_cell`,
  `set_micro_vars`, `set_net`, `do_micro_change_net`, `do_net`, `default_set_rate_factors`,
  `default_set_op_mono_factors`.
- `tdc_hydro`, `tdc_hydro_support`: `set_viscosity_vars_TDC` (`d_v_div_r` and density-form
  variants, `compute_Chi_cell`, `compute_Chi_div_w_face`, `compute_tdc_Eq_div_w_face`,
  `compute_tdc_Uq_*`, `get_TDC_alfa_beta_face_weights`, `wrap_Hp_cell`), and
  `remesh_for_TDC_pulsations`.
- `hydro_vars`, `turb_support`, `hydro_energy`, `hydro_momentum`, `hydro_riemann`,
  `hydro_temperature`, `hydro_eqns`: `set_vars`, `set_vars_if_needed`, `set_final_vars`,
  `update_vars`, `set_cgrav`, `do1_mlt_eval`, `Get_results`, `set_superad_reduction`,
  full `eval_equ` (`do_chem_eqns`, `do1_dj_rot_dt_eqn`, `do1_w_div_wc_eqn`,
  `fix_d_eos_dxa_partials`, `check_dxa`, `PT_eqns_surf` BCs including momentum/compression/vsurf),
  and hydro work/momentum/Riemann/temperature terms.
- `star_bcyclic`, `solver_support`, `star_solver`: `bcyclic_factor`/`bcyclic_solve`
  (LU and `DGESVX`), `Bdomain`, `force_another_iteration`, `set_solver_vars`,
  `set_vars_for_solver`, `set_xscale_info`, `eval_equations`, `sizeB`, `sizequ`,
  `inspectB`, and `solver` (`do_solver` convergence, line search, failure/give-up).

## Regeneration

Initialize MESASDK (`source $MESASDK_ROOT/bin/mesasdk_init.sh`) and point `MESA_DIR` at a
built MESA `26.4.1` checkout, then run:

```sh
make generate
make clean
```
