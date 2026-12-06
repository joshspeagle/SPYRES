# MESA 26.4.1 Hydro Equations, Riemann, `eps_grav`, and RTI Oracles

Standalone Fortran generator (`gen_hydro_eqns_oracles.f90`), build recipe
(`Makefile`), and IEEE-754 binary64 oracle table
(`mesa_26_4_1_hydro_eqns_oracles.tsv`) captured directly against compiled MESA
release `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`)
with `MESA SDK x86_64-linux-26.6.1` (`gfortran 15.2.0`, `CRMATH`).

## Coverage

- `hydro_eqns`: `eval_equ`, `PT_eqns_surf` (`set_Psurf_BC`, `set_Tsurf_BC`,
  `set_momentum_BC`, `set_compression_BC`, `set_fixed_vsurf_outer_BC`,
  `do_uface_and_Pface` entry ordering, `max(1d0, lnT1_ad)` at `1.0` and `NaN`).
- `hydro_energy` & `tdc_hydro`: `do1_energy_eqn` across `dedt`/`v_flag`,
  `simple_PdV` (with `mlt_Pturb_factor > 0` and `Pvsc_start` time-centering),
  `u_flag` + `simple_PdV`, hydrostatic `eps_grav_form`, `RTI_diffusion`
  (`emin_start` `minsd`), `dedt_eqn_r_scale` (`minsd`), and `TDC` (`Eq_ad`,
  `Uq_face`, `Uq_dm_cell`, `set_viscosity_vars_TDC`).
- `hydro_momentum` & `hydro_riemann`: `do1_radius_eqn`, `expected_HSE_grav_term`,
  `do1_momentum_eqn` (`local_v_flag`, `drag_coefficient > 0`),
  `do_surf_momentum_eqn` (`dvdt_drag(1)` `#933`), `do_uface_and_Pface`,
  `calc_Ptot_ad_tw` (`#885`), `do1_Riemann_momentum_eqn` (`maxsd` + `NaN`),
  `do_surf_Riemann_dudt_eqn`.
- `hydro_temperature`: `do1_dlnT_dm_eqn`, `do1_gradT_eqn`,
  `do1_alt_dlnT_dm_eqn` (with and without flux limiter + convective `gradr`),
  and `set_RSP_Lsurf_BC` (`maxval(L_start)` with negative/`NaN` edge cases).
- `hydro_chem_eqns`: `do1_chem_eqns` (coupled burn, `op_split_burn` residual vs
  Jacobian split, `min_chem_eqn_scale` `maxsd` with `NaN`), `set_xscale_info`.
- `eps_grav`: `eval_eps_grav_and_partials`, `zero_eps_grav_and_partials`,
  `do_std_eps_grav` (with `eval_eps_grav_composition`), `do_lnS_eps_grav`, and
  PC `phase`/`gam` blend.
- `hydro_alpha_rti_eqns` & `mix_info`: `do1_dalpha_RTI_dt_eqn` (with
  `max_real_self(1d0, ...)` boundary and `x_scale/dt` `maxsd` + `NaN`),
  `set_dPdr_dRhodr_info` (`minsd`), and `set_RTI_mixing_info` (`maxsd`,
  `RTI_flag = .false.` early return).
