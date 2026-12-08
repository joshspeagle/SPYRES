! SPDX-License-Identifier: GPL-3.0-or-later
! Part of gen_star_core_r2_oracles.f90:
!   star/other/other_*.f90 (49 callable routines; null_other_eval_i_rot halts
!   via Fortran `stop` and my_burn_finish_substep is uncallable internal proc).

subroutine run_other_oracles(u, id, s)
   use star_lib
   use auto_diff
   use const_def
   use kap_def
   use net_def
   use neu_def
   use rates_def
   use other_accreting_state
   use other_adjust_mdot
   use other_adjust_mlt_gradT_fraction
   use other_after_set_mixing_info
   use other_after_solver_setmatrix
   use other_am_mixing
   use other_astero_freq_corr
   use other_brunt
   use other_brunt_smoothing
   use other_build_initial_model
   use other_close_gaps
   use other_D_mix
   use other_diffusion
   use other_diffusion_coefficients
   use other_diffusion_factor
   use other_energy
   use other_energy_implicit
   use other_eps_grav
   use other_eval_fp_ft
   use other_gradr_factor
   use other_j_for_adjust_J_lost
   use other_kap
   use other_mesh_delta_coeff_factor
   use other_mesh_functions
   use other_mlt_results
   use other_momentum
   use other_momentum_implicit
   use other_net_derivs
   use other_net_get
   use other_neu
   use other_opacity_factor
   use other_overshooting_scheme
   use other_photo_read
   use other_photo_write
   use other_pressure
   use other_rate
   use other_remove_surface
   use other_screening
   use other_solver_monitor
   use other_split_burn
   use other_surface_PT
   use other_timestep_limit
   use other_torque
   use other_torque_implicit
   use other_wind
   integer, intent(in) :: u, id
   type(star_info), pointer :: s
   integer :: ierr, res, k_surf, mix_type, k_a, k_b, nfcns
   real(dp) :: e_tot, p_acc, rho_acc, dt_ratio, w_wind, j_lost
   real(dp) :: r_polar, r_eq, kap_val, dlnkap_dr, dlnkap_dt
   real(dp) :: kap_fracs(num_kap_fracs)
   real(dp), allocatable :: dlnkap_dxa(:)
   type(auto_diff_real_star_order1) :: fp_ad, ft_ad, ad_in, gradT_ad, y_ad, cv_ad, d_ad, g_ad
   real(dp), target :: xa_tmp(4), a_arr(2), x_arr(2), z_arr(2), c_arr(2), chg(2), na_arr(2)
   real(dp) :: ddiff(2,2), kdiff(2,2), zdiff(2,2), zdiff1(2,2), zdiff2(2,2), ath(2,2)
   integer, target :: izzp_arr(2)
   real(dp), target :: fap_arr(2), fac_arr(2)
   real, pointer :: umesh(:), semesh(:), ff(:,:,:,:), rs(:,:,:)
   real(dp) :: dv_arr(4), vc_arr(4)
   character(len=32) :: mesh_names(1)
   logical :: mesh_is_xa(1)
   real(dp), target :: mesh_vals1(s% nz)
   real(dp), pointer :: mesh_vals_ptr(:)
   logical :: neu_flags(num_neu_types)
   real(dp) :: neu_loss(num_neu_rvs), neu_src(num_neu_types, num_neu_rvs)
   type(T_Factors) :: tf
   type(Screen_Info) :: sc
   real(dp) :: raw_rate, scr, dscrdt, dscrdd
   real(dp) :: lnt_s, dlnt1, dlnt2, dlnt3, dlnt4, lnp_s, dlnp1, dlnp2, dlnp3, dlnp4
   type(Net_Info) :: n_info
   real(qp), pointer :: dydt_ptr(:,:)
   real(qp), target :: dydt_tgt(2, 2)
   real(qp) :: eps_mev(2)
   real(dp) :: rf_arr(2)
   real(dp), allocatable, target :: net_rf(:), net_rq(:), net_rnq(:)
   real(dp), allocatable :: d_dx(:), dxdt_arr(:), d_drho_dx(:), d_dt_dx(:), d_dx_dx(:,:)
   real(dp) :: eps_cat(num_categories)
   real(dp), pointer :: net_rf_p(:), net_rq_p(:), net_rnq_p(:)
   real(dp) :: eps_n, deps_dr, deps_dt, eps_nt, avg_eps_sb, neu_tot_sb
   integer :: i, iz, is_f, nfcn_sb, njac_sb, nstep_sb, nacc_sb, nrej_sb
   real(dp), target :: times_sb(2), lts_sb(8), lrs_sb(8), etas_sb(8), src_sb(2)
   real(dp), target :: rf_sb(2), rq_sb(2), rnq_sb(2), end_x_sb(2), eps_cat_sb(num_categories)
   real(dp), pointer :: p_times(:), p_lts(:), p_lrs(:), p_etas(:), p_src(:), p_rf(:), p_rq(:), p_rnq(:)

   allocate(dlnkap_dxa(s% species))

   ! Group A simple id, ierr & specific arg routines
   call null_other_accreting_state(id, e_tot, p_acc, rho_acc, ierr)
   call emit_i(u, 'oth_acc_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_acc_1', 'out', 'e_tot', e_tot)

   call null_other_adjust_mdot(id, ierr)
   call emit_i(u, 'oth_mdot_1', 'out', 'ierr', ierr)

   s% adjust_mlt_gradT_fraction(1:s% nz) = 0d0
   call default_other_adjust_mlt_gradT_fraction(id, ierr)
   call emit_i(u, 'oth_gradt_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_gradt_1', 'out', 'f1', s% adjust_mlt_gradT_fraction(1))

   call default_other_after_set_mixing_info(id, ierr)
   call emit_i(u, 'oth_mixinfo_1', 'out', 'ierr', ierr)

   call default_other_after_solver_setmatrix(id, ierr)
   call emit_i(u, 'oth_setmat_1', 'out', 'ierr', ierr)

   call null_other_am_mixing(id, ierr)
   call emit_i(u, 'oth_am_1', 'out', 'ierr', ierr)

   call default_other_astero_freq_corr(id, ierr)
   call emit_i(u, 'oth_astero_1', 'out', 'ierr', ierr)

   s% brunt_N2(1:s% nz) = 1.0d-4
   call default_other_brunt(id, ierr)
   call emit_i(u, 'oth_brunt_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_brunt_1', 'out', 'brunt_1', s% brunt_N2(1))

   call null_other_brunt_smoothing(id, ierr)
   call emit_i(u, 'oth_bsm_1', 'out', 'ierr', ierr)

   call default_other_build_initial_model(id, ierr)
   call emit_i(u, 'oth_bim_1', 'out', 'ierr', ierr)

   call null_other_close_gaps(id, 1, 0.1d0, ierr)
   call emit_i(u, 'oth_gaps_1', 'out', 'ierr', ierr)

   call null_other_D_mix(id, ierr)
   call emit_i(u, 'oth_dmix_1', 'out', 'ierr', ierr)

   call null_other_diffusion(id, 1.0d5, ierr)
   call emit_i(u, 'oth_diff_1', 'out', 'ierr', ierr)

   a_arr = (/1.0d0, 4.0d0/); x_arr = (/0.7d0, 0.3d0/)
   z_arr = (/1.0d0, 2.0d0/); c_arr = (/0.7d0, 0.3d0/)
   chg = (/1.0d0, 2.0d0/); na_arr = (/0.7d0, 0.075d0/)
   ddiff = 0d0; kdiff = 0d0; zdiff = 0d0; zdiff1 = 0d0; zdiff2 = 0d0; ath = 0d0
   call null_other_diffusion_coefficients( &
      id, 1, 2, 2, 1.0d0, 1.0d7, a_arr, x_arr, z_arr, c_arr, chg, na_arr, &
      ddiff, kdiff, zdiff, zdiff1, zdiff2, ath)
   call emit_r(u, 'oth_dcoeff_1', 'out', 'ddiff_11', ddiff(1,1))

   call default_other_diffusion_factor(id, ierr)
   call emit_i(u, 'oth_dfac_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_dfac_1', 'out', 'v_1', s% extra_diffusion_factor(1, 1))

   call default_other_energy(id, ierr)
   call emit_i(u, 'oth_eng_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_eng_1', 'out', 'extra_heat_1', s% extra_heat(1)%val)

   call default_other_energy_implicit(id, ierr)
   call emit_i(u, 'oth_engimp_1', 'out', 'ierr', ierr)

   call null_other_eps_grav(id, 1, 1.0d5, ierr)
   call emit_i(u, 'oth_epsg_1', 'out', 'ierr', ierr)

   fp_ad = 0d0; ft_ad = 0d0
   r_polar = 1.0d10; r_eq = 1.0d10
   call null_other_eval_fp_ft(id, 1, 1.0d32, 1.0d10, 1.0d0, 0.0d0, fp_ad, ft_ad, r_polar, r_eq, .false., ierr)
   call emit_i(u, 'oth_fpft_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_fpft_1', 'out', 'fp', fp_ad%val)
   call emit_r(u, 'oth_fpft_1', 'out', 'ft', ft_ad%val)

   call null_other_gradr_factor(id, ierr)
   call emit_i(u, 'oth_gradr_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_gradr_1', 'out', 'gradr_1', s% gradr_factor(1))

   call null_other_j_for_adjust_J_lost(id, 1.0d48, j_lost, ierr)
   call emit_i(u, 'oth_jloss_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_jloss_1', 'out', 'j_lost', j_lost)

   ! other_kap
   xa_tmp = (/0.7d0, 0.28d0, 0.02d0, 0d0/)
   call null_other_kap_get( &
      id, 1, s% kap_handle, s% species, s% chem_id, s% net_iso, s% xa(:, 1), &
      -1.0d0, 7.0d0, 0d0, 0d0, 0d0, 0d0, 0d0, 0d0, &
      kap_fracs, kap_val, dlnkap_dr, dlnkap_dt, dlnkap_dxa, ierr)
   call emit_i(u, 'oth_kap_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_kap_1', 'out', 'kap', kap_val)

   izzp_arr = (/1, 2/); fap_arr = (/0.9d0, 0.1d0/); fac_arr = (/1.0d0, 1.0d0/)
   nullify(umesh, semesh, ff, rs)
   call null_other_kap_get_op_mono( &
      s% kap_handle, 1.1d0, -1.0d0, 7.0d0, .false., 2, izzp_arr, fap_arr, fac_arr, .false., &
      umesh, semesh, ff, rs, kap_val, dlnkap_dr, dlnkap_dt, ierr)
   call emit_i(u, 'oth_kapmono_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_kapmono_1', 'out', 'kap', kap_val)

   call default_other_mesh_delta_coeff_factor(id, ierr)
   call emit_i(u, 'oth_meshdc_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_meshdc_1', 'out', 'factor_1', s% mesh_delta_coeff_factor(1))

   call null_how_many_other_mesh_fcns(id, nfcns)
   call emit_i(u, 'oth_hm_mesh_null', 'out', 'n', nfcns)
   call how_many_other_mesh_fcns(id, nfcns)
   call emit_i(u, 'oth_hm_mesh', 'out', 'n', nfcns)
   mesh_vals_ptr => mesh_vals1
   call null_other_mesh_fcn_data(id, 1, mesh_names, mesh_is_xa, mesh_vals_ptr, ierr)
   call emit_i(u, 'oth_mesh_null', 'out', 'ierr', ierr)
   call other_mesh_fcn_data(id, 1, mesh_names, mesh_is_xa, mesh_vals_ptr, ierr)
   call emit_i(u, 'oth_mesh_data', 'out', 'ierr', ierr)
   call emit_l(u, 'oth_mesh_data', 'out', 'is_xa', mesh_is_xa(1))
   call emit_r(u, 'oth_mesh_data', 'out', 'val_1', mesh_vals1(1))
   call emit_r(u, 'oth_mesh_data', 'out', 'val_nz', mesh_vals1(s% nz))

   ad_in = 1.0d0
   call null_other_mlt_results( &
      id, 1, 'Cox', ad_in, ad_in, ad_in, ad_in, ad_in, ad_in, ad_in, ad_in, ad_in, ad_in, ad_in, ad_in, ad_in, &
      1, 0.7d0, standard_cgrav, Msun, 0d0, 2.0d0, 0d0, 0d0, &
      mix_type, gradT_ad, y_ad, cv_ad, d_ad, g_ad, ad_in, ierr)
   call emit_i(u, 'oth_mlt_1', 'out', 'ierr', ierr)

   call default_other_momentum(id, ierr)
   call emit_i(u, 'oth_mom_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_mom_1', 'out', 'extra_grav_1', s% extra_grav(1)%val)

   call default_other_momentum_implicit(id, ierr)
   call emit_i(u, 'oth_momimp_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_momimp_1', 'out', 'extra_grav_1', s% extra_grav(1)%val)

   dydt_tgt = 0.0_qp; dydt_ptr => dydt_tgt
   rf_arr = 1.0d0
   call default_other_net_derivs( &
      n_info, dydt_ptr, eps_mev, 0d0, 0.85d0, 7.0d0, 1.0d7, 1.0d0, 1.2d0, 1.1d0, &
      2, rf_arr, .false., .true., ierr)
   call emit_i(u, 'oth_netd_1', 'out', 'ierr', ierr)

   allocate(net_rf(s% num_reactions), net_rq(rates_reaction_id_max), net_rnq(rates_reaction_id_max))
   allocate(d_dx(s% species), dxdt_arr(s% species), d_drho_dx(s% species), d_dt_dx(s% species), d_dx_dx(s% species, s% species))
   net_rf = 1.0d0; net_rq = 0d0; net_rnq = 0d0
   net_rf_p => net_rf; net_rq_p => net_rq; net_rnq_p => net_rnq
   d_dx = 0d0; dxdt_arr = 0d0; d_drho_dx = 0d0; d_dt_dx = 0d0; d_dx_dx = 0d0; eps_cat = 0d0
   call null_other_net_get( &
      id, 1, s% net_handle, .false., n_info, s% species, s% num_reactions, &
      s% xa(:, 1), 1.5d7, log10(1.5d7), 1.0d2, 2.0d0, 1.2d0, 1.1d0, 1.3d0, 0.85d0, 0d0, 0d0, 0d0, &
      net_rf_p, 1.0d0, net_rq_p, net_rnq_p, eps_n, deps_dr, deps_dt, d_dx, &
      dxdt_arr, d_drho_dx, d_dt_dx, d_dx_dx, 0, eps_cat, eps_nt, ierr)
   call emit_i(u, 'oth_netget_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_netget_1', 'out', 'eps_nuc', eps_n)
   deallocate(net_rf, net_rq, net_rnq, d_dx, dxdt_arr, d_drho_dx, d_dt_dx, d_dx_dx)

   neu_flags = .true.; neu_loss = 1.0d0; neu_src = 1.0d0
   call null_other_neu(id, 1, 1.0d8, 8.0d0, 1.0d2, 2.0d0, 4.0d0, 2.0d0, 7.5d0, neu_flags, neu_loss, neu_src, ierr)
   call emit_i(u, 'oth_neu_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_neu_1', 'out', 'loss_1', neu_loss(1))

   call default_other_opacity_factor(id, ierr)
   call emit_i(u, 'oth_opac_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_opac_1', 'out', 'extra_opac_1', s% extra_opacity_factor(1))

   call null_other_overshooting_scheme(id, 1, 1, k_a, k_b, dv_arr, vc_arr, ierr)
   call emit_i(u, 'oth_ov_1', 'out', 'ierr', ierr)

   call default_other_photo_read(id, 99, ierr)
   call emit_i(u, 'oth_phr_1', 'out', 'ierr', ierr)
   call default_other_photo_write(id, 99)
   call emit_i(u, 'oth_phw_1', 'out', 'ok', 1)

   call default_other_pressure(id, ierr)
   call emit_i(u, 'oth_pres_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_pres_1', 'out', 'extra_p_1', s% extra_pressure(1)%val)

   raw_rate = 1.25d-5
   call default_other_rate_get(1, 1.0d7, tf, raw_rate, ierr)
   call emit_i(u, 'oth_rate_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_rate_1', 'out', 'raw_rate', raw_rate)

   call default_other_remove_surface(id, ierr, k_surf)
   call emit_i(u, 'oth_remsurf_1', 'out', 'ierr', ierr)
   call emit_i(u, 'oth_remsurf_1', 'out', 'k', k_surf)

   call default_other_screening(sc, 1.0d0, 1.0d0, 1.0d0, 1.0d0, scr, dscrdt, dscrdd, ierr)
   call emit_i(u, 'oth_scr_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_scr_1', 'out', 'screen', scr)

   call default_other_solver_monitor(id, 1, .true., 0d0, 0d0, 0d0, 0d0, ierr)
   call emit_i(u, 'oth_mon_1', 'out', 'ierr', ierr)

   times_sb = (/0d0, 1d0/); lts_sb = 0d0; lrs_sb = 0d0; etas_sb = 0d0; src_sb = 0d0
   rf_sb = 1d0; rq_sb = 0d0; rnq_sb = 0d0; end_x_sb = 0d0; eps_cat_sb = 0d0
   p_times => times_sb; p_lts => lts_sb; p_lrs => lrs_sb; p_etas => etas_sb; p_src => src_sb
   p_rf => rf_sb; p_rq => rq_sb; p_rnq => rnq_sb
   call null_other_split_burn( &
      id, 1, s% net_handle, s% eos_handle, 2, 2, 0d0, 1d0, x_arr, &
      2, p_times, p_lts, p_lrs, p_etas, p_src, p_rf, 1.0d0, p_rq, p_rnq, &
      0, 1d-2, 100, 1d-6, 1d-6, .false., .false., .false., dummy_burn_cb, &
      end_x_sb, eps_cat_sb, avg_eps_sb, neu_tot_sb, &
      nfcn_sb, njac_sb, nstep_sb, nacc_sb, nrej_sb, ierr)
   call emit_i(u, 'oth_split_1', 'out', 'ierr', ierr)

   call null_other_surface_PT(id, .true., lnt_s, dlnt1, dlnt2, dlnt3, dlnt4, lnp_s, dlnp1, dlnp2, dlnp3, dlnp4, ierr)
   call emit_i(u, 'oth_surfpt_1', 'out', 'ierr', ierr)

   dt_ratio = 0.5d0
   res = null_other_timestep_limit(id, .false., 1.0d5, dt_ratio)
   call emit_i(u, 'oth_tslim_1', 'out', 'res', res)
   call emit_r(u, 'oth_tslim_1', 'out', 'dt_ratio', dt_ratio)

   call default_other_torque(id, ierr)
   call emit_i(u, 'oth_trq_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_trq_1', 'out', 'extra_jdot_1', s% extra_jdot(1))
   call emit_r(u, 'oth_trq_1', 'out', 'extra_odot_1', s% extra_omegadot(1))

   call default_other_torque_implicit(id, ierr)
   call emit_i(u, 'oth_trqimp_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_trqimp_1', 'out', 'extra_jdot_1', s% extra_jdot(1))
   call emit_r(u, 'oth_trqimp_1', 'out', 'extra_odot_1', s% extra_omegadot(1))

   call null_other_wind(id, Lsun, Msun, Rsun, 5.77d3, 0.7d0, 0.28d0, 0.02d0, w_wind, ierr)
   call emit_i(u, 'oth_wind_1', 'out', 'ierr', ierr)
   call emit_r(u, 'oth_wind_1', 'out', 'w', w_wind)

   deallocate(dlnkap_dxa)

end subroutine run_other_oracles
