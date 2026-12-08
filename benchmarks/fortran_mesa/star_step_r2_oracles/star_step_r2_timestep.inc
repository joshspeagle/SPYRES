! SPDX-License-Identifier: GPL-3.0-or-later
! star/private/timestep.f90 oracle cases for gen_star_step_r2_oracles.f90
! (#1574). Included inside the generator's `contains` section; uses its
! `s`, `emit_*`, `idx1`, `idx2`, `cidn` and `reset_star`. Case ids start with `ts_`.

   subroutine emit_timestep_cases()
      use const_def, only: convective_mixing, msun, rsun, lsun, secyer
      use chem_def, only: ipp, icno, i3alf, i_burn_c, iphoto
      use star_def, only: max_dX_limit_ctrls
      integer :: nz, k, j
      real(dp) :: max_dt_arg
      character(len=48) :: cid

      nz = NZ_MAX

      ! 1. varcontrol + filter_dt_next (1st order, doing_first_model_of_run = .true.)
      call ts_setup_base_star(nz)
      s% doing_first_model_of_run = .true.
      s% use_dt_low_pass_controller = .false.
      s% lnT(1:nz) = s% xh_old(s% i_lnT, 1:nz) + 2d-4
      s% lnd(1:nz) = s% xh_old(s% i_lnd, 1:nz) - 1d-4
      s% lnR(1:nz) = s% xh_old(s% i_lnR, 1:nz) + 5d-5
      s% varcontrol_target = 1d-4
      call ts_run_and_emit('ts_vc_first_order')

      ! 2. varcontrol + H211 low-pass filter
      call ts_setup_base_star(nz)
      s% use_dt_low_pass_controller = .true.
      s% dt = 1d12
      s% dt_old = 8d11
      s% dt_limit_ratio_old = 0.8d0
      s% lnT(1:nz) = s% xh_old(s% i_lnT, 1:nz) + 3d-4
      s% lnd(1:nz) = s% xh_old(s% i_lnd, 1:nz) + 2d-4
      s% varcontrol_target = 1d-4
      call ts_run_and_emit('ts_vc_h211')

      ! 3. max_timestep_factor clamp & relabeling Tlim_struc -> Tlim_max_timestep_factor
      call ts_setup_base_star(nz)
      s% use_dt_low_pass_controller = .false.
      s% lnT(1:nz) = s% xh_old(s% i_lnT, 1:nz) + 1d-5
      s% varcontrol_target = 1d-3
      s% max_timestep_factor = 1.2d0
      call ts_run_and_emit('ts_vc_max_tf')

      ! 4. max_timestep_factor_at_high_T
      call ts_setup_base_star(nz)
      s% use_dt_low_pass_controller = .false.
      s% lnT(nz) = 9.5d0 * log(10d0)
      s% xh_old(s% i_lnT, nz) = s% lnT(nz) - 1d-5
      s% lnT_start(nz) = s% xh_old(s% i_lnT, nz)
      s% min_logT_for_max_timestep_factor_at_high_T = 9.0d0
      s% max_timestep_factor_at_high_T = 1.05d0
      s% max_timestep_factor = 1.5d0
      s% varcontrol_target = 1d-3
      call ts_run_and_emit('ts_vc_max_tf_high_t')

      ! 5. min_timestep_factor clamp & relabeling Tlim_struc -> Tlim_min_timestep_factor
      call ts_setup_base_star(nz)
      s% use_dt_low_pass_controller = .false.
      s% lnT(1:nz) = s% xh_old(s% i_lnT, 1:nz) + 5d-3
      s% varcontrol_target = 1d-4
      s% min_timestep_factor = 0.8d0
      call ts_run_and_emit('ts_vc_min_tf')

      ! 6. varcontrol hard max -> retry
      call ts_setup_base_star(nz)
      s% lnT(1:nz) = s% xh_old(s% i_lnT, 1:nz) + 5d-2
      s% varcontrol_target = 1d-4
      s% varcontrol_dt_limit_ratio_hard_max = 5d0
      call ts_run_and_emit('ts_vc_hard_retry')

      ! 7. varcontrol_target < min_allowed_varcontrol_target -> terminate
      call ts_setup_base_star(nz)
      s% varcontrol_target = 1d-8
      s% min_allowed_varcontrol_target = 1d-6
      call ts_run_and_emit('ts_vc_min_allowed_term')

      ! 8. force_timestep overrides max_timestep, timestep_hold, and retry
      call ts_setup_base_star(nz)
      s% force_timestep = 5d10
      s% max_timestep = 1d10
      s% timestep_hold = 20
      s% lnT(1:nz) = s% xh_old(s% i_lnT, 1:nz) + 5d-2
      s% varcontrol_dt_limit_ratio_hard_max = 2d0
      call ts_run_and_emit('ts_ctrl_force_dt')

      ! 9. max_timestep cap
      call ts_setup_base_star(nz)
      s% use_dt_low_pass_controller = .false.
      s% lnT(1:nz) = s% xh_old(s% i_lnT, 1:nz) + 1d-5
      s% max_timestep = 5d11
      call ts_run_and_emit('ts_ctrl_max_dt')

      ! 10. timestep_hold > model_number caps dt_next to dt
      call ts_setup_base_star(nz)
      s% use_dt_low_pass_controller = .false.
      s% lnT(1:nz) = s% xh_old(s% i_lnT, 1:nz) + 1d-5
      s% timestep_hold = 15
      s% model_number = 10
      s% max_timestep_factor = 1.2d0
      call ts_run_and_emit('ts_ctrl_hold')

      ! 11. skip_hard_limit via timestep_hold >= model_number vs never_skip_hard_limits
      call ts_setup_base_star(nz)
      s% timestep_hold = 10
      s% model_number = 10
      s% never_skip_hard_limits = .false.
      s% delta_lgP_hard_limit = 0.05d0
      s% lnPeos(3) = s% lnPeos_start(3) + 0.2d0 * log(10d0)
      call ts_run_and_emit('ts_skip_hold_retry')

      call ts_setup_base_star(nz)
      s% timestep_hold = 10
      s% model_number = 10
      s% never_skip_hard_limits = .true.
      s% delta_lgP_hard_limit = 0.05d0
      s% lnPeos(3) = s% lnPeos_start(3) + 0.2d0 * log(10d0)
      call ts_run_and_emit('ts_never_skip_hard')

      ! 12. skip_hard_limit via relax_hard_limits_after_retry
      call ts_setup_base_star(nz)
      s% relax_hard_limits_after_retry = .true.
      s% model_number_for_last_retry = 10
      s% model_number = 10
      s% delta_lgP_hard_limit = 0.05d0
      s% lnPeos(3) = s% lnPeos_start(3) + 0.2d0 * log(10d0)
      call ts_run_and_emit('ts_skip_relax_retry')

      ! 13. check_solver_iters_timestep_limit (gold tolerances + accretion extra iter)
      call ts_setup_base_star(nz)
      s% using_gold_tolerances = .true.
      s% gold_solver_iters_timestep_limit = 5
      s% used_extra_iter_in_solver_for_accretion = .true.
      s% num_solver_iterations = 10
      call ts_run_and_emit('ts_solver_iters_soft')

      ! 14. check_burn_steps_limit (soft and hard)
      call ts_setup_base_star(nz)
      s% op_split_burn = .true.
      s% op_split_burn_min_T = 1d6
      s% burn_steps_limit = 4
      s% burn_steps_hard_limit = 10
      s% burn_num_iters(6) = 8
      call ts_run_and_emit('ts_burn_steps_soft')

      call ts_setup_base_star(nz)
      s% op_split_burn = .true.
      s% op_split_burn_min_T = 1d6
      s% burn_steps_limit = 4
      s% burn_steps_hard_limit = 10
      s% burn_num_iters(6) = 12
      call ts_run_and_emit('ts_burn_steps_hard')

      ! 15. check_diffusion_steps_limit & check_diffusion_iters_limit
      call ts_setup_base_star(nz)
      s% do_element_diffusion = .true.
      s% diffusion_steps_limit = 4
      s% diffusion_steps_hard_limit = 10
      s% num_diffusion_solver_steps = 8
      call ts_run_and_emit('ts_diff_steps_soft')

      call ts_setup_base_star(nz)
      s% do_element_diffusion = .true.
      s% diffusion_steps_limit = 4
      s% diffusion_steps_hard_limit = 10
      s% num_diffusion_solver_steps = 12
      call ts_run_and_emit('ts_diff_steps_hard')

      call ts_setup_base_star(nz)
      s% do_element_diffusion = .true.
      s% diffusion_iters_limit = 5
      s% diffusion_iters_hard_limit = 12
      s% num_diffusion_solver_iters = 9
      call ts_run_and_emit('ts_diff_iters_soft')

      call ts_setup_base_star(nz)
      s% do_element_diffusion = .true.
      s% diffusion_iters_limit = 5
      s% diffusion_iters_hard_limit = 12
      s% num_diffusion_solver_iters = 15
      call ts_run_and_emit('ts_diff_iters_hard')

      ! 16. check_dX (single species, Z, mix_bdy_q skip, D_mix skip, high-T, hard)
      call ts_setup_base_star(nz)
      s% dX_limit_species(1) = 'c12'
      s% dX_limit(1) = 0.01d0
      s% dX_hard_limit(1) = 0.1d0
      s% dX_limit_min_X(1) = 1d-4
      s% dX_decreases_only(4) = .false.
      s% xa(4, 4) = s% xa_old(4, 4) + 0.025d0
      call ts_run_and_emit('ts_dx_soft')

      call ts_setup_base_star(nz)
      s% dX_limit_species(1) = 'Z'
      s% dX_limit(1) = 0.01d0
      s% dX_hard_limit(1) = 0.05d0
      s% dX_limit_min_X(1) = 1d-4
      s% dX_decreases_only(6) = .true.
      s% xa_old(6, 5) = 0.15d0
      s% xa(6, 5) = 0.08d0
      call ts_run_and_emit('ts_dx_hard')

      call ts_setup_base_star(nz)
      s% dX_limit_species(1) = 'o16'
      s% dX_div_X_limit(1) = 0.1d0
      s% dX_div_X_hard_limit(1) = 0.5d0
      s% dX_div_X_limit_min_X(1) = 1d-4
      s% dX_mix_dist_limit = 0.1d0
      s% num_mix_boundaries = 2
      s% mix_bdy_q(1) = s% q(3)
      s% mix_bdy_loc(1) = 3
      s% mix_bdy_q(2) = 0d0
      s% mix_bdy_loc(2) = nz
      s% D_mix(2) = 1d10
      s% xa(6, 2) = s% xa_old(6, 2) * 0.5d0
      s% xa(6, 3) = s% xa_old(6, 3) * 0.5d0
      s% xa(6, 6) = s% xa_old(6, 6) * 0.8d0
      call ts_run_and_emit('ts_dx_div_x_soft')

      call ts_setup_base_star(nz)
      s% dX_limit_species(1) = 'o16'
      s% dX_div_X_limit(1) = 0.1d0
      s% dX_div_X_hard_limit(1) = 0.4d0
      s% dX_div_X_limit_min_X(1) = 1d-4
      s% dX_div_X_at_high_T_limit_lgT_min(1) = 6.5d0
      s% dX_div_X_at_high_T_limit(1) = 0.05d0
      s% dX_div_X_at_high_T_hard_limit(1) = 0.3d0
      s% xa(6, 6) = s% xa_old(6, 6) * 0.6d0
      call ts_run_and_emit('ts_dx_div_x_hard')

      ! 17. check_dL_div_L (soft and hard)
      call ts_setup_base_star(nz)
      s% dL_div_L_limit_min_L = 0.5d0
      s% dL_div_L_limit = 0.1d0
      s% dL_div_L_hard_limit = 0.5d0
      s% L(4) = s% L_start(4) * 1.25d0
      call ts_run_and_emit('ts_dl_div_l_soft')

      call ts_setup_base_star(nz)
      s% dL_div_L_limit_min_L = 0.5d0
      s% dL_div_L_limit = 0.1d0
      s% dL_div_L_hard_limit = 0.3d0
      s% L(4) = s% L_start(4) * 1.8d0
      call ts_run_and_emit('ts_dl_div_l_hard')

      ! 18-22. check_dlg{P,Rho,T,E,R}_change (soft and hard)
      call ts_setup_base_star(nz)
      s% delta_lgP_limit = 0.05d0
      s% delta_lgP_hard_limit = 0.2d0
      s% lnPeos(4) = s% lnPeos_start(4) + 0.12d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_p_soft')

      call ts_setup_base_star(nz)
      s% delta_lgP_limit = 0.05d0
      s% delta_lgP_hard_limit = 0.2d0
      s% lnPeos(4) = s% lnPeos_start(4) + 0.25d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_p_hard')

      call ts_setup_base_star(nz)
      s% delta_lgRho_limit = 0.05d0
      s% delta_lgRho_hard_limit = 0.2d0
      s% lnd(4) = s% lnd_start(4) - 0.11d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_rho_soft')

      call ts_setup_base_star(nz)
      s% delta_lgRho_limit = 0.05d0
      s% delta_lgRho_hard_limit = 0.2d0
      s% lnd(4) = s% lnd_start(4) - 0.25d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_rho_hard')

      call ts_setup_base_star(nz)
      s% delta_lgT_limit = 0.04d0
      s% delta_lgT_hard_limit = 0.2d0
      s% lnT(5) = s% lnT_start(5) + 0.10d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_t_soft')

      call ts_setup_base_star(nz)
      s% delta_lgT_limit = 0.04d0
      s% delta_lgT_hard_limit = 0.2d0
      s% lnT(5) = s% lnT_start(5) + 0.25d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_t_hard')

      call ts_setup_base_star(nz)
      s% delta_lgE_limit = 0.05d0
      s% delta_lgE_hard_limit = 0.2d0
      s% energy(5) = s% energy_start(5) * 1.3d0
      call ts_run_and_emit('ts_dlg_e_soft')

      call ts_setup_base_star(nz)
      s% delta_lgE_limit = 0.05d0
      s% delta_lgE_hard_limit = 0.2d0
      s% energy(5) = s% energy_start(5) * 2.5d0
      call ts_run_and_emit('ts_dlg_e_hard')

      call ts_setup_base_star(nz)
      s% delta_lgR_limit = 0.04d0
      s% delta_lgR_hard_limit = 0.2d0
      s% lnR(3) = s% lnR_start(3) + 0.09d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_r_soft')

      call ts_setup_base_star(nz)
      s% delta_lgR_limit = 0.04d0
      s% delta_lgR_hard_limit = 0.2d0
      s% lnR(3) = s% lnR_start(3) + 0.25d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_r_hard')

      ! 23. check_lgL_nuc_cat_change
      call ts_setup_base_star(nz)
      s% delta_lgL_nuc_cat_limit = 0.5d0
      s% delta_lgL_nuc_cat_hard_limit = 2.0d0
      s% lgL_nuc_cat_burn_min = -5.0d0
      s% eps_nuc_categories(ipp, 6) = 100d0 * Lsun / s% dm(6)
      s% eps_nuc(6) = s% eps_nuc_categories(ipp, 6)
      s% luminosity_by_category_start(ipp, 1:6) = 1d0 * Lsun
      call ts_run_and_emit('ts_lgl_nuc_cat_soft')

      call ts_setup_base_star(nz)
      s% delta_lgL_nuc_cat_limit = 0.5d0
      s% delta_lgL_nuc_cat_hard_limit = 1.5d0
      s% lgL_nuc_cat_burn_min = -5.0d0
      s% eps_nuc_categories(icno, 6) = 200d0 * Lsun / s% dm(6)
      s% eps_nuc(6) = s% eps_nuc_categories(icno, 6)
      s% luminosity_by_category_start(icno, 1:6) = 1d0 * Lsun
      call ts_run_and_emit('ts_lgl_nuc_cat_hard')

      ! 24-25. check_lgL_H/He/z/power_photo/nuc_change
      call ts_setup_base_star(nz)
      s% delta_lgL_H_limit = 0.1d0
      s% delta_lgL_H_hard_limit = 1.0d0
      s% lgL_H_burn_min = -2.0d0
      s% power_h_burn_old = 1d0
      s% eps_nuc_categories(ipp, 7) = 3d0 * Lsun / s% dm(7)
      s% eps_nuc(7) = s% eps_nuc_categories(ipp, 7)
      call ts_run_and_emit('ts_lgl_h_soft')

      call ts_setup_base_star(nz)
      s% delta_lgL_H_limit = 0.1d0
      s% delta_lgL_H_hard_limit = 1.0d0
      s% lgL_H_burn_min = -2.0d0
      s% lgL_H_drop_factor = 2.0d0
      s% power_h_burn_old = 10d0
      s% eps_nuc_categories(ipp, 7) = 2d0 * Lsun / s% dm(7)
      s% eps_nuc(7) = s% eps_nuc_categories(ipp, 7)
      call ts_run_and_emit('ts_lgl_h_drop')

      call ts_setup_base_star(nz)
      s% delta_lgL_H_limit = 0.1d0
      s% delta_lgL_H_hard_limit = 0.3d0
      s% lgL_H_burn_min = -2.0d0
      s% power_h_burn_old = 1d0
      s% eps_nuc_categories(ipp, 7) = 5d0 * Lsun / s% dm(7)
      s% eps_nuc(7) = s% eps_nuc_categories(ipp, 7)
      call ts_run_and_emit('ts_lgl_h_hard')

      call ts_setup_base_star(nz)
      s% delta_lgL_He_limit = 0.1d0
      s% delta_lgL_He_hard_limit = 1.0d0
      s% lgL_He_burn_min = -2.0d0
      s% power_he_burn_old = 1d0
      s% eps_nuc_categories(i3alf, 7) = 3d0 * Lsun / s% dm(7)
      s% eps_nuc(7) = s% eps_nuc_categories(i3alf, 7)
      call ts_run_and_emit('ts_lgl_he_soft')

      call ts_setup_base_star(nz)
      s% delta_lgL_z_limit = 0.1d0
      s% delta_lgL_z_hard_limit = 1.0d0
      s% lgL_z_burn_min = -2.0d0
      s% power_z_burn_old = 1d0
      s% eps_nuc_categories(i_burn_c, 7) = 3d0 * Lsun / s% dm(7)
      s% eps_nuc(7) = s% eps_nuc_categories(i_burn_c, 7)
      call ts_run_and_emit('ts_lgl_z_soft')

      call ts_setup_base_star(nz)
      s% min_lgT_for_lgL_power_photo_limit = 6.0d0
      s% delta_lgL_power_photo_limit = 0.1d0
      s% delta_lgL_power_photo_hard_limit = 1.0d0
      s% lgL_power_photo_burn_min = -2.0d0
      s% power_photo_old = 1d0
      s% eps_nuc_categories(iphoto, 7) = 3d0 * Lsun / s% dm(7)
      s% eps_nuc(7) = s% eps_nuc_categories(iphoto, 7)
      call ts_run_and_emit('ts_lgl_photo_soft')

      call ts_setup_base_star(nz)
      s% max_lgT_for_lgL_nuc_limit = 10.0d0
      s% delta_lgL_nuc_limit = 0.1d0
      s% delta_lgL_nuc_hard_limit = 1.0d0
      s% lgL_nuc_burn_min = -2.0d0
      s% power_nuc_burn_old = 1d0
      s% eps_nuc_categories(ipp, 7) = 3d0 * Lsun / s% dm(7)
      s% eps_nuc(7) = s% eps_nuc_categories(ipp, 7)
      call ts_run_and_emit('ts_lgl_nuc_soft')

      ! 26. check_dlgTeff_change
      call ts_setup_base_star(nz)
      s% delta_lgTeff_limit = 0.01d0
      s% delta_lgTeff_hard_limit = 0.1d0
      s% Teff = s% Teff_old * 1.06d0
      call ts_run_and_emit('ts_dlg_teff_soft')

      call ts_setup_base_star(nz)
      s% delta_lgTeff_limit = 0.01d0
      s% delta_lgTeff_hard_limit = 0.05d0
      s% Teff = s% Teff_old * 1.3d0
      call ts_run_and_emit('ts_dlg_teff_hard')

      ! 27. center Rho, T, P
      call ts_setup_base_star(nz)
      s% delta_lgRho_cntr_limit = 0.02d0
      s% delta_lgRho_cntr_hard_limit = 0.2d0
      s% lnd(nz) = s% lnd_start(nz) + 0.05d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_rho_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_lgT_cntr_limit = 0.02d0
      s% delta_lgT_cntr_hard_limit = 0.2d0
      s% delta_lgT_cntr_limit_only_after_near_zams = .false.
      s% lnT(nz) = s% lnT_start(nz) + 0.05d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_t_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_lgT_cntr_limit = 0.02d0
      s% delta_lgT_cntr_hard_limit = 0.2d0
      s% delta_lgT_cntr_limit_only_after_near_zams = .true.
      s% Lnuc_div_L_zams_limit = 0.5d0
      s% lnT(nz) = s% lnT_start(nz) + 0.05d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_t_cntr_zams')

      call ts_setup_base_star(nz)
      s% delta_lgP_cntr_limit = 0.02d0
      s% delta_lgP_cntr_hard_limit = 0.2d0
      s% lnPeos(nz) = s% lnPeos_start(nz) + 0.05d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_p_cntr_soft')

      ! 28. check_dlgT_max_change & check_dlgT_max_at_high_T_change
      call ts_setup_base_star(nz)
      s% delta_lgT_max_limit_lgT_min = 6.0d0
      s% delta_lgT_max_limit_only_after_near_zams = .false.
      s% delta_lgT_max_limit = 0.02d0
      s% delta_lgT_max_hard_limit = 0.2d0
      s% lnT(nz) = s% lnT_start(nz) + 0.05d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_t_max_soft')

      call ts_setup_base_star(nz)
      s% delta_lgT_max_at_high_T_limit_lgT_min = 6.0d0
      s% delta_lgT_max_at_high_T_limit = 0.02d0
      s% delta_lgT_max_at_high_T_hard_limit = 0.2d0
      s% lnT(nz) = s% lnT_start(nz) + 0.05d0 * log(10d0)
      call ts_run_and_emit('ts_dlg_t_max_high_t_soft')

      ! 29. check_dYe_highT_change
      call ts_setup_base_star(nz)
      s% minT_for_highT_Ye_limit = 1d6
      s% delta_Ye_highT_limit = 0.01d0
      s% delta_Ye_highT_hard_limit = 0.1d0
      s% ye(nz) = s% ye_start(nz) - 0.03d0
      call ts_run_and_emit('ts_dye_hight_soft')

      call ts_setup_base_star(nz)
      s% minT_for_highT_Ye_limit = 1d6
      s% delta_Ye_highT_limit = 0.01d0
      s% delta_Ye_highT_hard_limit = 0.05d0
      s% ye(nz) = s% ye_start(nz) - 0.08d0
      call ts_run_and_emit('ts_dye_hight_hard')

      ! 30. check_dlog_eps_nuc_change
      call ts_setup_base_star(nz)
      s% delta_log_eps_nuc_limit = 0.5d0
      s% delta_log_eps_nuc_hard_limit = 2.0d0
      s% eps_nuc_start(4) = 10d0
      s% eps_nuc(4) = 1000d0
      s% num_conv_boundaries = 1
      s% conv_bdy_loc(1) = 2
      call ts_run_and_emit('ts_dlog_eps_nuc_soft')

      call ts_setup_base_star(nz)
      s% delta_log_eps_nuc_limit = 0.5d0
      s% delta_log_eps_nuc_hard_limit = 1.5d0
      s% eps_nuc_start(4) = 10d0
      s% eps_nuc(4) = 1000d0
      call ts_run_and_emit('ts_dlog_eps_nuc_hard')

      ! 31. check_dX_div_X_cntr
      call ts_setup_base_star(nz)
      s% delta_dX_div_X_cntr_min = 1d-4
      s% delta_dX_div_X_cntr_max = 0.9d0
      s% delta_dX_div_X_cntr_limit = 0.05d0
      s% delta_dX_div_X_cntr_hard_limit = 0.5d0
      s% delta_dX_div_X_drop_only = .true.
      s% xa(1, nz) = s% xa_old(1, nz) * 0.85d0
      call ts_run_and_emit('ts_dx_div_x_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_dX_div_X_cntr_min = 1d-4
      s% delta_dX_div_X_cntr_max = 0.9d0
      s% delta_dX_div_X_cntr_limit = 0.05d0
      s% delta_dX_div_X_cntr_hard_limit = 0.2d0
      s% xa(1, nz) = s% xa_old(1, nz) * 0.70d0
      call ts_run_and_emit('ts_dx_div_x_cntr_hard')

      ! 32. check_lg_X{H,He,C,Ne,O}_cntr
      call ts_setup_base_star(nz)
      s% delta_lg_XH_cntr_limit = 0.02d0
      s% delta_lg_XH_cntr_hard_limit = 0.2d0
      s% delta_lg_XH_cntr_min = -6d0
      s% delta_lg_XH_cntr_max = 0d0
      s% xa(1, nz) = s% xa_old(1, nz) * 0.85d0
      call ts_run_and_emit('ts_lg_xh_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_lg_XHe_cntr_limit = 0.02d0
      s% delta_lg_XHe_cntr_hard_limit = 0.2d0
      s% delta_lg_XHe_cntr_min = -6d0
      s% delta_lg_XHe_cntr_max = 0d0
      s% xa(1, nz) = 0.1d0
      s% xa_old(1, nz) = 0.1d0
      s% xa_old(3, nz) = 0.8d0
      s% xa(3, nz) = 0.65d0
      call ts_run_and_emit('ts_lg_xhe_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_lg_XC_cntr_limit = 0.02d0
      s% delta_lg_XC_cntr_hard_limit = 0.2d0
      s% delta_lg_XC_cntr_min = -6d0
      s% delta_lg_XC_cntr_max = 0d0
      s% xa(1, nz) = 0.01d0; s% xa(3, nz) = 0.1d0
      s% xa_old(1, nz) = 0.01d0; s% xa_old(3, nz) = 0.1d0
      s% xa_old(4, nz) = 0.6d0
      s% xa(4, nz) = 0.5d0
      call ts_run_and_emit('ts_lg_xc_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_lg_XNe_cntr_limit = 0.02d0
      s% delta_lg_XNe_cntr_hard_limit = 0.2d0
      s% delta_lg_XNe_cntr_min = -6d0
      s% delta_lg_XNe_cntr_max = 0d0
      s% xa(1, nz) = 0.01d0; s% xa(3, nz) = 0.02d0; s% xa(4, nz) = 0.05d0
      s% xa_old(1, nz) = 0.01d0; s% xa_old(3, nz) = 0.02d0; s% xa_old(4, nz) = 0.05d0
      s% xa_old(7, nz) = 0.5d0
      s% xa(7, nz) = 0.4d0
      call ts_run_and_emit('ts_lg_xne_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_lg_XO_cntr_limit = 0.02d0
      s% delta_lg_XO_cntr_hard_limit = 0.2d0
      s% delta_lg_XO_cntr_min = -6d0
      s% delta_lg_XO_cntr_max = 0d0
      s% xa(1, nz) = 0.01d0; s% xa(3, nz) = 0.02d0; s% xa(4, nz) = 0.05d0
      s% xa_old(1, nz) = 0.01d0; s% xa_old(3, nz) = 0.02d0; s% xa_old(4, nz) = 0.05d0
      s% xa_old(6, nz) = 0.6d0
      s% xa(6, nz) = 0.5d0
      call ts_run_and_emit('ts_lg_xo_cntr_soft')

      ! 33. check_X{H,He,C,Ne,O}_cntr
      call ts_setup_base_star(nz)
      s% delta_XH_cntr_limit = 0.02d0
      s% delta_XH_cntr_hard_limit = 0.2d0
      s% xa(1, nz) = s% xa_old(1, nz) - 0.05d0
      call ts_run_and_emit('ts_xh_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_XHe_cntr_limit = 0.02d0
      s% delta_XHe_cntr_hard_limit = 0.2d0
      s% xa(3, nz) = s% xa_old(3, nz) - 0.05d0
      call ts_run_and_emit('ts_xhe_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_XC_cntr_limit = 0.001d0
      s% delta_XC_cntr_hard_limit = 0.05d0
      s% xa(4, nz) = s% xa_old(4, nz) - 0.003d0
      call ts_run_and_emit('ts_xc_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_XNe_cntr_limit = 0.0005d0
      s% delta_XNe_cntr_hard_limit = 0.05d0
      s% xa(7, nz) = s% xa_old(7, nz) - 0.0012d0
      call ts_run_and_emit('ts_xne_cntr_soft')

      call ts_setup_base_star(nz)
      s% delta_XO_cntr_limit = 0.002d0
      s% delta_XO_cntr_hard_limit = 0.05d0
      s% xa(6, nz) = s% xa_old(6, nz) - 0.005d0
      call ts_run_and_emit('ts_xo_cntr_soft')

      ! 34. check_delta_mstar
      call ts_setup_base_star(nz)
      s% delta_lg_star_mass_limit = 0.01d0
      s% delta_lg_star_mass_hard_limit = 0.1d0
      s% mstar = s% mstar_old * 0.94d0
      call ts_run_and_emit('ts_delta_mstar_soft')

      call ts_setup_base_star(nz)
      s% delta_lg_star_mass_limit = 0.01d0
      s% delta_lg_star_mass_hard_limit = 0.05d0
      s% mstar = s% mstar_old * 0.80d0
      call ts_run_and_emit('ts_delta_mstar_hard')

      ! 35. check_delta_mdot
      call ts_setup_base_star(nz)
      s% delta_mdot_atol = 1d-6
      s% delta_mdot_rtol = 0.1d0
      s% delta_mdot_limit = 0.5d0
      s% delta_mdot_hard_limit = 3.0d0
      s% mstar_dot_old = -1d-5 * Msun / secyer
      s% mstar_dot = -1.5d-5 * Msun / secyer
      call ts_run_and_emit('ts_delta_mdot_soft')

      call ts_setup_base_star(nz)
      s% delta_mdot_atol = 1d-6
      s% delta_mdot_rtol = 0.1d0
      s% delta_mdot_limit = 0.5d0
      s% delta_mdot_hard_limit = 2.0d0
      s% mstar_dot_old = -1d-5 * Msun / secyer
      s% mstar_dot = -3d-5 * Msun / secyer
      call ts_run_and_emit('ts_delta_mdot_hard')

      ! 36. check_adjust_J_q
      call ts_setup_base_star(nz)
      s% rotation_flag = .true.
      s% do_adjust_J_lost = .true.
      s% mstar_dot = -1d-5 * Msun / secyer
      s% mstar_dot_old = s% mstar_dot
      s% adjust_J_q_limit = 0.99d0
      s% adjust_J_q_hard_limit = 0.90d0
      s% adjust_J_q = 0.96d0
      call ts_run_and_emit('ts_adjust_j_q_soft')

      call ts_setup_base_star(nz)
      s% rotation_flag = .true.
      s% do_adjust_J_lost = .true.
      s% mstar_dot = -1d-5 * Msun / secyer
      s% mstar_dot_old = s% mstar_dot
      s% adjust_J_q_limit = 0.99d0
      s% adjust_J_q_hard_limit = 0.95d0
      s% adjust_J_q = 0.92d0
      call ts_run_and_emit('ts_adjust_j_q_hard')

      ! 37. check_delta_lgL
      call ts_setup_base_star(nz)
      s% delta_lgL_limit_L_min = 0.1d0
      s% delta_lgL_limit = 0.05d0
      s% delta_lgL_hard_limit = 0.3d0
      s% L(1) = s% L_surf_old * Lsun * 1.4d0
      call ts_run_and_emit('ts_delta_lgl_soft')

      call ts_setup_base_star(nz)
      s% delta_lgL_limit_L_min = 0.1d0
      s% delta_lgL_limit = 0.05d0
      s% delta_lgL_hard_limit = 0.2d0
      s% L(1) = s% L_surf_old * Lsun * 2.0d0
      call ts_run_and_emit('ts_delta_lgl_hard')

      ! 38. check_dt_div_dt_cell_collapse
      call ts_setup_base_star(nz)
      s% v_flag = .true.
      s% dt_div_dt_cell_collapse_limit = 0.1d0
      s% dt_div_dt_cell_collapse_hard_limit = 0.5d0
      s% dt = 10d0
      s% r(5) = 1d10; s% r(6) = 9.9d9
      s% v(5) = -1d6; s% v(6) = 1d6
      call ts_run_and_emit('ts_dt_cell_collapse_soft')

      call ts_setup_base_star(nz)
      s% v_flag = .true.
      s% dt_div_dt_cell_collapse_limit = 0.1d0
      s% dt_div_dt_cell_collapse_hard_limit = 0.3d0
      s% dt = 1d4
      s% r(5) = 1d10; s% r(6) = 9.9d9
      s% v(5) = -1d6; s% v(6) = 1d6
      call ts_run_and_emit('ts_dt_cell_collapse_hard')

      ! 39. check_dt_div_min_dr_div_cs (v_flag and u_flag)
      call ts_setup_base_star(nz)
      s% v_flag = .true.
      s% dt_div_min_dr_div_cs_limit = 0.5d0
      s% dt_div_min_dr_div_cs_hard_limit = 5.0d0
      s% dt = 1d3
      s% r(4) = 2d10; s% r(5) = 1.5d10
      s% csound(4) = 1d7
      call ts_run_and_emit('ts_dt_min_dr_cs_v_soft')

      call ts_setup_base_star(nz)
      s% u_flag = .true.
      s% dt_div_min_dr_div_cs_limit = 0.5d0
      s% dt_div_min_dr_div_cs_hard_limit = 5.0d0
      s% dt = 1d3
      s% r(4) = 2d10; s% r(5) = 1.5d10
      s% abs_du_plus_cs(4) = 1.2d7
      call ts_run_and_emit('ts_dt_min_dr_cs_u_soft')

      call ts_setup_base_star(nz)
      s% v_flag = .true.
      s% dt_div_min_dr_div_cs_limit = 0.5d0
      s% dt_div_min_dr_div_cs_hard_limit = 1.5d0
      s% dt = 1d3
      s% r(4) = 2d10; s% r(5) = 1.5d10
      s% csound(4) = 1d7
      call ts_run_and_emit('ts_dt_min_dr_cs_hard')

      ! 40. check_delta_HR
      call ts_setup_base_star(nz)
      s% delta_HR_limit = 0.02d0
      s% delta_HR_hard_limit = 0.2d0
      s% delta_HR_ds_L = 1.0d0
      s% delta_HR_ds_Teff = 2.0d0
      s% L_phot = s% L_phot_old * 1.1d0
      s% Teff = s% Teff_old * 1.04d0
      call ts_run_and_emit('ts_delta_hr_soft')

      call ts_setup_base_star(nz)
      s% delta_HR_limit = 0.02d0
      s% delta_HR_hard_limit = 0.1d0
      s% delta_HR_ds_L = 1.0d0
      s% delta_HR_ds_Teff = 2.0d0
      s% L_phot = s% L_phot_old * 1.5d0
      s% Teff = s% Teff_old * 1.2d0
      call ts_run_and_emit('ts_delta_hr_hard')

      ! 41. check_rel_error_in_energy
      call ts_setup_base_star(nz)
      s% limit_for_rel_error_in_energy_conservation = 1d-4
      s% hard_limit_for_rel_error_in_energy_conservation = 1d-2
      s% error_in_energy_conservation = 5d44
      s% total_energy_end = -1d48
      call ts_run_and_emit('ts_rel_err_energy_soft')

      call ts_setup_base_star(nz)
      s% limit_for_rel_error_in_energy_conservation = 1d-4
      s% hard_limit_for_rel_error_in_energy_conservation = 1d-3
      s% error_in_energy_conservation = 2d45
      s% total_energy_end = -1d48
      call ts_run_and_emit('ts_rel_err_energy_hard')

      ! 42. check_dX_nuc_drop (soft, high_T, hard)
      call ts_setup_base_star(nz)
      s% dX_nuc_drop_limit = 0.01d0
      s% dX_nuc_drop_hard_limit = 0.1d0
      s% dX_nuc_drop_min_X_limit = 1d-4
      s% dX_nuc_drop_max_A_limit = 20d0
      s% dX_nuc_drop_min_yrs_for_dt = 1d-3
      s% dt = 1d2 * secyer
      s% dxdt_nuc(4, 7) = -0.03d0 / s% dt
      s% xa_old(4, 7) = 0.05d0
      s% xa(4, 7) = 0.02d0
      s% sig(7) = 1d20
      call ts_run_and_emit('ts_dx_nuc_drop_soft')

      call ts_setup_base_star(nz)
      s% dX_nuc_drop_limit = 0.05d0
      s% dX_nuc_drop_limit_at_high_T = 0.005d0
      s% dX_nuc_drop_hard_limit = 0.1d0
      s% dX_nuc_drop_min_X_limit = 1d-4
      s% dX_nuc_drop_max_A_limit = 20d0
      s% dX_nuc_drop_min_yrs_for_dt = 1d-3
      s% dt = 1d2 * secyer
      s% lnT(nz) = 9.5d0 * log(10d0)
      s% xh_old(s% i_lnT, nz) = s% lnT(nz)
      s% lnT_start(nz) = s% lnT(nz)
      s% dxdt_nuc(4, 7) = -0.02d0 / s% dt
      s% xa_old(4, 7) = 0.05d0
      s% xa(4, 7) = 0.03d0
      call ts_run_and_emit('ts_dx_nuc_drop_high_t')

      call ts_setup_base_star(nz)
      s% dX_nuc_drop_limit = 0.01d0
      s% dX_nuc_drop_hard_limit = 0.04d0
      s% dX_nuc_drop_min_X_limit = 1d-4
      s% dX_nuc_drop_max_A_limit = 20d0
      s% dX_nuc_drop_min_yrs_for_dt = 1d-3
      s% dt = 1d2 * secyer
      s% dxdt_nuc(4, 7) = -0.08d0 / s% dt
      s% xa_old(4, 7) = 0.10d0
      s% xa(4, 7) = 0.02d0
      call ts_run_and_emit('ts_dx_nuc_drop_hard')

   end subroutine emit_timestep_cases

   subroutine ts_setup_base_star(nz)
      use const_def, only: msun, rsun, lsun, no_mixing
      integer, intent(in) :: nz
      integer :: k
      real(dp) :: qq, dq_val
      real(dp), parameter :: xa0(8) = [0.70d0, 1d-5, 0.28d0, 0.005d0, 0.002d0, 0.01d0, 0.002d0, 0.001d0 - 1d-5]

      call reset_star(nz)
      if (.not. associated(s% mix_bdy_q)) allocate(s% mix_bdy_q(NZ_MAX))
      if (.not. associated(s% mix_bdy_loc)) allocate(s% mix_bdy_loc(NZ_MAX))
      if (.not. associated(s% conv_bdy_loc)) allocate(s% conv_bdy_loc(NZ_MAX))
      s% mix_bdy_q(:) = 0d0
      s% mix_bdy_loc(:) = 0
      s% conv_bdy_loc(:) = 0
      s% doing_first_model_of_run = .false.
      s% doing_relax = .false.
      s% model_number = 10
      s% dt = 1d12
      s% dt_old = 1d12
      s% dt_next = 1d12
      s% dt_limit_ratio = 0d0
      s% dt_limit_ratio_old = 1d0
      s% use_dt_low_pass_controller = .false.
      s% varcontrol_target = 1d-4
      s% mstar = 2d0 * msun
      s% mstar_old = 2d0 * msun
      s% xmstar = 2d0 * msun
      s% M_center = 0d0
      s% Teff = 5777d0
      s% Teff_old = 5777d0
      s% total_energy_end = -1d48
      s% error_in_energy_conservation = 0d0
      s% mstar_dot = 0d0
      s% mstar_dot_old = 0d0
      s% adjust_J_q = 1d0
      s% r_center = 0d0
      s% v_center = 0d0
      s% num_mix_boundaries = 0
      s% num_conv_boundaries = 0
      s% power_h_burn_old = -1d0
      s% power_he_burn_old = -1d0
      s% power_z_burn_old = -1d0
      s% power_photo_old = -1d0
      s% power_nuc_burn_old = -1d0
      s% eps_nuc_categories(:,:) = 0d0
      s% luminosity_by_category_start(:,:) = 0d0
      s% dxdt_nuc(:,:) = 0d0
      s% burn_num_iters(:) = 0
      s% burn_avg_epsnuc(:) = 0d0
      s% result_reason = 0
      s% dt_why_count(:) = 0
      s% dt_why_retry_count(:) = 0

      dq_val = 1d0 / dble(nz)
      qq = 1d0
      do k = 1, nz
         s% dq(k) = dq_val
         s% dm(k) = s% xmstar * dq_val
         s% q(k) = qq
         s% m(k) = s% xmstar * qq
         qq = qq - dq_val
         s% lnd(k) = log(1d-7) + dble(k-1) * 2.5d0
         s% lnd_start(k) = s% lnd(k)
         s% xh_old(s% i_lnd, k) = s% lnd(k)
         s% lnT(k) = log(6d3) + dble(k-1) * 1.1d0
         s% lnT_start(k) = s% lnT(k)
         s% xh_old(s% i_lnT, k) = s% lnT(k)
         s% lnR(k) = log(rsun) - dble(k-1) * 0.35d0
         s% lnR_start(k) = s% lnR(k)
         s% xh_old(s% i_lnR, k) = s% lnR(k)
         s% r(k) = exp(s% lnR(k))
         s% lnPeos(k) = log(1d4) + dble(k-1) * 3.5d0
         s% lnPeos_start(k) = s% lnPeos(k)
         s% lnE(k) = 30d0 + dble(k-1) * 0.5d0
         s% energy(k) = exp(s% lnE(k))
         s% energy_start(k) = s% energy(k)
         s% L(k) = 1d33 + dble(k-1) * 1d32
         s% L_start(k) = s% L(k)
         s% ye(k) = 0.85d0
         s% ye_start(k) = 0.85d0
         s% eps_nuc(k) = 0d0
         s% eps_nuc_start(k) = 0d0
         s% eps_nuc_neu_total(k) = 0d0
         s% non_nuc_neu(k) = 0d0
         s% sig(k) = 0d0
         s% D_mix(k) = 0d0
         s% mixing_type(k) = no_mixing
         s% scale_height(k) = 1d9
         s% csound(k) = 1d7
         s% v(k) = 0d0
         s% v_start(k) = 0d0
         s% u(k) = 0d0
         s% u_start(k) = 0d0
         s% abs_du_div_cs(k) = 1d99
         s% abs_du_plus_cs(k) = 1d99
         s% xa(1:NSP, k) = xa0(1:NSP)
         s% xa_old(1:NSP, k) = xa0(1:NSP)
      end do
      s% L_surf = s% L(1) / lsun
      s% L_surf_old = s% L_surf
      s% L_phot = s% L_surf
      s% L_phot_old = s% L_surf
   end subroutine ts_setup_base_star

   subroutine ts_run_and_emit(cid)
      use const_def, only: ln10, lsun, secyer
      use chem_def, only: num_categories, ipp, icno, i3alf, iphoto
      use star_utils, only: set_luminosity_by_category
      use timestep, only: timestep_controller
      character(len=*), intent(in) :: cid
      integer :: k, j, nz, act
      real(dp) :: max_dt_arg, max_yr

      nz = s% nz
      do k = 1, nz
         s% xh(s% i_lnd, k) = s% lnd(k)
         s% xh(s% i_lnT, k) = s% lnT(k)
         s% xh(s% i_lnR, k) = s% lnR(k)
         s% T(k) = exp(s% lnT(k))
         s% T_start(k) = exp(s% lnT_start(k))
      end do
      s% X(nz) = s% xa(1, nz)
      s% log_max_temperature = maxval(s% lnT(1:nz)) / ln10
      s% L_surf = s% L(1) / lsun
      call set_luminosity_by_category(s)

      do j = 1, num_categories
         s% L_by_category(j) = dot_product(s% dm(1:nz), s% eps_nuc_categories(j, 1:nz)) / lsun
      end do
      if (s% eps_nuc_factor == 0d0) then
         s% power_nuc_burn = 0d0; s% power_h_burn = 0d0; s% power_he_burn = 0d0
         s% power_z_burn = 0d0; s% power_photo = 0d0
      else
         s% power_nuc_burn = dot_product(s% dm(1:nz), s% eps_nuc(1:nz)) / lsun
         s% power_h_burn = s% L_by_category(ipp) + s% L_by_category(icno)
         s% power_he_burn = s% L_by_category(i3alf)
         s% power_z_burn = s% power_nuc_burn - (s% power_h_burn + s% power_he_burn)
         s% power_photo = s% L_by_category(iphoto)
      end if
      s% L_nuc_burn_total = s% power_nuc_burn

      call ts_emit_inputs(cid)

      if (s% max_years_for_timestep > 0d0) then
         max_yr = secyer * s% max_years_for_timestep
         if (s% max_timestep > 0d0 .and. s% max_timestep < max_yr) then
            max_dt_arg = s% max_timestep
         else
            max_dt_arg = max_yr
         end if
      else
         max_dt_arg = s% max_timestep
      end if

      act = timestep_controller(s, max_dt_arg)

      call emit_int(cid, 'out', 'action', act)
      call emit_int(cid, 'out', 'why_Tlim', s% why_Tlim)
      call emit_int(cid, 'out', 'result_reason', s% result_reason)
      call emit_real(cid, 'out', 'dt_next', s% dt_next)
      call emit_real(cid, 'out', 'dt_limit_ratio', s% dt_limit_ratio)
      if (s% why_Tlim > 0) then
         call emit_int(cid, 'out', 'dt_why_count', s% dt_why_count(s% why_Tlim))
         call emit_int(cid, 'out', 'dt_why_retry_count', s% dt_why_retry_count(s% why_Tlim))
      else
         call emit_int(cid, 'out', 'dt_why_count', 0)
         call emit_int(cid, 'out', 'dt_why_retry_count', 0)
      end if
   end subroutine ts_run_and_emit

   subroutine ts_emit_inputs(cid)
      use chem_def, only: ipp, icno, i3alf, i_burn_c, iphoto
      character(len=*), intent(in) :: cid
      integer :: k, j, nz

      nz = s% nz
      call emit_int(cid, 'in', 'nz', nz)
      do j = 1, NSP
         call emit_int(cid, 'in', idx1('chem_id', j), s% chem_id(j))
      end do
      call emit_bool(cid, 'in', 'doing_first_model_of_run', s% doing_first_model_of_run)
      call emit_bool(cid, 'in', 'doing_relax', s% doing_relax)
      call emit_bool(cid, 'in', 'rotation_flag', s% rotation_flag)
      call emit_bool(cid, 'in', 'v_flag', s% v_flag)
      call emit_bool(cid, 'in', 'u_flag', s% u_flag)
      call emit_bool(cid, 'in', 'op_split_burn', s% op_split_burn)
      call emit_bool(cid, 'in', 'do_element_diffusion', s% do_element_diffusion)
      call emit_bool(cid, 'in', 'do_adjust_J_lost', s% do_adjust_J_lost)
      call emit_bool(cid, 'in', 'use_dt_low_pass_controller', s% use_dt_low_pass_controller)
      call emit_bool(cid, 'in', 'never_skip_hard_limits', s% never_skip_hard_limits)
      call emit_bool(cid, 'in', 'relax_hard_limits_after_retry', s% relax_hard_limits_after_retry)
      call emit_bool(cid, 'in', 'using_gold_tolerances', s% using_gold_tolerances)
      call emit_bool(cid, 'in', 'used_extra_iter_in_solver_for_accretion', s% used_extra_iter_in_solver_for_accretion)

      call emit_int(cid, 'in', 'model_number', s% model_number)
      call emit_int(cid, 'in', 'timestep_hold', s% timestep_hold)
      call emit_int(cid, 'in', 'model_number_for_last_retry', s% model_number_for_last_retry)
      call emit_int(cid, 'in', 'num_solver_iterations', s% num_solver_iterations)
      call emit_int(cid, 'in', 'gold_solver_iters_timestep_limit', s% gold_solver_iters_timestep_limit)
      call emit_int(cid, 'in', 'burn_steps_limit', s% burn_steps_limit)
      call emit_int(cid, 'in', 'burn_steps_hard_limit', s% burn_steps_hard_limit)
      call emit_int(cid, 'in', 'diffusion_steps_limit', s% diffusion_steps_limit)
      call emit_int(cid, 'in', 'diffusion_steps_hard_limit', s% diffusion_steps_hard_limit)
      call emit_int(cid, 'in', 'num_diffusion_solver_steps', s% num_diffusion_solver_steps)
      call emit_int(cid, 'in', 'diffusion_iters_limit', s% diffusion_iters_limit)
      call emit_int(cid, 'in', 'diffusion_iters_hard_limit', s% diffusion_iters_hard_limit)
      call emit_int(cid, 'in', 'num_diffusion_solver_iters', s% num_diffusion_solver_iters)

      call emit_real(cid, 'in', 'dt', s% dt)
      call emit_real(cid, 'in', 'dt_old', s% dt_old)
      call emit_real(cid, 'in', 'dt_next', s% dt_next)
      call emit_real(cid, 'in', 'dt_limit_ratio_old', s% dt_limit_ratio_old)
      call emit_real(cid, 'in', 'varcontrol_target', s% varcontrol_target)
      call emit_real(cid, 'in', 'min_allowed_varcontrol_target', s% min_allowed_varcontrol_target)
      call emit_real(cid, 'in', 'varcontrol_dt_limit_ratio_hard_max', s% varcontrol_dt_limit_ratio_hard_max)
      call emit_real(cid, 'in', 'force_timestep', s% force_timestep)
      call emit_real(cid, 'in', 'max_timestep', s% max_timestep)
      call emit_real(cid, 'in', 'max_years_for_timestep', s% max_years_for_timestep)
      call emit_real(cid, 'in', 'max_timestep_factor', s% max_timestep_factor)
      call emit_real(cid, 'in', 'min_timestep_factor', s% min_timestep_factor)
      call emit_real(cid, 'in', 'min_logT_for_max_timestep_factor_at_high_T', s% min_logT_for_max_timestep_factor_at_high_T)
      call emit_real(cid, 'in', 'max_timestep_factor_at_high_T', s% max_timestep_factor_at_high_T)
      call emit_real(cid, 'in', 'op_split_burn_min_T', s% op_split_burn_min_T)
      call emit_real(cid, 'in', 'mstar', s% mstar)
      call emit_real(cid, 'in', 'mstar_old', s% mstar_old)
      call emit_real(cid, 'in', 'xmstar', s% xmstar)
      call emit_real(cid, 'in', 'mstar_dot', s% mstar_dot)
      call emit_real(cid, 'in', 'mstar_dot_old', s% mstar_dot_old)
      call emit_real(cid, 'in', 'Teff', s% Teff)
      call emit_real(cid, 'in', 'Teff_old', s% Teff_old)
      call emit_real(cid, 'in', 'L_surf_old', s% L_surf_old)
      call emit_real(cid, 'in', 'L_phot', s% L_phot)
      call emit_real(cid, 'in', 'L_phot_old', s% L_phot_old)
      call emit_real(cid, 'in', 'total_energy_end', s% total_energy_end)
      call emit_real(cid, 'in', 'error_in_energy_conservation', s% error_in_energy_conservation)
      call emit_real(cid, 'in', 'adjust_J_q', s% adjust_J_q)
      call emit_real(cid, 'in', 'adjust_J_q_limit', s% adjust_J_q_limit)
      call emit_real(cid, 'in', 'adjust_J_q_hard_limit', s% adjust_J_q_hard_limit)
      call emit_real(cid, 'in', 'power_h_burn_old', s% power_h_burn_old)
      call emit_real(cid, 'in', 'power_he_burn_old', s% power_he_burn_old)
      call emit_real(cid, 'in', 'power_z_burn_old', s% power_z_burn_old)
      call emit_real(cid, 'in', 'power_photo_old', s% power_photo_old)
      call emit_real(cid, 'in', 'power_nuc_burn_old', s% power_nuc_burn_old)
      call emit_real(cid, 'in', 'Lnuc_div_L_zams_limit', s% Lnuc_div_L_zams_limit)

      ! Limits
      call emit_real(cid, 'in', 'dL_div_L_limit_min_L', s% dL_div_L_limit_min_L)
      call emit_real(cid, 'in', 'dL_div_L_limit', s% dL_div_L_limit)
      call emit_real(cid, 'in', 'dL_div_L_hard_limit', s% dL_div_L_hard_limit)
      call emit_real(cid, 'in', 'delta_lgP_limit', s% delta_lgP_limit)
      call emit_real(cid, 'in', 'delta_lgP_hard_limit', s% delta_lgP_hard_limit)
      call emit_real(cid, 'in', 'delta_lgRho_limit', s% delta_lgRho_limit)
      call emit_real(cid, 'in', 'delta_lgRho_hard_limit', s% delta_lgRho_hard_limit)
      call emit_real(cid, 'in', 'delta_lgT_limit', s% delta_lgT_limit)
      call emit_real(cid, 'in', 'delta_lgT_hard_limit', s% delta_lgT_hard_limit)
      call emit_real(cid, 'in', 'delta_lgE_limit', s% delta_lgE_limit)
      call emit_real(cid, 'in', 'delta_lgE_hard_limit', s% delta_lgE_hard_limit)
      call emit_real(cid, 'in', 'delta_lgR_limit', s% delta_lgR_limit)
      call emit_real(cid, 'in', 'delta_lgR_hard_limit', s% delta_lgR_hard_limit)
      call emit_real(cid, 'in', 'delta_lgL_nuc_cat_limit', s% delta_lgL_nuc_cat_limit)
      call emit_real(cid, 'in', 'delta_lgL_nuc_cat_hard_limit', s% delta_lgL_nuc_cat_hard_limit)
      call emit_real(cid, 'in', 'lgL_nuc_cat_burn_min', s% lgL_nuc_cat_burn_min)
      call emit_real(cid, 'in', 'delta_lgL_H_limit', s% delta_lgL_H_limit)
      call emit_real(cid, 'in', 'delta_lgL_H_hard_limit', s% delta_lgL_H_hard_limit)
      call emit_real(cid, 'in', 'lgL_H_burn_min', s% lgL_H_burn_min)
      call emit_real(cid, 'in', 'lgL_H_drop_factor', s% lgL_H_drop_factor)
      call emit_real(cid, 'in', 'delta_lgL_He_limit', s% delta_lgL_He_limit)
      call emit_real(cid, 'in', 'delta_lgL_He_hard_limit', s% delta_lgL_He_hard_limit)
      call emit_real(cid, 'in', 'lgL_He_burn_min', s% lgL_He_burn_min)
      call emit_real(cid, 'in', 'delta_lgL_z_limit', s% delta_lgL_z_limit)
      call emit_real(cid, 'in', 'delta_lgL_z_hard_limit', s% delta_lgL_z_hard_limit)
      call emit_real(cid, 'in', 'lgL_z_burn_min', s% lgL_z_burn_min)
      call emit_real(cid, 'in', 'min_lgT_for_lgL_power_photo_limit', s% min_lgT_for_lgL_power_photo_limit)
      call emit_real(cid, 'in', 'delta_lgL_power_photo_limit', s% delta_lgL_power_photo_limit)
      call emit_real(cid, 'in', 'delta_lgL_power_photo_hard_limit', s% delta_lgL_power_photo_hard_limit)
      call emit_real(cid, 'in', 'lgL_power_photo_burn_min', s% lgL_power_photo_burn_min)
      call emit_real(cid, 'in', 'max_lgT_for_lgL_nuc_limit', s% max_lgT_for_lgL_nuc_limit)
      call emit_real(cid, 'in', 'delta_lgL_nuc_limit', s% delta_lgL_nuc_limit)
      call emit_real(cid, 'in', 'delta_lgL_nuc_hard_limit', s% delta_lgL_nuc_hard_limit)
      call emit_real(cid, 'in', 'lgL_nuc_burn_min', s% lgL_nuc_burn_min)
      call emit_real(cid, 'in', 'delta_lgTeff_limit', s% delta_lgTeff_limit)
      call emit_real(cid, 'in', 'delta_lgTeff_hard_limit', s% delta_lgTeff_hard_limit)
      call emit_real(cid, 'in', 'delta_lgRho_cntr_limit', s% delta_lgRho_cntr_limit)
      call emit_real(cid, 'in', 'delta_lgRho_cntr_hard_limit', s% delta_lgRho_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_lgT_cntr_limit', s% delta_lgT_cntr_limit)
      call emit_real(cid, 'in', 'delta_lgT_cntr_hard_limit', s% delta_lgT_cntr_hard_limit)
      call emit_bool(cid, 'in', 'delta_lgT_cntr_limit_only_after_near_zams', s% delta_lgT_cntr_limit_only_after_near_zams)
      call emit_real(cid, 'in', 'delta_lgP_cntr_limit', s% delta_lgP_cntr_limit)
      call emit_real(cid, 'in', 'delta_lgP_cntr_hard_limit', s% delta_lgP_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_lgT_max_limit_lgT_min', s% delta_lgT_max_limit_lgT_min)
      call emit_bool(cid, 'in', 'delta_lgT_max_limit_only_after_near_zams', s% delta_lgT_max_limit_only_after_near_zams)
      call emit_real(cid, 'in', 'delta_lgT_max_limit', s% delta_lgT_max_limit)
      call emit_real(cid, 'in', 'delta_lgT_max_hard_limit', s% delta_lgT_max_hard_limit)
      call emit_real(cid, 'in', 'delta_lgT_max_at_high_T_limit_lgT_min', s% delta_lgT_max_at_high_T_limit_lgT_min)
      call emit_real(cid, 'in', 'delta_lgT_max_at_high_T_limit', s% delta_lgT_max_at_high_T_limit)
      call emit_real(cid, 'in', 'delta_lgT_max_at_high_T_hard_limit', s% delta_lgT_max_at_high_T_hard_limit)
      call emit_real(cid, 'in', 'minT_for_highT_Ye_limit', s% minT_for_highT_Ye_limit)
      call emit_real(cid, 'in', 'delta_Ye_highT_limit', s% delta_Ye_highT_limit)
      call emit_real(cid, 'in', 'delta_Ye_highT_hard_limit', s% delta_Ye_highT_hard_limit)
      call emit_real(cid, 'in', 'delta_log_eps_nuc_limit', s% delta_log_eps_nuc_limit)
      call emit_real(cid, 'in', 'delta_log_eps_nuc_hard_limit', s% delta_log_eps_nuc_hard_limit)
      call emit_real(cid, 'in', 'delta_dX_div_X_cntr_min', s% delta_dX_div_X_cntr_min)
      call emit_real(cid, 'in', 'delta_dX_div_X_cntr_max', s% delta_dX_div_X_cntr_max)
      call emit_real(cid, 'in', 'delta_dX_div_X_cntr_limit', s% delta_dX_div_X_cntr_limit)
      call emit_real(cid, 'in', 'delta_dX_div_X_cntr_hard_limit', s% delta_dX_div_X_cntr_hard_limit)
      call emit_bool(cid, 'in', 'delta_dX_div_X_drop_only', s% delta_dX_div_X_drop_only)

      call emit_real(cid, 'in', 'delta_lg_XH_cntr_limit', s% delta_lg_XH_cntr_limit)
      call emit_real(cid, 'in', 'delta_lg_XH_cntr_hard_limit', s% delta_lg_XH_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_lg_XH_cntr_min', s% delta_lg_XH_cntr_min)
      call emit_real(cid, 'in', 'delta_lg_XH_cntr_max', s% delta_lg_XH_cntr_max)
      call emit_real(cid, 'in', 'delta_lg_XHe_cntr_limit', s% delta_lg_XHe_cntr_limit)
      call emit_real(cid, 'in', 'delta_lg_XHe_cntr_hard_limit', s% delta_lg_XHe_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_lg_XHe_cntr_min', s% delta_lg_XHe_cntr_min)
      call emit_real(cid, 'in', 'delta_lg_XHe_cntr_max', s% delta_lg_XHe_cntr_max)
      call emit_real(cid, 'in', 'delta_lg_XC_cntr_limit', s% delta_lg_XC_cntr_limit)
      call emit_real(cid, 'in', 'delta_lg_XC_cntr_hard_limit', s% delta_lg_XC_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_lg_XC_cntr_min', s% delta_lg_XC_cntr_min)
      call emit_real(cid, 'in', 'delta_lg_XC_cntr_max', s% delta_lg_XC_cntr_max)
      call emit_real(cid, 'in', 'delta_lg_XNe_cntr_limit', s% delta_lg_XNe_cntr_limit)
      call emit_real(cid, 'in', 'delta_lg_XNe_cntr_hard_limit', s% delta_lg_XNe_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_lg_XNe_cntr_min', s% delta_lg_XNe_cntr_min)
      call emit_real(cid, 'in', 'delta_lg_XNe_cntr_max', s% delta_lg_XNe_cntr_max)
      call emit_real(cid, 'in', 'delta_lg_XO_cntr_limit', s% delta_lg_XO_cntr_limit)
      call emit_real(cid, 'in', 'delta_lg_XO_cntr_hard_limit', s% delta_lg_XO_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_lg_XO_cntr_min', s% delta_lg_XO_cntr_min)
      call emit_real(cid, 'in', 'delta_lg_XO_cntr_max', s% delta_lg_XO_cntr_max)

      call emit_real(cid, 'in', 'delta_XH_cntr_limit', s% delta_XH_cntr_limit)
      call emit_real(cid, 'in', 'delta_XH_cntr_hard_limit', s% delta_XH_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_XHe_cntr_limit', s% delta_XHe_cntr_limit)
      call emit_real(cid, 'in', 'delta_XHe_cntr_hard_limit', s% delta_XHe_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_XC_cntr_limit', s% delta_XC_cntr_limit)
      call emit_real(cid, 'in', 'delta_XC_cntr_hard_limit', s% delta_XC_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_XNe_cntr_limit', s% delta_XNe_cntr_limit)
      call emit_real(cid, 'in', 'delta_XNe_cntr_hard_limit', s% delta_XNe_cntr_hard_limit)
      call emit_real(cid, 'in', 'delta_XO_cntr_limit', s% delta_XO_cntr_limit)
      call emit_real(cid, 'in', 'delta_XO_cntr_hard_limit', s% delta_XO_cntr_hard_limit)

      call emit_real(cid, 'in', 'delta_lg_star_mass_limit', s% delta_lg_star_mass_limit)
      call emit_real(cid, 'in', 'delta_lg_star_mass_hard_limit', s% delta_lg_star_mass_hard_limit)
      call emit_real(cid, 'in', 'delta_mdot_atol', s% delta_mdot_atol)
      call emit_real(cid, 'in', 'delta_mdot_rtol', s% delta_mdot_rtol)
      call emit_real(cid, 'in', 'delta_mdot_limit', s% delta_mdot_limit)
      call emit_real(cid, 'in', 'delta_mdot_hard_limit', s% delta_mdot_hard_limit)
      call emit_real(cid, 'in', 'delta_lgL_limit_L_min', s% delta_lgL_limit_L_min)
      call emit_real(cid, 'in', 'delta_lgL_limit', s% delta_lgL_limit)
      call emit_real(cid, 'in', 'delta_lgL_hard_limit', s% delta_lgL_hard_limit)
      call emit_real(cid, 'in', 'dt_div_dt_cell_collapse_limit', s% dt_div_dt_cell_collapse_limit)
      call emit_real(cid, 'in', 'dt_div_dt_cell_collapse_hard_limit', s% dt_div_dt_cell_collapse_hard_limit)
      call emit_real(cid, 'in', 'dt_div_min_dr_div_cs_limit', s% dt_div_min_dr_div_cs_limit)
      call emit_real(cid, 'in', 'dt_div_min_dr_div_cs_hard_limit', s% dt_div_min_dr_div_cs_hard_limit)
      call emit_real(cid, 'in', 'delta_HR_limit', s% delta_HR_limit)
      call emit_real(cid, 'in', 'delta_HR_hard_limit', s% delta_HR_hard_limit)
      call emit_real(cid, 'in', 'delta_HR_ds_L', s% delta_HR_ds_L)
      call emit_real(cid, 'in', 'delta_HR_ds_Teff', s% delta_HR_ds_Teff)
      call emit_real(cid, 'in', 'limit_for_rel_error_in_energy_conservation', s% limit_for_rel_error_in_energy_conservation)
      call emit_real(cid, 'in', 'hard_limit_for_rel_error_in_energy_conservation', s% hard_limit_for_rel_error_in_energy_conservation)
      call emit_real(cid, 'in', 'dX_nuc_drop_limit', s% dX_nuc_drop_limit)
      call emit_real(cid, 'in', 'dX_nuc_drop_limit_at_high_T', s% dX_nuc_drop_limit_at_high_T)
      call emit_real(cid, 'in', 'dX_nuc_drop_hard_limit', s% dX_nuc_drop_hard_limit)
      call emit_real(cid, 'in', 'dX_nuc_drop_min_X_limit', s% dX_nuc_drop_min_X_limit)
      call emit_real(cid, 'in', 'dX_nuc_drop_max_A_limit', s% dX_nuc_drop_max_A_limit)
      call emit_real(cid, 'in', 'dX_nuc_drop_min_yrs_for_dt', s% dX_nuc_drop_min_yrs_for_dt)

      ! dX slot 1 + dX_decreases_only
      call emit_int(cid, 'in', 'dX_sp1_code', ts_sp_code(s% dX_limit_species(1)))
      call emit_real(cid, 'in', 'dX_limit1', s% dX_limit(1))
      call emit_real(cid, 'in', 'dX_hard_limit1', s% dX_hard_limit(1))
      call emit_real(cid, 'in', 'dX_limit_min_X1', s% dX_limit_min_X(1))
      call emit_real(cid, 'in', 'dX_div_X_limit1', s% dX_div_X_limit(1))
      call emit_real(cid, 'in', 'dX_div_X_hard_limit1', s% dX_div_X_hard_limit(1))
      call emit_real(cid, 'in', 'dX_div_X_limit_min_X1', s% dX_div_X_limit_min_X(1))
      call emit_real(cid, 'in', 'dX_div_X_at_high_T_limit_lgT_min1', s% dX_div_X_at_high_T_limit_lgT_min(1))
      call emit_real(cid, 'in', 'dX_div_X_at_high_T_limit1', s% dX_div_X_at_high_T_limit(1))
      call emit_real(cid, 'in', 'dX_div_X_at_high_T_hard_limit1', s% dX_div_X_at_high_T_hard_limit(1))
      call emit_real(cid, 'in', 'dX_mix_dist_limit', s% dX_mix_dist_limit)
      do j = 1, NSP
         call emit_bool(cid, 'in', idx1('dX_decreases_only', j), s% dX_decreases_only(j))
      end do

      call emit_int(cid, 'in', 'num_mix_boundaries', s% num_mix_boundaries)
      do j = 1, s% num_mix_boundaries
         call emit_real(cid, 'in', idx1('mix_bdy_q', j), s% mix_bdy_q(j))
         call emit_int(cid, 'in', idx1('mix_bdy_loc', j), s% mix_bdy_loc(j))
      end do
      call emit_int(cid, 'in', 'num_conv_boundaries', s% num_conv_boundaries)
      do j = 1, s% num_conv_boundaries
         call emit_int(cid, 'in', idx1('conv_bdy_loc', j), s% conv_bdy_loc(j))
      end do

      do k = 1, nz
         call emit_real(cid, 'in', idx1('dq', k), s% dq(k))
         call emit_real(cid, 'in', idx1('dm', k), s% dm(k))
         call emit_real(cid, 'in', idx1('q', k), s% q(k))
         call emit_real(cid, 'in', idx1('m', k), s% m(k))
         call emit_real(cid, 'in', idx1('lnd', k), s% lnd(k))
         call emit_real(cid, 'in', idx1('lnd_start', k), s% lnd_start(k))
         call emit_real(cid, 'in', idx1('lnd_old', k), s% xh_old(s% i_lnd, k))
         call emit_real(cid, 'in', idx1('lnT', k), s% lnT(k))
         call emit_real(cid, 'in', idx1('lnT_start', k), s% lnT_start(k))
         call emit_real(cid, 'in', idx1('lnT_old', k), s% xh_old(s% i_lnT, k))
         call emit_real(cid, 'in', idx1('lnR', k), s% lnR(k))
         call emit_real(cid, 'in', idx1('lnR_start', k), s% lnR_start(k))
         call emit_real(cid, 'in', idx1('lnR_old', k), s% xh_old(s% i_lnR, k))
         call emit_real(cid, 'in', idx1('r', k), s% r(k))
         call emit_real(cid, 'in', idx1('lnPeos', k), s% lnPeos(k))
         call emit_real(cid, 'in', idx1('lnPeos_start', k), s% lnPeos_start(k))
         call emit_real(cid, 'in', idx1('lnE', k), s% lnE(k))
         call emit_real(cid, 'in', idx1('energy', k), s% energy(k))
         call emit_real(cid, 'in', idx1('energy_start', k), s% energy_start(k))
         call emit_real(cid, 'in', idx1('L', k), s% L(k))
         call emit_real(cid, 'in', idx1('L_start', k), s% L_start(k))
         call emit_real(cid, 'in', idx1('ye', k), s% ye(k))
         call emit_real(cid, 'in', idx1('ye_start', k), s% ye_start(k))
         call emit_real(cid, 'in', idx1('eps_nuc', k), s% eps_nuc(k))
         call emit_real(cid, 'in', idx1('eps_nuc_start', k), s% eps_nuc_start(k))
         call emit_real(cid, 'in', idx1('eps_nuc_cat_pp', k), s% eps_nuc_categories(ipp, k))
         call emit_real(cid, 'in', idx1('eps_nuc_cat_cno', k), s% eps_nuc_categories(icno, k))
         call emit_real(cid, 'in', idx1('eps_nuc_cat_3alf', k), s% eps_nuc_categories(i3alf, k))
         call emit_real(cid, 'in', idx1('eps_nuc_cat_burn_c', k), s% eps_nuc_categories(i_burn_c, k))
         call emit_real(cid, 'in', idx1('eps_nuc_cat_photo', k), s% eps_nuc_categories(iphoto, k))
         call emit_real(cid, 'in', idx1('lum_cat_start_pp', k), s% luminosity_by_category_start(ipp, k))
         call emit_real(cid, 'in', idx1('lum_cat_start_cno', k), s% luminosity_by_category_start(icno, k))
         call emit_real(cid, 'in', idx1('sig', k), s% sig(k))
         call emit_real(cid, 'in', idx1('D_mix', k), s% D_mix(k))
         call emit_int(cid, 'in', idx1('burn_num_iters', k), s% burn_num_iters(k))
         call emit_real(cid, 'in', idx1('csound', k), s% csound(k))
         call emit_real(cid, 'in', idx1('v', k), s% v(k))
         call emit_real(cid, 'in', idx1('abs_du_plus_cs', k), s% abs_du_plus_cs(k))
         do j = 1, NSP
            call emit_real(cid, 'in', idx2('xa', j, k), s% xa(j, k))
            call emit_real(cid, 'in', idx2('xa_old', j, k), s% xa_old(j, k))
            call emit_real(cid, 'in', idx2('dxdt_nuc', j, k), s% dxdt_nuc(j, k))
         end do
      end do
   end subroutine ts_emit_inputs

   integer function ts_sp_code(sp)
      character(len=*), intent(in) :: sp
      if (trim(sp) == 'c12') then
         ts_sp_code = 1
      else if (trim(sp) == 'o16') then
         ts_sp_code = 2
      else if (trim(sp) == 'Z') then
         ts_sp_code = 3
      else
         ts_sp_code = 0
      end if
   end function ts_sp_code
