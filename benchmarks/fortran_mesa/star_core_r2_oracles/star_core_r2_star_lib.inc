! SPDX-License-Identifier: GPL-3.0-or-later
! Part of gen_star_core_r2_oracles.f90:
!   star/public/star_lib.f90 routines (~70 testable routines)

subroutine run_star_lib_oracles(u, id_in, work_dir)
   use star_lib
   use star_def, only: result_reason_normal
   use const_def
   use chem_def, only: ih1, ihe4, ic12, io16, isi28, ico56, ini56, ife56
   integer, intent(in) :: u, id_in
   character(len=*), intent(in) :: work_dir
   type(star_info), pointer :: s
   integer :: id, ierr, mnum, rreason, nz_val, col_id, n_hist, n_prof, iounit, k, j
   real(dp) :: age_val, dt_val, tau_val, x_interp
   logical :: restart_flag, inc_h1, inc_fe56
   character(len=256) :: nml_val, fname_mod, fname_xa, fname_sj, fname_sj2, fname_ctrl, fname_log
   character(len=maxlen_profile_column_name), pointer :: pnames(:)
   real(dp), pointer :: pvals(:,:)
   logical, pointer :: pis_int(:)
   real(dp), pointer :: xa_p(:,:), dq_p(:)

   id = id_in
   call star_ptr(id, s, ierr)

   ! 1. doing_a_restart
   fname_mod = trim(work_dir)//'/oracle_saved.mod'
   open(newunit=iounit, file=trim(fname_mod), status='replace', action='write', iostat=ierr)
   write(iounit, '(A)') '34 ! file format version'
   write(iounit, '(A)') '! MESA synthetic saved model'
   write(iounit, '(A)') 'model_number 42'
   write(iounit, '(A)') 'star_age 1.2500000000000000D+09'
   write(iounit, '(A)') ''
   close(iounit)
   restart_flag = doing_a_restart(trim(fname_mod))
   call emit_l(u, 'sl_restart_1', 'out', 'exists', restart_flag)
   restart_flag = doing_a_restart(trim(work_dir)//'/does_not_exist.mod')
   call emit_l(u, 'sl_restart_1', 'out', 'missing', restart_flag)

   ! 2. star_number_from_saved_model, star_age_from_saved_model
   mnum = -1
   call star_number_from_saved_model(trim(fname_mod), mnum, ierr)
   call emit_i(u, 'sl_saved_1', 'out', 'ierr_num', ierr)
   call emit_i(u, 'sl_saved_1', 'out', 'model_number', mnum)
   age_val = -1.0d0
   call star_age_from_saved_model(trim(fname_mod), age_val, ierr)
   call emit_i(u, 'sl_saved_1', 'out', 'ierr_age', ierr)
   call emit_r(u, 'sl_saved_1', 'out', 'star_age', age_val)

   ! 3. star_get_history_column_id
   col_id = star_get_history_column_id('model_number')
   call emit_i(u, 'sl_hist_id_1', 'out', 'model_number', col_id)
   col_id = star_get_history_column_id('star_age')
   call emit_i(u, 'sl_hist_id_1', 'out', 'star_age', col_id)
   col_id = star_get_history_column_id('log_Teff')
   call emit_i(u, 'sl_hist_id_1', 'out', 'log_Teff', col_id)
   col_id = star_get_history_column_id('unknown_col_xyz')
   call emit_i(u, 'sl_hist_id_1', 'out', 'missing', col_id)

   ! 4. num_standard_history_columns, num_standard_profile_columns, get_data_for_profile_columns
   n_hist = num_standard_history_columns(s)
   call emit_i(u, 'sl_cols_1', 'out', 'n_hist', n_hist)
   n_prof = num_standard_profile_columns(s)
   call emit_i(u, 'sl_cols_1', 'out', 'n_prof', n_prof)
   if (n_prof > 0) then
      allocate(pnames(n_prof), pvals(s% nz, n_prof), pis_int(n_prof))
      call get_data_for_profile_columns(s, s% nz, pnames, pvals, pis_int, ierr)
      call emit_i(u, 'sl_cols_1', 'out', 'ierr_prof', ierr)
      deallocate(pnames, pvals, pis_int)
   end if

   ! 5. set_dir_for_logs_and_profiles, get_dt_next, set_dt_next, get_model_number, get_result_reason, star_zones, star_set_age
   fname_log = 'LOGS_oracle'
   call set_dir_for_logs_and_profiles(id, trim(fname_log), ierr)
   call emit_i(u, 'sl_basic_1', 'out', 'ierr_dir', ierr)
   call emit_str(u, 'sl_basic_1', 'out', 'log_dir', trim(s% log_directory))

   call set_dt_next(id, 3.25d11, ierr)
   call emit_i(u, 'sl_basic_1', 'out', 'ierr_set_dt', ierr)
   call get_dt_next(id, dt_val, ierr)
   call emit_i(u, 'sl_basic_1', 'out', 'ierr_get_dt', ierr)
   call emit_r(u, 'sl_basic_1', 'out', 'dt_next', dt_val)

   mnum = get_model_number(id, ierr)
   call emit_i(u, 'sl_basic_1', 'out', 'ierr_mnum', ierr)
   call emit_i(u, 'sl_basic_1', 'out', 'model_number', mnum)

   s% result_reason = result_reason_normal
   rreason = get_result_reason(id, ierr)
   call emit_i(u, 'sl_basic_1', 'out', 'ierr_rr', ierr)
   call emit_i(u, 'sl_basic_1', 'out', 'result_reason', rreason)

   nz_val = star_zones(id, ierr)
   call emit_i(u, 'sl_basic_1', 'out', 'ierr_nz', ierr)
   call emit_i(u, 'sl_basic_1', 'out', 'nz', nz_val)

   call star_set_age(id, 2.5d9, ierr)
   call emit_i(u, 'sl_basic_1', 'out', 'ierr_age', ierr)
   call emit_r(u, 'sl_basic_1', 'out', 'star_age', s% star_age)
   call emit_r(u, 'sl_basic_1', 'out', 'time', s% time)

   ! 6. is_included_in_net, eval_tau_at_r, star_interp_xa_to_pt, star_zero_alpha_RTI, star_zero_inner_v_by_mass_gm
   inc_h1 = is_included_in_net(id, ih1, ierr)
   call emit_i(u, 'sl_net_1', 'out', 'ierr_h1', ierr)
   call emit_l(u, 'sl_net_1', 'out', 'inc_h1', inc_h1)
   inc_fe56 = is_included_in_net(id, ife56, ierr)
   call emit_i(u, 'sl_net_1', 'out', 'ierr_fe56', ierr)
   call emit_l(u, 'sl_net_1', 'out', 'inc_fe56', inc_fe56)

   tau_val = eval_tau_at_r(id, 0.85d0 * s% r(1), ierr)
   call emit_i(u, 'sl_tau_1', 'out', 'ierr', ierr)
   call emit_r(u, 'sl_tau_1', 'out', 'tau', tau_val)

   xa_p => s% xa(:, 1:s% nz)
   dq_p => s% dq(1:s% nz)
   x_interp = star_interp_xa_to_pt(xa_p, 1, 5, s% nz, dq_p, 'sl_interp')
   call emit_r(u, 'sl_interp_1', 'out', 'xa_pt', x_interp)

   s% u_flag = .true.
   s% alpha_RTI(1:s% nz) = 0.25d0
   if (s% i_alpha_RTI > 0) s% xh(s% i_alpha_RTI, 1:s% nz) = 0.25d0
   call star_zero_alpha_RTI(id, ierr)
   call emit_i(u, 'sl_zero_1', 'out', 'ierr_rti', ierr)
   call emit_r(u, 'sl_zero_1', 'out', 'alpha_1', s% alpha_RTI(1))
   s% u_flag = .false.

   call star_zero_inner_v_by_mass_gm(id, 0.35d0 * s% mstar, ierr)
   call emit_i(u, 'sl_zero_1', 'out', 'ierr_v', ierr)
   do k = 1, s% nz
      call emit_r_idx(u, 'sl_zero_1', 'out', 'v_after', k, s% v(k))
   end do

   ! 7. star_set_j_rot_flag
   call star_set_j_rot_flag(id, .true., ierr)
   call emit_i(u, 'sl_jrot_1', 'out', 'ierr_on', ierr)
   call emit_l(u, 'sl_jrot_1', 'out', 'flag_on', s% j_rot_flag)
   call emit_i(u, 'sl_jrot_1', 'out', 'nvar_on', s% nvar_hydro)
   call star_set_j_rot_flag(id, .false., ierr)
   call emit_i(u, 'sl_jrot_1', 'out', 'ierr_off', ierr)
   call emit_l(u, 'sl_jrot_1', 'out', 'flag_off', s% j_rot_flag)
   call emit_i(u, 'sl_jrot_1', 'out', 'nvar_off', s% nvar_hydro)

   ! 8. Namelist get/set/write
   call star_set_control_namelist(id, 'initial_mass', '2.5d0', ierr)
   call emit_i(u, 'sl_nml_1', 'out', 'ierr_set_c', ierr)
   call star_get_control_namelist(id, 'initial_mass', nml_val, ierr)
   call emit_i(u, 'sl_nml_1', 'out', 'ierr_get_c', ierr)
   call emit_str(u, 'sl_nml_1', 'out', 'initial_mass', trim(adjustl(nml_val)))

   call star_set_star_job_namelist(id, 'set_initial_age', '.true.', ierr)
   call emit_i(u, 'sl_nml_1', 'out', 'ierr_set_sj', ierr)
   call star_get_star_job_namelist(id, 'set_initial_age', nml_val, ierr)
   call emit_i(u, 'sl_nml_1', 'out', 'ierr_get_sj', ierr)
   call emit_str(u, 'sl_nml_1', 'out', 'show_log', trim(adjustl(nml_val)))

   fname_sj = trim(work_dir)//'/out_star_job.nml'
   fname_sj2 = trim(work_dir)//'/out_star_job_id.nml'
   fname_ctrl = trim(work_dir)//'/out_controls.nml'
   call write_star_job(s, trim(fname_sj), ierr)
   call emit_i(u, 'sl_nml_1', 'out', 'ierr_wsj', ierr)
   call write_star_job_id(id, trim(fname_sj2), ierr)
   call emit_i(u, 'sl_nml_1', 'out', 'ierr_wsjid', ierr)
   call star_write_controls(id, trim(fname_ctrl), ierr)
   call emit_i(u, 'sl_nml_1', 'out', 'ierr_wctrl', ierr)

   ! 9. Composition helpers
   fname_xa = trim(work_dir)//'/uniform_xa.txt'
   open(newunit=iounit, file=trim(fname_xa), status='replace', action='write', iostat=ierr)
   write(iounit, '(A)') 'h1 0.70d0'
   write(iounit, '(A)') 'he4 0.28d0'
   write(iounit, '(A)') 'c12 0.01d0'
   write(iounit, '(A)') 'o16 0.01d0'
   close(iounit)
   call star_uniform_xa_from_file(id, trim(fname_xa), ierr)
   call emit_i(u, 'sl_xa_file_1', 'out', 'ierr', ierr)
   call emit_r(u, 'sl_xa_file_1', 'out', 'xa_h1_1', s% xa(1, 1))
   call emit_r(u, 'sl_xa_file_1', 'out', 'xa_he4_nz', s% xa(3, s% nz))

   call reset_synth_state(id, s)
   call replace_element_in_section(id, ih1, ihe4, 2, 5, ierr)
   call emit_i(u, 'sl_rep_sec_1', 'out', 'ierr', ierr)
   do k = 1, 6
      call emit_r_idx(u, 'sl_rep_sec_1', 'out', 'h1', k, s% xa(1, k))
      call emit_r_idx(u, 'sl_rep_sec_1', 'out', 'he4', k, s% xa(3, k))
   end do

   call reset_synth_state(id, s)
   call star_replace_element(id, ic12, io16, ierr)
   call emit_i(u, 'sl_rep_all_1', 'out', 'ierr', ierr)
   call emit_r(u, 'sl_rep_all_1', 'out', 'c12_1', s% xa(4, 1))
   call emit_r(u, 'sl_rep_all_1', 'out', 'o16_1', s% xa(6, 1))

   call reset_synth_state(id, s)
   call set_abundance_in_section(id, ihe4, 0.35d0, 3, 6, ierr)
   call emit_i(u, 'sl_setab_sec_1', 'out', 'ierr', ierr)
   do k = 2, 7
      call emit_r_idx(u, 'sl_setab_sec_1', 'out', 'h1', k, s% xa(1, k))
      call emit_r_idx(u, 'sl_setab_sec_1', 'out', 'he4', k, s% xa(3, k))
   end do

   call reset_synth_state(id, s)
   call star_set_abundance(id, ihe4, 0.40d0, ierr)
   call emit_i(u, 'sl_setab_all_1', 'out', 'ierr', ierr)
   call emit_r(u, 'sl_setab_all_1', 'out', 'h1_1', s% xa(1, 1))
   call emit_r(u, 'sl_setab_all_1', 'out', 'he4_1', s% xa(3, 1))

   call reset_synth_state(id, s)
   call uniform_mix_section(id, 3, 7, ierr)
   call emit_i(u, 'sl_mix_sec_1', 'out', 'ierr', ierr)
   do k = 2, 8
      call emit_r_idx(u, 'sl_mix_sec_1', 'out', 'h1', k, s% xa(1, k))
   end do

   call reset_synth_state(id, s)
   call uniform_mix_envelope_down_to_T(id, 5.0d4, ierr)
   call emit_i(u, 'sl_mix_env_1', 'out', 'ierr', ierr)
   do k = 1, 6
      call emit_r_idx(u, 'sl_mix_env_1', 'out', 'h1', k, s% xa(1, k))
   end do

   call reset_synth_state(id, s)
   call smooth_abundances_in_section(id, 2, 1, s% nz - 1, ierr)
   call emit_i(u, 'sl_smooth_1', 'out', 'ierr', ierr)
   do k = 1, s% nz
      call emit_r_idx(u, 'sl_smooth_1', 'out', 'h1', k, s% xa(1, k))
   end do

   call reset_synth_state(id, s)
   call smooth_xa_by_boxcar_mass(id, 0.20d0, 0.85d0, 0.15d0, 2, ierr)
   call emit_i(u, 'sl_boxcar_1', 'out', 'ierr', ierr)
   do k = 1, s% nz
      call emit_r_idx(u, 'sl_boxcar_1', 'out', 'h1', k, s% xa(1, k))
   end do

   ! 10. Relax routines (already-at-target / limit-reached paths -> immediate return)
   call reset_synth_state(id, s)
   call star_relax_L_center(id, s% L_center, 0.1d0, 1.0d5, ierr)
   call emit_i(u, 'sl_rlx_lc', 'out', 'ierr', ierr)
   call star_relax_R_center(id, s% R_center, 0.1d0, 1.0d5, ierr)
   call emit_i(u, 'sl_rlx_rc', 'out', 'ierr', ierr)
   call star_relax_v_center(id, s% v_center, 1.0d3, 1.0d5, ierr)
   call emit_i(u, 'sl_rlx_vc', 'out', 'ierr', ierr)
   call star_relax_dxdt_nuc_factor(id, s% dxdt_nuc_factor, 0.5d0, ierr)
   call emit_i(u, 'sl_rlx_dxdt', 'out', 'ierr', ierr)
   call star_relax_eps_nuc_factor(id, s% eps_nuc_factor, 0.5d0, ierr)
   call emit_i(u, 'sl_rlx_eps', 'out', 'ierr', ierr)
   s% opacity_max = 10.0d0
   call star_relax_opacity_max(id, s% opacity_max, 0.5d0, ierr)
   call emit_i(u, 'sl_rlx_opmax', 'out', 'ierr', ierr)
   call star_relax_max_surf_dq(id, s% max_surface_cell_dq, 0.5d0, ierr)
   call emit_i(u, 'sl_rlx_sdq', 'out', 'ierr', ierr)
   call star_relax_opacity_factor(id, s% opacity_factor, 0.1d0, ierr)
   call emit_i(u, 'sl_rlx_opfac', 'out', 'ierr', ierr)
   call star_relax_Tsurf_factor(id, s% Tsurf_factor, 0.1d0, ierr)
   call emit_i(u, 'sl_rlx_tsurf', 'out', 'ierr', ierr)
   s% mass_change = 0d0
   call star_relax_mass_change(id, 0, 0d0, 0d0, 1.0d5, ierr)
   call emit_i(u, 'sl_rlx_mdot', 'out', 'ierr', ierr)
   call star_relax_to_xaccrete(id, 0, ierr)
   call emit_i(u, 'sl_rlx_xacc', 'out', 'ierr', ierr)
   s% max_model_number = -1

   ! 11. Remove shells (guard / no-match paths + active cut checks)
   call reset_synth_state(id, s)
   ! Guard/noop cases on 12-zone star:
   call star_remove_center_by_c12_o16(id, 0.99d0, ierr)
   call emit_i(u, 'sl_rem_c12o16', 'out', 'ierr_nomatch', ierr)
   call star_remove_center_by_he4(id, 0.99d0, ierr)
   call emit_i(u, 'sl_rem_he4', 'out', 'ierr_nomatch', ierr)
   call star_remove_center_by_si28(id, 0.50d0, ierr)
   call emit_i(u, 'sl_rem_si28', 'out', 'ierr_nomatch', ierr)
   call star_remove_center_to_reduce_co56_ni56(id, 0.50d0, ierr)
   call emit_i(u, 'sl_rem_co56', 'out', 'ierr_nomatch', ierr)
   call star_remove_center_by_ye(id, 0.10d0, ierr)
   call emit_i(u, 'sl_rem_ye', 'out', 'ierr_nomatch', ierr)
   s% v_flag = .true.
   call star_remove_center_by_infall_kms(id, 1.0d6, ierr)
   call emit_i(u, 'sl_rem_infall', 'out', 'ierr_nomatch', ierr)
   s% v_flag = .false.
   call star_remove_center_by_logRho(id, 20.0d0, ierr)
   call emit_i(u, 'sl_rem_logrho', 'out', 'ierr_nomatch', ierr)
   call star_limit_center_logP(id, 40.0d0, ierr)
   call emit_i(u, 'sl_rem_logp', 'out', 'ierr_nomatch', ierr)
   s% fe_core_k = 0
   call star_remove_fe_core(id, ierr)
   call emit_i(u, 'sl_rem_fe', 'out', 'ierr_noop', ierr)

   call star_remove_surface_at_he_core_boundary(id, 0.99d0, ierr)
   call emit_i(u, 'sl_rsurf_he', 'out', 'ierr_nomatch', ierr)
   call star_remove_surface_by_density(id, 1.0d-20, ierr)
   call emit_i(u, 'sl_rsurf_rho', 'out', 'ierr_nomatch', ierr)
   call star_remove_surface_by_pressure(id, 1.0d-20, ierr)
   call emit_i(u, 'sl_rsurf_p', 'out', 'ierr_nomatch', ierr)
   call star_remove_surface_by_optical_depth(id, 1.0d-20, ierr)
   call emit_i(u, 'sl_rsurf_tau', 'out', 'ierr_nomatch', ierr)
   call star_remove_surface_by_radius_cm(id, 10.0d0 * Rsun, ierr)
   call emit_i(u, 'sl_rsurf_r', 'out', 'ierr_nomatch', ierr)
   call star_remove_surface_by_mass_gm(id, 2.0d0 * Msun, ierr)
   call emit_i(u, 'sl_rsurf_m', 'out', 'ierr_nomatch', ierr)
   call star_remove_surface_by_mass_fraction_q(id, 1.0d0, ierr)
   call emit_i(u, 'sl_rsurf_q', 'out', 'ierr_noop', ierr)
   call star_remove_surface_by_v_surf_km_s(id, 1.0d6, ierr)
   call emit_i(u, 'sl_rsurf_vkms', 'out', 'ierr_nomatch', ierr)
   call star_remove_surface_by_v_surf_div_cs(id, 1.0d6, ierr)
   call emit_i(u, 'sl_rsurf_vcs', 'out', 'ierr_nomatch', ierr)
   call star_remove_surface_by_v_surf_div_v_escape(id, 1.0d6, ierr)
   call emit_i(u, 'sl_rsurf_vesc', 'out', 'ierr_nomatch', ierr)

   ! Active inner & surface cut tests (reusing id, s with reset_synth_state)
   call test_center_cut_k(u, id, s)
   call test_center_cut_radius(u, id, s)
   call test_center_cut_mass(u, id, s)
   call test_center_cut_maxv(u, id, s)
   call test_surface_cut_k(u, id, s)
   call test_surface_cut_q(u, id, s)

end subroutine run_star_lib_oracles

subroutine test_center_cut_k(u, id2, s2)
   use star_lib, only: star_info, star_remove_center_at_cell_k
   integer, intent(in) :: u, id2
   type(star_info), pointer :: s2
   integer :: ierr, k
   call reset_synth_state(id2, s2)
   call star_remove_center_at_cell_k(id2, 9, ierr)
   call emit_i(u, 'sl_rem_ck', 'out', 'ierr', ierr)
   call emit_i(u, 'sl_rem_ck', 'out', 'nz', s2% nz)
   call emit_r(u, 'sl_rem_ck', 'out', 'm_center', s2% M_center)
   call emit_r(u, 'sl_rem_ck', 'out', 'r_center', s2% R_center)
   call emit_r(u, 'sl_rem_ck', 'out', 'xmstar', s2% xmstar)
   do k = 1, s2% nz
      call emit_r_idx(u, 'sl_rem_ck', 'out', 'q', k, s2% q(k))
   end do
end subroutine test_center_cut_k

subroutine test_center_cut_radius(u, id2, s2)
   use star_lib, only: star_info, star_remove_center_by_radius_cm
   integer, intent(in) :: u, id2
   type(star_info), pointer :: s2
   integer :: ierr
   call reset_synth_state(id2, s2)
   call star_remove_center_by_radius_cm(id2, 0.35d0 * s2% r(1), ierr)
   call emit_i(u, 'sl_rem_rcm', 'out', 'ierr', ierr)
   call emit_i(u, 'sl_rem_rcm', 'out', 'nz', s2% nz)
   call emit_r(u, 'sl_rem_rcm', 'out', 'm_center', s2% M_center)
   call emit_r(u, 'sl_rem_rcm', 'out', 'r_center', s2% R_center)
end subroutine test_center_cut_radius

subroutine test_center_cut_mass(u, id2, s2)
   use star_lib, only: star_info, star_remove_center_by_mass_gm
   integer, intent(in) :: u, id2
   type(star_info), pointer :: s2
   integer :: ierr
   call reset_synth_state(id2, s2)
   call star_remove_center_by_mass_gm(id2, 0.25d0 * s2% mstar, ierr)
   call emit_i(u, 'sl_rem_mgm', 'out', 'ierr', ierr)
   call emit_i(u, 'sl_rem_mgm', 'out', 'nz', s2% nz)
   call emit_r(u, 'sl_rem_mgm', 'out', 'm_center', s2% M_center)
end subroutine test_center_cut_mass

subroutine test_center_cut_maxv(u, id2, s2)
   use star_lib, only: star_info, star_remove_center_at_inner_max_abs_v
   integer, intent(in) :: u, id2
   type(star_info), pointer :: s2
   integer :: ierr
   call reset_synth_state(id2, s2)
   s2% v_flag = .true.
   s2% v(1:s2% nz) = 1.0d4
   s2% v(10) = -2.5d6
   call star_remove_center_at_inner_max_abs_v(id2, ierr)
   call emit_i(u, 'sl_rem_maxv', 'out', 'ierr', ierr)
   call emit_i(u, 'sl_rem_maxv', 'out', 'nz', s2% nz)
   call emit_r(u, 'sl_rem_maxv', 'out', 'm_center', s2% M_center)
   s2% v_flag = .false.
end subroutine test_center_cut_maxv

subroutine test_surface_cut_k(u, id2, s2)
   use star_lib, only: star_info, star_remove_surface_at_cell_k
   integer, intent(in) :: u, id2
   type(star_info), pointer :: s2
   integer :: ierr
   call reset_synth_state(id2, s2)
   call star_remove_surface_at_cell_k(id2, 4, ierr)
   call emit_i(u, 'sl_rsurf_ck', 'out', 'ierr', ierr)
   call emit_i(u, 'sl_rsurf_ck', 'out', 'nz', s2% nz)
   call emit_r(u, 'sl_rsurf_ck', 'out', 'mstar', s2% mstar)
   call emit_r(u, 'sl_rsurf_ck', 'out', 'xmstar', s2% xmstar)
end subroutine test_surface_cut_k

subroutine test_surface_cut_q(u, id2, s2)
   use star_lib, only: star_info, star_remove_surface_by_mass_fraction_q
   integer, intent(in) :: u, id2
   type(star_info), pointer :: s2
   integer :: ierr
   call reset_synth_state(id2, s2)
   call star_remove_surface_by_mass_fraction_q(id2, 0.85d0, ierr)
   call emit_i(u, 'sl_rsurf_qcut', 'out', 'ierr', ierr)
   call emit_i(u, 'sl_rsurf_qcut', 'out', 'nz', s2% nz)
   call emit_r(u, 'sl_rsurf_qcut', 'out', 'mstar', s2% mstar)
end subroutine test_surface_cut_q
