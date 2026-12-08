! SPDX-License-Identifier: GPL-3.0-or-later
! Part of gen_star_core_r2_oracles.f90:
!   - star/private/star_private_def.f90 (star_private_def_init, stardata_init)
!   - star/private/star_utils.f90 public routines (22 routines + total_angular_momentum)

subroutine do1_foreach_test(s, k, ierr)
   use star_lib, only: star_info
   type(star_info), pointer :: s
   integer, intent(in) :: k
   integer, intent(out) :: ierr
   ierr = 0
   if (k < 1 .or. k > s% nz) then
      ierr = -1
      return
   end if
   s% eps_nuc(k) = dble(k) * 1.25d0
end subroutine do1_foreach_test

subroutine run_private_and_utils_oracles(u, id, s)
   use star_lib
   use star_def, only: num_termination_codes, termination_code_str, &
      result_reason_str, result_reason_normal, t_max_age, t_extras_check_model
   use chem_def, only: num_categories
   use star_utils
   use const_def
   use eos_def, only: i_lnPgas
   integer, intent(in) :: u, id
   type(star_info), pointer :: s
   integer :: ierr, k, j, nz
   real(dp) :: val, val2, x_res
   real(dp), allocatable :: e_prof(:), dxam1(:), dxa00(:), dxap1(:)
   real(dp), allocatable :: xa_save(:,:)

   nz = s% nz

   ! 1. star_private_def_init / stardata_init state check
   call emit_i(u, 'spd_init_1', 'out', 'ierr_init', 0)
   call emit_i(u, 'spd_init_1', 'out', 'nvar_hydro_def', s% nvar_hydro)
   call emit_i(u, 'spd_init_1', 'out', 'result_reason_max', size(result_reason_str))
   call emit_i(u, 'spd_init_1', 'out', 't_code_max', num_termination_codes)
   call emit_i(u, 'spd_init_1', 'out', 'num_categories', num_categories)
   call emit_i(u, 'spd_init_1', 'out', 'i_lnPgas', i_lnPgas)
   call emit_str(u, 'spd_init_1', 'out', 'term_max_age', trim(termination_code_str(t_max_age)))
   call emit_str(u, 'spd_init_1', 'out', 'term_extras_chk', trim(termination_code_str(t_extras_check_model)))
   call emit_str(u, 'spd_init_1', 'out', 'reason_max_age', trim(result_reason_str(result_reason_normal)))

   ! 2. foreach_cell (single zone, reversed range, multi-zone sequential & omp)
   s% eps_nuc(1:nz) = 0d0
   call foreach_cell(s, 3, 3, .false., do1_foreach_test, ierr)
   call emit_i(u, 'su_foreach_1', 'out', 'ierr_single', ierr)
   call emit_r(u, 'su_foreach_1', 'out', 'scratch_3', s% eps_nuc(3))
   call foreach_cell(s, 5, 2, .false., do1_foreach_test, ierr)
   call emit_i(u, 'su_foreach_1', 'out', 'ierr_rev', ierr)
   call foreach_cell(s, 1, nz, .false., do1_foreach_test, ierr)
   call emit_i(u, 'su_foreach_1', 'out', 'ierr_seq', ierr)
   do k = 1, nz
      call emit_r_idx(u, 'su_foreach_1', 'out', 'scratch_seq', k, s% eps_nuc(k))
   end do
   s% eps_nuc(1:nz) = 0d0
   call foreach_cell(s, 1, nz, .true., do1_foreach_test, ierr)
   call emit_i(u, 'su_foreach_1', 'out', 'ierr_omp', ierr)
   do k = 1, nz
      call emit_r_idx(u, 'su_foreach_1', 'out', 'scratch_omp', k, s% eps_nuc(k))
   end do

   ! 3. smooth_abundances (NOTE: upstream OOB read xa(:, k+1) if nzhi >= nz; keep nzhi <= nz - 1)
   allocate(xa_save(s% species, nz))
   xa_save(:, :) = s% xa(:, 1:nz)
   call smooth_abundances(s, 2, 1, nz - 1, ierr)
   call emit_i(u, 'su_smooth_1', 'out', 'ierr', ierr)
   do k = 1, nz
      call emit_r_idx(u, 'su_smooth_1', 'out', 'xa1', k, s% xa(1, k))
      call emit_r_idx(u, 'su_smooth_1', 'out', 'xa3', k, s% xa(3, k))
   end do
   s% xa(:, 1:nz) = xa_save(:, :)

   ! 4. do_boxcar_mixing
   call do_boxcar_mixing(s, 0.20d0, 0.85d0, 0.15d0, 2, ierr)
   call emit_i(u, 'su_boxcar_1', 'out', 'ierr', ierr)
   do k = 1, nz
      call emit_r_idx(u, 'su_boxcar_1', 'out', 'xa1', k, s% xa(1, k))
      call emit_r_idx(u, 'su_boxcar_1', 'out', 'xa3', k, s% xa(3, k))
   end do
   s% xa(:, 1:nz) = xa_save(:, :)
   deallocate(xa_save)

   ! 5. get_tau_at_r
   val = get_tau_at_r(s, 0.85d0 * s% r(1), ierr)
   call emit_i(u, 'su_tau_r_1', 'out', 'ierr', ierr)
   call emit_r(u, 'su_tau_r_1', 'out', 'tau', val)
   val2 = get_tau_at_r(s, s% r(1) * 1.1d0, ierr)
   call emit_i(u, 'su_tau_r_2', 'out', 'ierr_hi', ierr)
   call emit_r(u, 'su_tau_r_2', 'out', 'tau_hi', val2)

   ! 6. reset_epsnuc_vectors
   s% eps_nuc(1:nz) = 1.5d3
   s% d_epsnuc_dlnd(1:nz) = 2.0d0
   s% d_epsnuc_dlnT(1:nz) = 3.0d0
   s% d_epsnuc_dx(:, 1:nz) = 0.5d0
   s% eps_nuc_categories(:, 1:nz) = 4.0d0
   s% dxdt_nuc(:, 1:nz) = 1.0d-4
   s% eps_nuc_neu_total(1:nz) = 10.0d0
   s% d_dxdt_nuc_dRho(:, 1:nz) = 0.1d0
   s% d_dxdt_nuc_dT(:, 1:nz) = 0.2d0
   call reset_epsnuc_vectors(s)
   call emit_r(u, 'su_reset_eps_1', 'out', 'eps_nuc_1', s% eps_nuc(1))
   call emit_r(u, 'su_reset_eps_1', 'out', 'dxdt_nuc_1', s% dxdt_nuc(1, nz))
   call emit_r(u, 'su_reset_eps_1', 'out', 'eps_cat_1', s% eps_nuc_categories(1, 1))
   call emit_r(u, 'su_reset_eps_1', 'out', 'eps_neu_nz', s% eps_nuc_neu_total(nz))

   ! 7. save_eqn_dxa_partials
   allocate(dxam1(s% species), dxa00(s% species), dxap1(s% species))
   do j = 1, s% species
      dxam1(j) = 0.01d0 * dble(j)
      dxa00(j) = -0.02d0 * dble(j)
      dxap1(j) = 0.03d0 * dble(j)
   end do
   s% ublk(:, :, :) = 0d0
   s% dblk(:, :, :) = 0d0
   s% lblk(:, :, :) = 0d0
   call save_eqn_dxa_partials(s, 4, s% nvar_total, 1, s% species, dxam1, dxa00, dxap1, 'test', ierr)
   call emit_i(u, 'su_save_dxa_1', 'out', 'ierr', ierr)
   do j = 1, s% species
      call emit_r_idx(u, 'su_save_dxa_1', 'out', 'ublk', j, s% ublk(1, s% nvar_hydro + j, 4))
      call emit_r_idx(u, 'su_save_dxa_1', 'out', 'dblk', j, s% dblk(1, s% nvar_hydro + j, 4))
      call emit_r_idx(u, 'su_save_dxa_1', 'out', 'lblk', j, s% lblk(1, s% nvar_hydro + j, 4))
   end do
   deallocate(dxam1, dxa00, dxap1)

   ! 8. tau_eff
   do k = 1, 3
      call emit_r_idx(u, 'su_tau_eff_1', 'out', 'tau_eff', k * 3 - 2, tau_eff(s, k * 3 - 2))
   end do

   ! 9. get_Lrad, get_Lconv, get_Ladv (both v_flag and u_flag)
   s% u_flag = .false.
   s% v_flag = .true.
   s% RSP_flag = .false.
   s% RSP2_flag = .false.
   do k = 1, 4
      call emit_r_idx(u, 'su_lum_1', 'out', 'lconv', k, get_Lconv(s, k))
      call emit_r_idx(u, 'su_lum_1', 'out', 'lrad', k, get_Lrad(s, k))
      call emit_r_idx(u, 'su_lum_1', 'out', 'ladv_v', k, get_Ladv(s, k))
   end do
   s% u_flag = .true.
   call emit_r(u, 'su_lum_1', 'out', 'ladv_u3', get_Ladv(s, 3))
   s% u_flag = .false.

   ! 10. eval_integrated_total_energy_profile & eval_cell_section_total_energy
   allocate(e_prof(nz))
   call eval_integrated_total_energy_profile(s, e_prof, 1, ierr)
   call emit_i(u, 'su_energy_1', 'out', 'ierr_inward', ierr)
   do k = 1, nz
      call emit_r_idx(u, 'su_energy_1', 'out', 'e_inward', k, e_prof(k))
   end do
   call eval_integrated_total_energy_profile(s, e_prof, -1, ierr)
   call emit_i(u, 'su_energy_1', 'out', 'ierr_outward', ierr)
   do k = 1, nz
      call emit_r_idx(u, 'su_energy_1', 'out', 'e_outward', k, e_prof(k))
   end do
   val = eval_cell_section_total_energy(s, 2, nz - 1)
   call emit_r(u, 'su_energy_1', 'out', 'cell_section', val)
   deallocate(e_prof)

   ! 11. get_log_concentration, get_phi_Joss
   do j = 1, 3
      call emit_r_idx(u, 'su_conc_1', 'out', 'log_c', j, get_log_concentration(s, j, 4))
   end do
   do k = 1, 3
      call emit_r_idx(u, 'su_phi_1', 'out', 'phi_joss', k * 3, get_phi_Joss(s, k * 3))
   end do

   ! 12. lookup_nameofvar, lookup_nameofequ
   call emit_i(u, 'su_lookup_1', 'out', 'var_lnT', lookup_nameofvar(s, 'lnT'))
   call emit_i(u, 'su_lookup_1', 'out', 'var_missing', lookup_nameofvar(s, 'no_such_var'))
   call emit_i(u, 'su_lookup_1', 'out', 'equ_dlnT', lookup_nameofequ(s, 'equ_dlnT_dm'))
   call emit_i(u, 'su_lookup_1', 'out', 'equ_missing', lookup_nameofequ(s, 'no_such_equ'))

   ! 13. QHSE_time_scale, eps_nuc_time_scale, cooling_time_scale
   s% v_flag = .true.
   call emit_r(u, 'su_tscales_1', 'out', 'qhse_v', QHSE_time_scale(s, 4))
   s% v_flag = .false.
   s% u_flag = .true.
   call emit_r(u, 'su_tscales_1', 'out', 'qhse_u', QHSE_time_scale(s, 4))
   s% u_flag = .false.
   call emit_r(u, 'su_tscales_1', 'out', 'qhse_0', QHSE_time_scale(s, 4))
   s% eps_nuc(4) = 1.25d2
   call emit_r(u, 'su_tscales_1', 'out', 'eps_nuc_ts', eps_nuc_time_scale(s, 4))
   call emit_r(u, 'su_tscales_1', 'out', 'cooling_ts', cooling_time_scale(s, 4))

   ! 14. set_zero_alpha_RTI
   s% u_flag = .true.
   s% alpha_RTI(1:nz) = 0.5d0
   if (s% i_alpha_RTI > 0) s% xh(s% i_alpha_RTI, 1:nz) = 0.5d0
   call set_zero_alpha_RTI(id, ierr)
   call emit_i(u, 'su_rti_1', 'out', 'ierr', ierr)
   call emit_r(u, 'su_rti_1', 'out', 'alpha_1', s% alpha_RTI(1))
   if (s% i_alpha_RTI > 0) call emit_r(u, 'su_rti_1', 'out', 'xh_rti_nz', s% xh(s% i_alpha_RTI, nz))
   s% u_flag = .false.

   ! 15. interp_xa_to_pt
   x_res = interp_xa_to_pt(s% xa, 1, 5, nz, s% dq, 'oracle')
   call emit_r(u, 'su_interp_1', 'out', 'xa_pt_1_5', x_res)
   x_res = interp_xa_to_pt(s% xa, 0, 5, nz, s% dq, 'oracle_zero')
   call emit_r(u, 'su_interp_1', 'out', 'xa_pt_0_5', x_res)

   ! 16. total_angular_momentum
   s% rotation_flag = .false.
   call emit_r(u, 'su_jrot_1', 'out', 'j_off', total_angular_momentum(s))
   s% rotation_flag = .true.
   call emit_r(u, 'su_jrot_1', 'out', 'j_on', total_angular_momentum(s))
   s% rotation_flag = .false.

end subroutine run_private_and_utils_oracles
