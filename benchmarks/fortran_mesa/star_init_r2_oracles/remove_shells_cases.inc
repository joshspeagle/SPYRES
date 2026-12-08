! SPDX-License-Identifier: GPL-3.0-or-later
! Batch 5: remove_shells oracle cases (center & surface excision + fallback).

subroutine emit_remove_shells_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir

   call emit_remove_center_cases(u, mdir, rdir)
   call emit_remove_surface_cases(u, mdir, rdir)
end subroutine emit_remove_shells_cases

subroutine emit_remove_center_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, k, nz_pre

   ! 1. Basic center excision methods on 1.0 Msun ZAMS
   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   nz_pre = s% nz
   call do_remove_center_at_cell_k(id, nz_pre - 5, ierr)
   write(u, '(A,I0,A,I0,A,A,A,A)') 'RC_K' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center), char(9), to_hex(s% R_center)
   call do_remove_inner_fraction_q(id, 0.90_dp, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_Q' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% xmstar)
   call do_remove_center_by_temperature(id, s% T(s% nz - 5), ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_T' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center)
   call do_remove_center_by_entropy(id, 20.0_dp, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_S' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center)
   call do_remove_center_by_he4(id, 0.25_dp, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_HE4' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center)
   call do_remove_center_by_logRho(id, s% lnd(s% nz - 3) / ln10, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_RHO' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center)
   call do_limit_center_logP(id, s% lnPeos(s% nz - 3) / ln10, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_LOGP' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center)
   call do_remove_center_by_ye(id, 0.90_dp, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_YE' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center)
   call do_remove_center_by_radius_cm(id, s% r(s% nz - 3), ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_RCM' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center)
   call do_remove_center_by_mass_gm(id, s% m(s% nz - 3), ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_MGM' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center)
   call free_star(id, ierr)

   ! 2. Velocity & fallback center excision
   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   call set_v_flag(id, .true., ierr)
   do k = 1, s% nz
      s% v(k) = -1.0e5_dp * real(k, dp)
      s% xh(s% i_v, k) = s% v(k)
   end do
   s% v(s% nz - 4) = -5.0e8_dp
   s% xh(s% i_v, s% nz - 4) = -5.0e8_dp
   call do_remove_center_at_inner_max_abs_v(id, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_VMAX' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% v_center)
   call do_remove_center_by_infall_kms(id, 10.0_dp, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_INFALL' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% v_center)
   call do_zero_inner_v_by_mass_gm(id, s% m(s% nz - 2), ierr)
   write(u, '(A,I0,A,A)') 'RC_ZEROV' // char(9), ierr, char(9), to_hex(s% v(s% nz))
   ! Fallback speed criterion
   s% job% fallback_check_total_energy = .false.
   s% job% remove_fallback_speed_limit = 0.5_dp
   s% v(s% nz - 2 : s% nz) = -2.0_dp * s% csound(s% nz - 2 : s% nz)
   call do_remove_fallback(id, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_FB_SPD' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center)
   ! Fallback total-energy criterion
   s% job% fallback_check_total_energy = .true.
   s% energy(s% nz - 1 : s% nz) = 1.0e10_dp
   s% v(s% nz - 1 : s% nz) = 0.0_dp
   call do_remove_fallback(id, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RC_FB_E' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% M_center)
   call free_star(id, ierr)

   ! 3. Heavy-isotope center excision (approx21_plus_co56.net for c12_o16, si28, co56_ni56, fe_core)
   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   call change_net(id, .true., 'approx21_plus_co56.net', ierr)
   s% xa(s% net_iso(ic12), s% nz - 5 : s% nz) = 0.3_dp
   s% xa(s% net_iso(io16), s% nz - 5 : s% nz) = 0.3_dp
   call do_remove_center_by_c12_o16(id, 0.5_dp, ierr)
   write(u, '(A,I0,A,I0)') 'RC_C12O16' // char(9), ierr, char(9), s% nz
   s% xa(s% net_iso(isi28), s% nz - 4 : s% nz) = 0.5_dp
   call do_remove_center_by_si28(id, 0.4_dp, ierr)
   write(u, '(A,I0,A,I0)') 'RC_SI28' // char(9), ierr, char(9), s% nz
   s% xa(s% net_iso(ico56), s% nz - 3 : s% nz) = 0.2_dp
   s% xa(s% net_iso(ini56), s% nz - 3 : s% nz) = 0.2_dp
   call do_remove_center_to_reduce_co56_ni56(id, 0.3_dp, ierr)
   write(u, '(A,I0,A,I0)') 'RC_CONI' // char(9), ierr, char(9), s% nz
   s% fe_core_k = s% nz - 2
   call do_remove_fe_core(id, ierr)
   write(u, '(A,I0,A,I0)') 'RC_FE' // char(9), ierr, char(9), s% nz
   call free_star(id, ierr)
end subroutine emit_remove_center_cases

subroutine emit_remove_surface_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, k

   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   call do_remove_surface_at_cell_k(id, 5, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RS_K' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% mstar)
   call do_remove_surface_by_q(id, 0.99_dp, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RS_Q' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% mstar)
   call do_remove_surface_by_mass_gm(id, s% m(4), ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RS_MGM' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% mstar)
   call do_remove_surface_by_radius_cm(id, s% r(4), ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RS_RCM' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% mstar)
   call do_remove_surface_by_pressure(id, s% Peos(4), ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RS_P' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% mstar)
   call do_remove_surface_by_optical_depth(id, s% tau(4), ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RS_TAU' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% mstar)
   call do_remove_surface_by_density(id, 1.0e10_dp, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RS_RHO' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% mstar)
   s% xa(s% net_iso(ih1), 1:3) = 0.01_dp
   call set_vars(s, s% dt, ierr)
   call do_remove_surface_at_he_core_boundary(id, 0.1_dp, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RS_HE' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% mstar)

   ! Velocity-based surface removal
   call set_v_flag(id, .true., ierr)
   do k = 1, 3
      s% v(k) = 1.0e9_dp
   end do
   call do_remove_surface_by_v_surf_km_s(id, 100.0_dp, ierr)
   write(u, '(A,I0,A,I0)') 'RS_VKMS' // char(9), ierr, char(9), s% nz
   s% v(1:2) = 10.0_dp * s% csound(1:2)
   call do_remove_surface_by_v_surf_div_cs(id, 2.0_dp, ierr)
   write(u, '(A,I0,A,I0)') 'RS_VCS' // char(9), ierr, char(9), s% nz
   s% v(1:2) = 1.0e10_dp
   call do_remove_surface_by_v_surf_div_v_escape(id, 0.5_dp, ierr)
   write(u, '(A,I0,A,I0)') 'RS_VESC' // char(9), ierr, char(9), s% nz

   ! do_relax_to_star_cut (2 steps for speed)
   s% job% num_steps_to_relax_composition = 2
   call do_relax_to_star_cut(id, 10, .false., .false., .true., ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RS_CUT' // char(9), ierr, char(9), s% nz, char(9), to_hex(s% mstar)
   call free_star(id, ierr)
end subroutine emit_remove_surface_cases
