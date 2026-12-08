! SPDX-License-Identifier: GPL-3.0-or-later
! Part 2 of gen_star_io_r2_oracles:
!   - report.f90: do_report (including set_mass_conv_core, set_mass_semiconv_core,
!     center_omega_div_omega_crit, find_conv_mx_regions, find_mx_regions),
!     set_power_info (including center_value_eps_burn), set_min_gamma1,
!     get_core_info, set_core_info, get_info_at_q (interp2, interp3),
!     clear_core_info, get_mass_info, get_info_at_surface,
!     get_mach1_location_info, get_mixing_regions, get_burn_zone_info (find_epsnuc_zone)

subroutine emit_report_cases(s, id, u)
   use report
   use chem_def, only: num_categories
   type(star_info), pointer :: s
   integer, intent(in) :: id, u

   integer :: i, ierr, k_dummy, mach1_k, kbdy
   real(dp) :: bdy_m, bdy_r, bdy_lgT, bdy_lgRho, bdy_L, bdy_v, bdy_time
   real(dp) :: bdy_omega, bdy_omega_div_omega_crit
   real(dp) :: bdy_lgP, bdy_g, bdy_X, bdy_Y, bdy_scale_height
   real(dp) :: bdy_dlnX_dr, bdy_dlnY_dr, bdy_dlnRho_dr
   real(dp) :: mach1_mass, mach1_q, mach1_radius, mach1_velocity, mach1_csound
   real(dp) :: mach1_lgT, mach1_lgRho, mach1_lgP, mach1_gamma1, mach1_entropy, mach1_tau
   real(dp) :: c_m, c_r, c_lgT, c_lgRho, c_L, c_v, c_om, c_omc
   character(len=64) :: cnames(3), keybuf
   integer :: cidx

   cnames(1) = 'ms_16'
   cnames(2) = 'rot_v_16'
   cnames(3) = 'core_u_16'

   do cidx = 1, 3
      call setup_snapshot(s, id, cidx)
      call emit_snapshot_inputs(s, u, 'report', trim(cnames(cidx)))

      ! set_power_info (and center_value_eps_burn)
      call set_power_info(s)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'power_nuc_burn', s% power_nuc_burn)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'power_h_burn', s% power_h_burn)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'power_he_burn', s% power_he_burn)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'power_z_burn', s% power_z_burn)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'power_photo', s% power_photo)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'power_nuc_neutrinos', s% power_nuc_neutrinos)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'power_nonnuc_neutrinos', s% power_nonnuc_neutrinos)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'power_neutrinos', s% power_neutrinos)
      do i = 1, num_categories
         write(keybuf, '("L_by_category:",I0)') i
         call emit_real(u, 'report', trim(cnames(cidx)), 'out', trim(keybuf), s% L_by_category(i))
         write(keybuf, '("center_eps_burn:",I0)') i
         call emit_real(u, 'report', trim(cnames(cidx)), 'out', trim(keybuf), s% center_eps_burn(i))
      end do

      ! do_report (covers set_min_gamma1, get_mass_info, get_core_info, set_core_info,
      ! clear_core_info, get_mixing_regions, set_mass_conv_core, set_mass_semiconv_core,
      ! find_conv_mx_regions, find_mx_regions, get_burn_zone_info, find_epsnuc_zone,
      ! center_omega_div_omega_crit)
      call do_report(s, ierr)
      call emit_int(u, 'report', trim(cnames(cidx)), 'out', 'do_report_ierr', ierr)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'min_gamma1', s% min_gamma1)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mass_conv_core', s% mass_conv_core)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mass_semiconv_core', s% mass_semiconv_core)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'conv_mx1_top', s% conv_mx1_top)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'conv_mx1_bot', s% conv_mx1_bot)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'conv_mx2_top', s% conv_mx2_top)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'conv_mx2_bot', s% conv_mx2_bot)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'conv_mx1_top_r', s% conv_mx1_top_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'conv_mx1_bot_r', s% conv_mx1_bot_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'conv_mx2_top_r', s% conv_mx2_top_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'conv_mx2_bot_r', s% conv_mx2_bot_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mx1_top', s% mx1_top)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mx1_bot', s% mx1_bot)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mx2_top', s% mx2_top)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mx2_bot', s% mx2_bot)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mx1_top_r', s% mx1_top_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mx1_bot_r', s% mx1_bot_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mx2_top_r', s% mx2_top_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mx2_bot_r', s% mx2_bot_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'center_omega', s% center_omega)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'center_omega_div_omega_crit', s% center_omega_div_omega_crit)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'photosphere_r', s% photosphere_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'photosphere_L', s% photosphere_L)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'Teff', s% Teff)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'photosphere_acoustic_r', s% photosphere_acoustic_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'delta_nu', s% delta_nu)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'nu_max', s% nu_max)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'delta_Pg', s% delta_Pg)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'kh_timescale', s% kh_timescale)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'nuc_timescale', s% nuc_timescale)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'dynamic_timescale', s% dynamic_timescale)

      ! get_mass_info outputs
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'star_mass_h1', s% star_mass_h1)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'star_mass_he3', s% star_mass_he3)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'star_mass_he4', s% star_mass_he4)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'star_mass_c12', s% star_mass_c12)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'star_mass_n14', s% star_mass_n14)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'star_mass_o16', s% star_mass_o16)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'star_mass_ne20', s% star_mass_ne20)

      ! core masses & boundary k
      call emit_int(u, 'report', trim(cnames(cidx)), 'out', 'he_core_k', s% he_core_k)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'he_core_mass', s% he_core_mass)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'he_core_radius', s% he_core_radius)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'he_core_lgT', s% he_core_lgT)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'he_core_lgRho', s% he_core_lgRho)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'he_core_L', s% he_core_L)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'he_core_v', s% he_core_v)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'he_core_omega', s% he_core_omega)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'he_core_omega_div_omega_crit', s% he_core_omega_div_omega_crit)
      call emit_int(u, 'report', trim(cnames(cidx)), 'out', 'co_core_k', s% co_core_k)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'co_core_mass', s% co_core_mass)
      call emit_int(u, 'report', trim(cnames(cidx)), 'out', 'one_core_k', s% one_core_k)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'one_core_mass', s% one_core_mass)
      call emit_int(u, 'report', trim(cnames(cidx)), 'out', 'fe_core_k', s% fe_core_k)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'fe_core_mass', s% fe_core_mass)
      call emit_int(u, 'report', trim(cnames(cidx)), 'out', 'neutron_rich_core_k', s% neutron_rich_core_k)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'neutron_rich_core_mass', s% neutron_rich_core_mass)

      ! burn_zone_mass(1:4, 1:3)
      do i = 1, 3
         write(keybuf, '("burn_zone_1:",I0)') i
         call emit_real(u, 'report', trim(cnames(cidx)), 'out', trim(keybuf), s% burn_zone_mass(1, i))
         write(keybuf, '("burn_zone_2:",I0)') i
         call emit_real(u, 'report', trim(cnames(cidx)), 'out', trim(keybuf), s% burn_zone_mass(2, i))
         write(keybuf, '("burn_zone_3:",I0)') i
         call emit_real(u, 'report', trim(cnames(cidx)), 'out', trim(keybuf), s% burn_zone_mass(3, i))
         write(keybuf, '("burn_zone_4:",I0)') i
         call emit_real(u, 'report', trim(cnames(cidx)), 'out', trim(keybuf), s% burn_zone_mass(4, i))
      end do

      ! mixing regions
      call emit_int(u, 'report', trim(cnames(cidx)), 'out', 'num_mixing_regions', s% num_mixing_regions)
      do i = 1, s% num_mixing_regions
         write(keybuf, '("mix_reg_type:",I0)') i
         call emit_int(u, 'report', trim(cnames(cidx)), 'out', trim(keybuf), s% mixing_region_type(i))
         write(keybuf, '("mix_reg_top:",I0)') i
         call emit_int(u, 'report', trim(cnames(cidx)), 'out', trim(keybuf), s% mixing_region_top(i))
         write(keybuf, '("mix_reg_bot:",I0)') i
         call emit_int(u, 'report', trim(cnames(cidx)), 'out', trim(keybuf), s% mixing_region_bottom(i))
      end do

      ! get_info_at_surface
      call get_info_at_surface(s, bdy_m, bdy_r, bdy_lgT, bdy_lgRho, bdy_L, bdy_v, bdy_time, &
         bdy_omega, bdy_omega_div_omega_crit)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'surf_bdy_time', bdy_time)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'surf_bdy_m', bdy_m)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'surf_bdy_r', bdy_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'surf_bdy_lgT', bdy_lgT)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'surf_bdy_lgRho', bdy_lgRho)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'surf_bdy_L', bdy_L)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'surf_bdy_v', bdy_v)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'surf_bdy_omega', bdy_omega)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'surf_bdy_omega_div_omega_crit', bdy_omega_div_omega_crit)

      ! get_info_at_q at q = 0.525 (interior interp2/interp3) and q = 1.0 (k=1) and q = 0.0 (zero)
      call get_info_at_q(s, 0.525_dp, kbdy, bdy_m, bdy_r, bdy_lgT, bdy_lgRho, bdy_L, bdy_v, &
         bdy_lgP, bdy_g, bdy_X, bdy_Y, bdy_scale_height, bdy_dlnX_dr, bdy_dlnY_dr, bdy_dlnRho_dr, &
         bdy_omega, bdy_omega_div_omega_crit)
      call emit_int(u, 'report', trim(cnames(cidx)), 'out', 'q525_kbdy', kbdy)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_m', bdy_m)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_r', bdy_r)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_lgT', bdy_lgT)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_lgRho', bdy_lgRho)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_L', bdy_L)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_v', bdy_v)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_lgP', bdy_lgP)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_g', bdy_g)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_X', bdy_X)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_Y', bdy_Y)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_scale_height', bdy_scale_height)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_dlnX_dr', bdy_dlnX_dr)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_dlnY_dr', bdy_dlnY_dr)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_dlnRho_dr', bdy_dlnRho_dr)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_omega', bdy_omega)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'q525_omega_div_omega_crit', bdy_omega_div_omega_crit)

      ! clear_core_info
      k_dummy = 5; c_m = 1.0_dp; c_r = 2.0_dp; c_lgT = 3.0_dp; c_lgRho = 4.0_dp
      c_L = 5.0_dp; c_v = 6.0_dp; c_om = 7.0_dp; c_omc = 0.5_dp
      call clear_core_info(k_dummy, c_m, c_r, c_lgT, c_lgRho, c_L, c_v, c_om, c_omc)
      call emit_int(u, 'report', trim(cnames(cidx)), 'out', 'cleared_k', k_dummy)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'cleared_m', c_m)

      ! get_mach1_location_info (both k_shock=4 interior and k_shock=16 center and k_shock=0 out-of-range)
      if (s% v_flag) then
         call get_mach1_location_info(s, .false., 4, s% v, 0.5_dp * (s% r(4) + s% r(5)), &
            mach1_mass, mach1_q, mach1_radius, mach1_velocity, mach1_csound, &
            mach1_lgT, mach1_lgRho, mach1_lgP, mach1_gamma1, mach1_entropy, mach1_tau, mach1_k)
      else if (s% u_flag) then
         call get_mach1_location_info(s, .false., 4, s% u, 0.5_dp * (s% r(4) + s% r(5)), &
            mach1_mass, mach1_q, mach1_radius, mach1_velocity, mach1_csound, &
            mach1_lgT, mach1_lgRho, mach1_lgP, mach1_gamma1, mach1_entropy, mach1_tau, mach1_k)
      else
         call get_mach1_location_info(s, .false., 4, s% v, 0.5_dp * (s% r(4) + s% r(5)), &
            mach1_mass, mach1_q, mach1_radius, mach1_velocity, mach1_csound, &
            mach1_lgT, mach1_lgRho, mach1_lgP, mach1_gamma1, mach1_entropy, mach1_tau, mach1_k)
      end if
      call emit_int(u, 'report', trim(cnames(cidx)), 'out', 'mach1_k', mach1_k)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_mass', mach1_mass)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_q', mach1_q)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_radius', mach1_radius)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_velocity', mach1_velocity)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_csound', mach1_csound)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_lgT', mach1_lgT)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_lgRho', mach1_lgRho)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_lgP', mach1_lgP)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_gamma1', mach1_gamma1)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_entropy', mach1_entropy)
      call emit_real(u, 'report', trim(cnames(cidx)), 'out', 'mach1_tau', mach1_tau)
   end do
end subroutine emit_report_cases
