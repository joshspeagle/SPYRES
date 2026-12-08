! SPDX-License-Identifier: GPL-3.0-or-later
! Batch 4: adjust_xyz, adjust_net, and extend_net oracle cases.

subroutine emit_adjust_xyz_net_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir

   call emit_adjust_xyz_cases(u, mdir, rdir)
   call emit_net_cases(u, mdir, rdir)
end subroutine emit_adjust_xyz_net_cases

subroutine emit_adjust_xyz_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, zf, j, k, nz, sp, iu
   real(dp), allocatable :: xa(:), xa_new(:)
   real(dp) :: y_avg, z_avg
   character(len=512) :: xa_file

   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   nz = s% nz
   sp = s% species
   allocate(xa(sp), xa_new(sp))

   ! 1. get_xa_for_standard_metals across all zfracs scales 1..10 and Custom (0)
   do zf = 0, 10
      if (zf == 0) then
         s% z_fraction_c = 0.2_dp
         s% z_fraction_n = 0.1_dp
         s% z_fraction_o = 0.5_dp
         s% z_fraction_ne = 0.1_dp
         s% z_fraction_mg = 0.1_dp
      end if
      call get_xa_for_standard_metals(s, sp, s% chem_id, s% net_iso, &
         0.70_dp, 0.0_dp, 1.0e-5_dp, 0.27999_dp, zf, .true., xa, ierr)
      write(u, '(A,I0,A,I0,8(A,A))') 'XYZ_STD' // char(9), zf, char(9), ierr, (char(9), to_hex(xa(j)), j=1,min(8,sp))
   end do

   ! 2. get_xa_for_accretion (same_as_surface, given_mass_fractions, standard)
   s% accrete_same_as_surface = .false.
   s% accrete_given_mass_fractions = .false.
   s% accretion_h1 = 0.72_dp
   s% accretion_h2 = 0.0_dp
   s% accretion_he3 = 1.0e-5_dp
   s% accretion_he4 = 0.25999_dp
   s% accretion_zfracs = 3
   call get_xa_for_accretion(s, xa, ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_ACC' // char(9), ierr, (char(9), to_hex(xa(j)), j=1,min(8,sp))

   ! 3. set_z, set_y, set_abundance_ratio
   call set_z(s, 0.015_dp, 1, nz, ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_SETZ' // char(9), ierr, (char(9), to_hex(s% xa(j, 1)), j=1,min(8,sp))
   call set_y(s, 0.30_dp, 1, nz, ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_SETY' // char(9), ierr, (char(9), to_hex(s% xa(j, 1)), j=1,min(8,sp))
   call set_abundance_ratio(id, ih1, ihe4, 2.5_dp, 1, nz, ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_RAT' // char(9), ierr, (char(9), to_hex(s% xa(j, 1)), j=1,min(8,sp))

   ! 4. do_replace, do_set_abundance, do_uniform_mix_section, do_uniform_mix_envelope_down_to_T
   call do_replace(s, ihe3, ihe4, 1, 10, ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_REP' // char(9), ierr, (char(9), to_hex(s% xa(j, 1)), j=1,min(8,sp))
   call do_set_abundance(s, io16, 0.01_dp, 1, 10, ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_SETAB' // char(9), ierr, (char(9), to_hex(s% xa(j, 1)), j=1,min(8,sp))
   call do_uniform_mix_section(s, sp, 1, 20, ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_MIX' // char(9), ierr, (char(9), to_hex(s% xa(j, 1)), j=1,min(8,sp))
   call do_uniform_mix_envelope_down_to_T(s, s% T(15), ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_MIXT' // char(9), ierr, (char(9), to_hex(s% xa(j, 1)), j=1,min(8,sp))

   ! 5. set_uniform_xa_from_file & do_change_to_xa_for_accretion
   xa_file = trim(rdir) // '/uniform_xa.txt'
   open(newunit=iu, file=trim(xa_file), status='replace', action='write', iostat=ierr)
   write(iu, '(A)') 'h1 0.68d0'
   write(iu, '(A)') 'he4 0.30d0'
   write(iu, '(A)') 'c12 0.01d0'
   write(iu, '(A)') 'o16 0.01d0'
   close(iu)
   call set_uniform_xa_from_file(id, xa_file, ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_FILE' // char(9), ierr, (char(9), to_hex(s% xa(j, 1)), j=1,min(8,sp))

   call do_change_to_xa_for_accretion(id, 1, 5, ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_CHACC' // char(9), ierr, (char(9), to_hex(s% xa(j, 1)), j=1,min(8,sp))

   ! 6. set_standard_composition & set_uniform_composition & set_composition
   call set_standard_composition(s, sp, 0.70_dp, 0.0_dp, 0.0_dp, 0.28_dp, 3, .true., ierr)
   write(u, '(A,I0,8(A,A))') 'XYZ_STDC' // char(9), ierr, (char(9), to_hex(s% xa(j, 1)), j=1,min(8,sp))
   xa_new = s% xa(:, 1)
   call set_uniform_composition(id, sp, xa_new, ierr)
   write(u, '(A,I0,A,A)') 'XYZ_UNIC' // char(9), ierr, char(9), to_hex(s% xa(1, nz))
   call set_composition(id, 1, 10, sp, xa_new, ierr)
   write(u, '(A,I0,A,A)') 'XYZ_SETC' // char(9), ierr, char(9), to_hex(s% xa(1, 5))

   deallocate(xa, xa_new)
   call free_star(id, ierr)
end subroutine emit_adjust_xyz_cases

subroutine emit_net_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, j, nz

   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   nz = s% nz
   call change_net(id, .true., 'pp_and_cno_extras.net', ierr)
   write(u, '(A,I0,A,I0,A,A)') 'NET_CHG' // char(9), ierr, char(9), s% species, char(9), trim(s% net_name)
   do j = 1, min(8, s% species)
      write(u, '(A,I0,A,A,A,A)') 'NET_XA' // char(9), j, char(9), trim(chem_isos% name(s% chem_id(j))), char(9), to_hex(s% xa(j, 1))
   end do

   call change_small_net(id, .false., 'basic.net', ierr)
   write(u, '(A,I0,A,I0,A,A)') 'NET_SM' // char(9), ierr, char(9), s% species, char(9), trim(s% net_name)

   ! Exercise check_adjust_net (writes into rdir/nets because CWD is rdir)
   s% job% min_x_for_keep = 1.0e-5_dp
   s% job% min_x_for_n = 1.0e-5_dp
   s% job% min_x_for_add = 1.0e-4_dp
   s% job% max_z_for_add = 14.0_dp
   s% job% max_n_for_add = 16.0_dp
   s% job% max_a_for_add = 30.0_dp
   call check_adjust_net(s, s% species, &
      s% job% min_x_for_keep, s% job% min_x_for_n, s% job% min_x_for_add, &
      s% job% max_z_for_add, s% job% max_n_for_add, s% job% max_a_for_add, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'NET_ADJ' // char(9), ierr, char(9), s% species, char(9), trim(s% net_name)
   call free_star(id, ierr)

   ! Exercise extend_net via before_step_loop: h_he_net -> co_net -> adv_net
   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   s% job% auto_extend_net = .true.
   s% job% h_he_net = 'basic.net'
   s% job% co_net = 'co_burn.net'
   s% job% adv_net = 'approx21.net'
   s% job% adjust_abundances_for_new_isos = .false.
   s% xa(s% net_iso(ic12), s% nz) = s% xa(s% net_iso(ic12), s% nz) + s% xa(s% net_iso(ih1), s% nz) + s% xa(s% net_iso(ihe4), s% nz)
   s% xa(s% net_iso(ih1), s% nz) = 0.0_dp
   s% xa(s% net_iso(ihe4), s% nz) = 0.0_dp
   s% xa_start(:, s% nz) = s% xa(:, s% nz)
   s% lnT(s% nz) = 8.5_dp * ln10
   s% lnd(s% nz) = 8.6_dp * ln10
   s% log_max_temperature = 8.5_dp
   s% log_center_density = 8.6_dp
   call before_step_loop(id, ierr)
   write(u, '(A,I0,A,I0,A,A,A,A)') 'NET_EXT1' // char(9), ierr, char(9), s% species, char(9), trim(s% net_name), char(9), to_hex(s% dt_next)
   s% lnT(s% nz) = 9.2_dp * ln10
   s% lnd(s% nz) = 9.2_dp * ln10
   s% log_max_temperature = 9.2_dp
   s% log_center_density = 9.2_dp
   call before_step_loop(id, ierr)
   write(u, '(A,I0,A,I0,A,A,A,A)') 'NET_EXT2' // char(9), ierr, char(9), s% species, char(9), trim(s% net_name), char(9), to_hex(s% dt_next)
   call free_star(id, ierr)
end subroutine emit_net_cases
