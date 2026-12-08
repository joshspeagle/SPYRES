! SPDX-License-Identifier: GPL-3.0-or-later
! Batch 1: mass_utils (real(qp)), eps_mdot, and adjust_mass oracle cases.

subroutine emit_mass_utils_eps_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir

   call emit_mass_utils_grid(u)
   call emit_adjust_mass_and_eps_cases(u, mdir, rdir)
end subroutine emit_mass_utils_eps_cases

subroutine emit_mass_utils_grid(u)
   integer, intent(in) :: u
   integer, parameter :: nz = 6
   real(qp) :: dm1(nz), dm2(nz), dm3(nz)
   real(qp) :: mesh_intersects(2*nz), mass_flux(nz+1), delta_m
   integer :: ranges(2*nz, 2), i_min(0:nz), i_max(0:nz), j_min(nz), j_max(nz)
   type(non_rect_array) :: pf(0:nz)
   real(dp) :: vals_old(nz, 2), vals_new(nz, 2), vals_outside(2)
   real(qp) :: rm, rxm, amd, cpf
   integer :: i, j, k

   dm1 = [1.0e28_qp, 2.5e28_qp, 5.0e28_qp, 1.2e29_qp, 3.0e29_qp, 4.0e29_qp]
   dm2 = [1.5e28_qp, 2.0e28_qp, 4.5e28_qp, 1.5e29_qp, 2.5e29_qp, 4.0e29_qp]
   dm3 = [0.8e28_qp, 2.2e28_qp, 4.0e28_qp, 1.0e29_qp, 3.1e29_qp, 4.2e29_qp]

   ! 1. reconstruct_m / reconstruct_xm / accurate_mass_difference
   do j = 1, nz
      rm = reconstruct_m(dm1, nz, j)
      rxm = reconstruct_xm(dm1, nz, j)
      write(u, '(A,I0,A,A,A,A)') 'MU_RECON' // char(9), j, char(9), to_hex_qp(rm), char(9), to_hex_qp(rxm)
   end do
   do j = 1, nz + 1
      do k = 1, nz + 1
         amd = accurate_mass_difference(dm1, dm2, j, k, nz)
         write(u, '(A,I0,A,I0,A,A)') 'MU_AMD' // char(9), j, char(9), k, char(9), to_hex_qp(amd)
      end do
   end do

   ! 2. Case A: accretion (sum(dm2) > sum(dm1))
   call run_one_mass_utils_case(u, 'accrete', dm2, dm1, nz)
   ! 3. Case B: mass loss (sum(dm3) < sum(dm1))
   call run_one_mass_utils_case(u, 'loss', dm3, dm1, nz)
   ! 4. Case C: zero delta_m with internal rezone
   call run_one_mass_utils_case(u, 'rezone', [1.2e28_qp, 2.3e28_qp, 5.0e28_qp, 1.2e29_qp, 3.0e29_qp, 4.0e29_qp], dm1, nz)

end subroutine emit_mass_utils_grid

subroutine run_one_mass_utils_case(u, cid, dm_new, dm_old, nz)
   integer, intent(in) :: u, nz
   character(len=*), intent(in) :: cid
   real(qp), intent(in) :: dm_new(nz), dm_old(nz)
   real(qp) :: mesh_intersects(2*nz), mass_flux(nz+1), delta_m, cpf
   integer :: ranges(2*nz, 2), i_min(0:nz), i_max(0:nz), j_min(nz), j_max(nz)
   type(non_rect_array) :: pf(0:nz)
   real(dp) :: vals_old(nz, 2), vals_new(nz, 2), vals_outside(2)
   integer :: i, j

   call make_compressed_intersect(dm_new, dm_old, nz, mesh_intersects, ranges)
   do i = 1, 2*nz
      write(u, '(A,A,A,I0,A,I0,A,I0,A,A)') 'MU_CI' // char(9), trim(cid), char(9), i, char(9), &
         ranges(i, 1), char(9), ranges(i, 2), char(9), to_hex_qp(mesh_intersects(i))
   end do

   mass_flux(nz+1) = 0.0_qp
   do i = nz, 1, -1
      mass_flux(i) = mass_flux(i+1) + (dm_new(i) - dm_old(i))
   end do
   delta_m = mass_flux(1)
   if (delta_m /= 0.0_qp) then
      call prepare_pass_fraction(nz, delta_m, dm_new, mesh_intersects, ranges, i_min, i_max, pf)
      do j = 0, nz
         write(u, '(A,A,A,I0,A,I0,A,I0)') 'MU_IMINMAX' // char(9), trim(cid), char(9), j, char(9), i_min(j), char(9), i_max(j)
         do i = 1, nz
            cpf = compute_pass_fraction(i, j, i_min, i_max, pf)
            write(u, '(A,A,A,I0,A,I0,A,A)') 'MU_PF' // char(9), trim(cid), char(9), j, char(9), i, char(9), to_hex_qp(cpf)
         end do
      end do
      do j = 0, nz
         if (allocated(pf(j)% arr)) deallocate(pf(j)% arr)
      end do
   end if

   call find_j_ranges(nz, ranges, mass_flux, j_min, j_max)
   do i = 1, nz
      write(u, '(A,A,A,I0,A,I0,A,I0)') 'MU_JRNG' // char(9), trim(cid), char(9), i, char(9), j_min(i), char(9), j_max(i)
   end do

   do i = 1, nz
      vals_old(i, 1) = 0.70_dp - 0.05_dp * real(i - 1, dp)
      vals_old(i, 2) = 1.0e15_dp + 2.0e14_dp * real(i, dp)
   end do
   vals_outside = [0.74_dp, 3.0e15_dp]
   call integrate_conserved(vals_new, vals_old, vals_outside, dm_new, dm_old, nz, 2)
   do i = 1, nz
      write(u, '(A,A,A,I0,A,A,A,A)') 'MU_INT' // char(9), trim(cid), char(9), i, char(9), &
         to_hex(vals_new(i, 1)), char(9), to_hex(vals_new(i, 2))
   end do
end subroutine run_one_mass_utils_case

subroutine emit_adjust_mass_and_eps_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, k, j, icase
   real(dp) :: mdot_vals(2), dt_val

   mdot_vals = [3.0e-3_dp * msun / secyer, -3.0e-3_dp * msun / secyer]
   dt_val = 1.0e7_dp

   do icase = 1, 3
      call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
      if (icase <= 2) then
         s% mstar_dot = mdot_vals(icase)
         s% eps_mdot_leak_frac_factor = 1.0_dp
      else
         s% mstar_dot = -3.0e-3_dp * msun / secyer
         s% eps_mdot_leak_frac_factor = 0.05_dp
         call set_rotation_flag(id, .true., ierr)
         if (ierr /= 0) stop 'set_rotation_flag failed in adjust_mass'
         call star_set_uniform_omega(id, 1.0e-5_dp, ierr)
         if (ierr /= 0) stop 'star_set_uniform_omega failed in adjust_mass'
      end if
      s% dt = dt_val
      s% use_other_accreting_state = .false.
      s% use_other_j_for_adjust_J_lost = .false.

      ! Emit pre-adjust_mass state (selected zones + scalars)
      write(u, '(A,I0,A,I0,A,I0,A,A,A,A,A,A)') 'AM_PRE' // char(9), icase, char(9), s% nz, char(9), s% species, char(9), &
         to_hex(s% mstar), char(9), to_hex(s% mstar_dot), char(9), to_hex(s% dt)

      call do_adjust_mass(s, s% species, ierr)
      if (ierr /= 0) stop 'do_adjust_mass failed'
      call set_vars(s, s% dt, ierr)
      if (ierr /= 0) stop 'post-adjust_mass set_vars failed'
      call calculate_eps_mdot(s, s% dt, ierr)
      if (ierr /= 0) stop 'calculate_eps_mdot failed'

      write(u, '(A,I0,A,A,A,A,A,I0,A,I0,A,A,A,A)') 'AM_POST' // char(9), icase, char(9), &
         to_hex(s% mstar), char(9), to_hex(s% xmstar), char(9), s% k_below_const_q, char(9), s% k_const_mass, char(9), &
         to_hex(s% mdot_acoustic_surface), char(9), to_hex(s% mdot_adiabatic_surface)

      do k = 1, s% nz
         if (k <= 5 .or. k >= s% nz - 4 .or. mod(k, 25) == 0) then
            write(u, '(A,I0,A,I0,A,A,A,A,A,A,A,A,A,A)') 'AM_ZONE' // char(9), icase, char(9), k, char(9), &
               to_hex(s% q(k)), char(9), to_hex(s% dq(k)), char(9), to_hex(s% dm(k)), char(9), &
               to_hex(s% xa(1, k)), char(9), to_hex(s% eps_mdot(k))
         end if
      end do
      call free_star(id, ierr)
   end do
end subroutine emit_adjust_mass_and_eps_cases
