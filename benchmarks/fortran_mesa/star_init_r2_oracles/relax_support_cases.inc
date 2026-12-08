! SPDX-License-Identifier: GPL-3.0-or-later
! Batch 7: relax & run_star_support oracle cases.

subroutine emit_relax_support_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir

   call emit_run_star_support_helpers(u, mdir, rdir)
   call emit_relax_driver_cases(u, mdir, rdir)
end subroutine emit_relax_support_cases

subroutine emit_run_star_support_helpers(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, res_code
   character(len=512) :: out_inlist
   logical :: pgstar_ok

   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   pgstar_ok = .false.

   ! 1. do_star_job_controls_before & do_star_job_controls_after (Tsurf/tau/rotation)
   call do_star_job_controls_before(id, s, .false., ierr)
   write(u, '(A,I0)') 'RSS_BEFORE' // char(9), ierr

   s% job% relax_Tsurf_factor = .true.
   s% job% relax_to_this_Tsurf_factor = 1.1_dp
   s% job% dlogTsurf_factor = 0.05_dp
   call do_star_job_controls_after(id, s, .false., pgstar_ok, ierr)
   write(u, '(A,I0,A,A)') 'RSS_AFTER' // char(9), ierr, char(9), to_hex(s% Tsurf_factor)
   s% job% relax_Tsurf_factor = .false.

   ! 2. after_step_loop (exercises adjust_tau_factor, relax_tau_factor, do_rotation_near_zams, do_rotation)
   s% job% adjust_tau_factor_to_surf_density = .true.
   s% job% base_for_adjust_tau_factor_to_surf_density = 1.0e-7_dp
   s% job% set_near_zams_omega_steps = 3
   s% job% new_omega = 1.0e-5_dp
   s% rotation_flag = .false.
   s% model_number = 5
   res_code = 0
   call after_step_loop(id, s% inlist_fname, .false., res_code, ierr)
   write(u, '(A,I0,A,A,A,A)') 'RSS_ASTEP' // char(9), ierr, char(9), to_hex(s% tau_factor), char(9), to_hex(s% omega(1))

   ! 3. resolve_inlist_fname (do not leak host path into TSV; check resolved length > 0)
   call resolve_inlist_fname(out_inlist, 'custom_inlist')
   write(u, '(A,L1)') 'RSS_INLIST' // char(9), len_trim(out_inlist) > 0

   call free_star(id, ierr)
end subroutine emit_run_star_support_helpers

subroutine emit_relax_driver_cases(u, mdir, rdir)
   integer, intent(in) :: u
   character(len=*), intent(in) :: mdir, rdir
   type(star_info), pointer :: s
   integer :: id, ierr, k, num_pts, rc
   real(dp), pointer :: xq(:), xa(:,:), jrot(:), ent(:)

   ! Down-mesh to ~150 zones so all relax drivers run in seconds
   call init_zams_star(mdir, rdir, 1.0_dp, s, id, ierr)
   s% okay_to_remesh = .true.
   s% mesh_delta_coeff = 8.0_dp
   rc = remesh(s)
   s% okay_to_remesh = .false.
   s% mesh_delta_coeff = 1.0_dp
   call set_vars(s, s% dt, ierr)
   call do_relax_num_steps(id, 1, 1.0e5_dp * secyer, ierr)
   write(u, '(A,I0,A,I0,A,A)') 'RLX_NSTEPS' // char(9), ierr, char(9), s% model_number, char(9), to_hex(s% dt)

   call do_relax_Y(id, 0.285_dp, 0.01_dp, 0.0_dp, 1.0_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_Y' // char(9), ierr, char(9), to_hex(s% xa(s% net_iso(ihe4), 1))

   call do_relax_Z(id, 0.019_dp, 0.1_dp, 0.0_dp, 1.0_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_Z' // char(9), ierr, char(9), to_hex(s% initial_z)

   call set_rotation_flag(id, .true., ierr)
   call star_set_uniform_omega(id, 1.0e-5_dp, ierr)
   call do_relax_uniform_omega(id, 1, 1.0e-6_dp, 1, 1.0e4_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_OMG' // char(9), ierr, char(9), to_hex(s% omega(1))

   call do_relax_tau_factor(id, 1.1_dp, 0.1_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_TAU' // char(9), ierr, char(9), to_hex(s% tau_factor)

   call do_relax_Tsurf_factor(id, 1.05_dp, 0.1_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_TSURF' // char(9), ierr, char(9), to_hex(s% Tsurf_factor)

   call do_relax_opacity_factor(id, 1.02_dp, 0.05_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_OPAC' // char(9), ierr, char(9), to_hex(s% opacity_factor)

   call do_relax_dxdt_nuc_factor(id, 0.9_dp, 0.9_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_DXDT' // char(9), ierr, char(9), to_hex(s% dxdt_nuc_factor)

   call do_relax_eps_nuc_factor(id, 0.9_dp, 0.9_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_EPSN' // char(9), ierr, char(9), to_hex(s% eps_nuc_factor)

   call do_relax_mass_scale(id, 1.01_dp, 0.02_dp, 1.0e4_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_MSC' // char(9), ierr, char(9), to_hex(s% mstar)

   call do_relax_mass(id, 1.011_dp, -6.0_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_MASS' // char(9), ierr, char(9), to_hex(s% mstar)

   s% accrete_same_as_surface = .false.
   s% accrete_given_mass_fractions = .false.
   s% accretion_h1 = 0.70_dp
   s% accretion_h2 = 0.0_dp
   s% accretion_he3 = 0.0_dp
   s% accretion_he4 = 0.28_dp
   s% accretion_zfracs = 3
   call do_relax_to_xaccrete(id, 1, ierr)
   write(u, '(A,I0,A,A)') 'RLX_XACC' // char(9), ierr, char(9), to_hex(s% xa(1, 1))

   call do_relax_irradiation(id, 1, 1.0e5_dp, 100.0_dp, 1.0e4_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_IRRAD' // char(9), ierr, char(9), to_hex(s% irradiation_flux)

   call do_relax_mass_change(id, 1, 0.0_dp, -1.0e-10_dp, 1.0e4_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_MDOT' // char(9), ierr, char(9), to_hex(s% mass_change)

   ! Composition, angular momentum, entropy target relaxes
   num_pts = 5
   allocate(xq(num_pts), xa(s% species, num_pts), jrot(num_pts), ent(num_pts))
   do k = 1, num_pts
      xq(k) = real(k - 1, dp) / real(num_pts - 1, dp)
      xa(:, k) = s% xa(:, 1)
      jrot(k) = 1.0e14_dp * (1.0_dp - xq(k))
      ent(k) = exp(s% lnS(s% nz / 2))
   end do
   call do_relax_composition(id, 1, num_pts, s% species, xa, xq, ierr)
   write(u, '(A,I0)') 'RLX_COMP' // char(9), ierr
   call do_relax_angular_momentum(id, 1, num_pts, jrot, xq, ierr)
   write(u, '(A,I0,A,A)') 'RLX_JROT' // char(9), ierr, char(9), to_hex(s% j_rot(s% nz / 2))
   call do_relax_entropy(id, 1, num_pts, ent, xq, ierr)
   write(u, '(A,I0,A,A)') 'RLX_ENT' // char(9), ierr, char(9), to_hex(s% lnS(s% nz / 2))
   deallocate(xq, xa, jrot, ent)
   call set_rotation_flag(id, .false., ierr)

   ! Limit / radiative core / opacity_max / max_surf_dq
   call do_relax_to_radiative_core(id, ierr)
   write(u, '(A,I0)') 'RLX_RADC' // char(9), ierr
   s% opacity_max = 10.0_dp
   call do_relax_opacity_max(id, 1.0e5_dp, 0.5_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_OPMAX' // char(9), ierr, char(9), to_hex(s% opacity_max)
   call do_relax_max_surf_dq(id, 1.0e-3_dp, 0.5_dp, ierr)
   write(u, '(A,I0,A,A)') 'RLX_MSDQ' // char(9), ierr, char(9), to_hex(s% max_surface_cell_dq)

   s% max_model_number = s% model_number + 1
   call do_relax_to_limit(id, .true., ierr)
   write(u, '(A,I0,A,I0)') 'RLX_LIM' // char(9), ierr, char(9), s% model_number

   call free_star(id, ierr)
end subroutine emit_relax_driver_cases
