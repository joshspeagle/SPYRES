! SPDX-License-Identifier: GPL-3.0-or-later
! Batch 3 oracle cases for gen_star_step_r2_oracles.f90 (#1574):
!   - mx_* : star/private/mix_info.f90 (set_mixing_info, get_convection_sigmas,
!            set_cz_bdy_mass, set_dxdt_mix, and helpers)
!   - df_* : star/private/diffusion_procs.f90 (fixup, get_limit_coeffs, set_new_xa)
!            and star/private/element_diffusion.f90 (finish_element_diffusion)
! Included inside the generator's `contains` section.

   subroutine emit_mix_info_diff_cases()
      call emit_mix_info_cases()
      call emit_diffusion_proc_cases()
   end subroutine emit_mix_info_diff_cases

   ! ------------------------------------------------------------------
   ! mx_*: mix_info.f90
   ! ------------------------------------------------------------------

   subroutine emit_mix_info_cases()
      use mix_info, only: set_mixing_info, get_convection_sigmas, &
         set_cz_bdy_mass, set_dxdt_mix
      use chem_def, only: ipp, icno, i3alf, ih1, ihe4, ic12
      use const_def, only: no_mixing, convective_mixing, overshoot_mixing, &
         semiconvective_mixing, thermohaline_mixing
      integer, parameter :: NMX = 12
      real(dp) :: rr(NMX), dq(NMX), rho(NMX), tt(NMX), mm(NMX), qq, xm
      real(dp) :: hp(NMX), amlt(NMX), gr(NMX), gl(NMX), gf(NMX), vc(NMX), dm(NMX)
      integer :: mt(NMX)
      character(len=48) :: cid
      integer :: icase, k, j, ih, ihe, ic

      ! Use NZ_MAX=8 for clean consistency with other star cases.
      do icase = 1, 3
         cid = cidn('mx_setmix_', icase)
         call reset_star(NZ_MAX)
         xm = 2.0d0 * msun
         s% mstar = xm
         s% xmstar = xm
         s% star_mass = 2.0d0
         s% M_center = 0d0
         s% R_center = 0d0
         s% n_conv_regions = 0
         s% num_conv_boundaries = 0
         s% num_mix_boundaries = 0
         s% cz_bot_mass(:) = 0d0
         s% cz_top_mass(:) = 0d0
         s% remove_mixing_glitches = .true.
         s% okay_to_remove_mixing_singleton = .true.
         s% clip_D_limit = 1.0d-4
         s% min_convective_gap = merge(-1.0d0, 0.2d0, icase == 3)
         s% min_thermohaline_gap = 0.2d0
         s% min_semiconvection_gap = merge(-1.0d0, 0.2d0, icase == 3)
         s% min_thermohaline_dropout = 1.0d2
         s% max_dropout_gradL_sub_grada = 1.0d-2
         s% remove_embedded_semiconvection = .true.
         s% prune_bad_cz_min_Hp_height = 0d0
         s% prune_bad_cz_min_log_eps_nuc = -99d0
         s% T_mix_limit = merge(1.0d7, 0d0, icase == 1)
         s% set_min_D_mix = (icase == 1)
         s% min_D_mix = 1.0d3
         s% min_center_Ye_for_min_D_mix = 0.1d0
         s% mass_upper_limit_for_min_D_mix = 1.8d0
         s% mass_lower_limit_for_min_D_mix = 0.1d0
         s% set_min_D_mix_below_Tmax = .false.
         s% set_min_D_mix_in_H_He = (icase == 1)
         s% min_D_mix_in_H_He = 5.0d2
         if (icase == 2) then
            s% D_mix_zero_region_bottom_q = 0.35d0
            s% D_mix_zero_region_top_q = 0.48d0
            s% dq_D_mix_zero_at_H_He_crossover = 0.05d0
            s% dq_D_mix_zero_at_H_C_crossover = 0.05d0
         else
            s% D_mix_zero_region_bottom_q = 1d99
            s% D_mix_zero_region_top_q = -1d99
            s% dq_D_mix_zero_at_H_He_crossover = 0d0
            s% dq_D_mix_zero_at_H_C_crossover = 0d0
         end if

         qq = 1.0d0
         do k = 1, NZ_MAX
            s% dq(k) = 1.0d0 / real(NZ_MAX, dp)
            s% dm(k) = xm * s% dq(k)
            s% q(k) = qq
            qq = qq - s% dq(k)
            s% m(k) = xm * s% q(k)
            s% r(k) = 1.0d10 * real(NZ_MAX - k + 1, dp)
            s% rho(k) = 1.0d-2 * real(k * k, dp)
            s% T(k) = 4.0d6 * real(k, dp)
            s% lnT(k) = log(s% T(k))
            s% Peos(k) = 1.0d15
            s% grav(k) = 1.0d4
            s% scale_height(k) = 2.0d9
            s% alpha_mlt(k) = 2.0d0
            s% mlt_mixing_length(k) = 4.0d9
            s% ye(k) = 0.5d0
            s% eps_nuc(k) = 1.0d3
            s% eps_nuc_categories(:, k) = 0d0
            s% eps_nuc_categories(ipp, k) = 6.0d2
            s% eps_nuc_categories(icno, k) = 2.0d2
            s% eps_nuc_categories(i3alf, k) = 1.0d2
            s% xa(:, k) = 0d0
            ih = s% net_iso(ih1); ihe = s% net_iso(ihe4); ic = s% net_iso(ic12)
            if (k <= 4) then
               s% xa(ih, k) = 0.70d0; s% xa(ihe, k) = 0.28d0; s% xa(ic, k) = 0.02d0
            else
               s% xa(ih, k) = 0.05d0; s% xa(ihe, k) = 0.80d0; s% xa(ic, k) = 0.15d0
            end if
            s% X(k) = s% xa(ih, k)
            s% Y(k) = s% xa(ihe, k)
            s% gradr(k) = 0.4d0
            s% gradL(k) = 0.3d0
            s% grada_face(k) = 0.25d0
         end do

         ! Profile mixing_type across cells to exercise:
         !  - k=2: tiny mixing -> removed
         !  - k=3: convective, k=4: semiconvective island, k=5: convective -> embedded semiconvection
         !  - k=6: radiative gap, k=7: convective, k=8: convective core
         if (icase == 1) then
            s% mlt_mixing_type(1:8) = [no_mixing, convective_mixing, convective_mixing, &
               semiconvective_mixing, convective_mixing, no_mixing, convective_mixing, convective_mixing]
            s% mlt_D(1:8) = [0d0, 1.0d-6, 1.0d14, 1.0d10, 1.0d14, 0d0, 1.0d14, 1.0d14]
            s% gradL(5) = 0.2d0; s% gradr(5) = 0.5d0
            s% gradL(6) = 0.6d0; s% gradr(6) = 0.2d0
         else if (icase == 2) then
            ! Thermohaline with radiative gap and dropout
            s% mlt_mixing_type(1:8) = [no_mixing, thermohaline_mixing, no_mixing, &
               thermohaline_mixing, convective_mixing, no_mixing, thermohaline_mixing, no_mixing]
            s% mlt_D(1:8) = [0d0, 1.0d10, 0d0, 1.0d10, 1.0d14, 0d0, 1.0d10, 0d0]
            s% gradL(3) = 0.251d0; s% grada_face(3) = 0.250d0
            s% gradL(5) = 0.2d0; s% gradr(5) = 0.5d0
            s% gradL(6) = 0.6d0; s% gradr(6) = 0.2d0
         else
            ! Interior embedded semiconvection island at k=4 ([C,S,C,S,C,S,C,C])
            s% mlt_mixing_type(1:8) = [convective_mixing, semiconvective_mixing, convective_mixing, &
               semiconvective_mixing, convective_mixing, semiconvective_mixing, &
               convective_mixing, convective_mixing]
            s% mlt_D(1:8) = [1.0d14, 1.0d10, 1.0d14, 1.0d10, 1.0d14, 1.0d10, 1.0d14, 1.0d14]
         end if
         do k = 1, NZ_MAX
            s% mlt_vc(k) = merge(1.0d5, 0d0, s% mlt_D(k) > 0d0)
            s% mlt_cdc(k) = s% mlt_D(k) * (4d0 * 3.14159265358979323846d0 * s% r(k)**2 * s% rho(k))**2
         end do

         call emit_bool(cid, 'in', 'disable_gaps', icase == 3)
         call emit_bool(cid, 'in', 'skip_cz', icase == 2)
         call emit_real(cid, 'in', 'xmstar', s% xmstar)
         call emit_real(cid, 'in', 'T_mix_limit', s% T_mix_limit)
         call emit_bool(cid, 'in', 'set_min_D_mix', s% set_min_D_mix)
         call emit_bool(cid, 'in', 'set_min_D_mix_in_H_He', s% set_min_D_mix_in_H_He)
         do k = 1, NZ_MAX
            call emit_real(cid, 'in', idx1('dq', k), s% dq(k))
            call emit_real(cid, 'in', idx1('dm', k), s% dm(k))
            call emit_real(cid, 'in', idx1('q', k), s% q(k))
            call emit_real(cid, 'in', idx1('m', k), s% m(k))
            call emit_real(cid, 'in', idx1('r', k), s% r(k))
            call emit_real(cid, 'in', idx1('rho', k), s% rho(k))
            call emit_real(cid, 'in', idx1('T', k), s% T(k))
            call emit_real(cid, 'in', idx1('Peos', k), s% Peos(k))
            call emit_real(cid, 'in', idx1('grav', k), s% grav(k))
            call emit_real(cid, 'in', idx1('gradr', k), s% gradr(k))
            call emit_real(cid, 'in', idx1('gradL', k), s% gradL(k))
            call emit_real(cid, 'in', idx1('grada_face', k), s% grada_face(k))
            call emit_real(cid, 'in', idx1('mlt_D', k), s% mlt_D(k))
            call emit_real(cid, 'in', idx1('mlt_cdc', k), s% mlt_cdc(k))
            call emit_real(cid, 'in', idx1('mlt_vc', k), s% mlt_vc(k))
            call emit_int(cid, 'in', idx1('mlt_mixing_type', k), s% mlt_mixing_type(k))
            call emit_real(cid, 'in', idx1('xh1_', k), s% xa(ih, k))
            call emit_real(cid, 'in', idx1('xhe4_', k), s% xa(ihe, k))
            call emit_real(cid, 'in', idx1('xc12_', k), s% xa(ic, k))
         end do

         call set_mixing_info(s, icase == 2, ierr)
         if (ierr /= 0) stop 'set_mixing_info failed'

         do k = 1, NZ_MAX
            call emit_real(cid, 'out', idx1('D_mix', k), s% D_mix(k))
            call emit_real(cid, 'out', idx1('cdc', k), s% cdc(k))
            call emit_real(cid, 'out', idx1('conv_vel', k), s% conv_vel(k))
            call emit_int(cid, 'out', idx1('mixing_type', k), s% mixing_type(k))
            call emit_real(cid, 'out', idx1('cz_bdy_dq', k), s% cz_bdy_dq(k))
         end do
         call emit_int(cid, 'out', 'n_conv_regions', s% n_conv_regions)
         call emit_int(cid, 'out', 'num_conv_bdy', s% num_conv_boundaries)
         call emit_int(cid, 'out', 'num_mix_bdy', s% num_mix_boundaries)
         do k = 1, s% n_conv_regions
            call emit_real(cid, 'out', idx1('cz_bot_mass', k), s% cz_bot_mass(k))
            call emit_real(cid, 'out', idx1('cz_top_mass', k), s% cz_top_mass(k))
         end do
      end do

      ! get_convection_sigmas: low Tc (no taper) and high Tc (tapered via do1_region/do1)
      do icase = 1, 2
         cid = cidn('mx_sigmas_', icase)
         call reset_star(NZ_MAX)
         xm = 2.0d0 * msun
         s% mstar = xm; s% xmstar = xm
         s% mix_factor = 1.0d0
         s% sig_term_limit = 1.0d2
         s% Tcenter_max_for_sig_min_factor_full_off = 1.0d8
         s% Tcenter_min_for_sig_min_factor_full_on = 5.0d8
         s% sig_min_factor_for_high_Tcenter = 0.05d0
         s% delta_m_upper_for_sig_min_factor = 1.0d0 * msun
         s% delta_m_lower_for_sig_min_factor = 0.2d0 * msun
         s% max_delta_m_to_bdy_for_sig_min_factor = 0.4d0

         qq = 1.0d0
         do k = 1, NZ_MAX
            s% dq(k) = 1.0d0 / real(NZ_MAX, dp)
            s% dm(k) = xm * s% dq(k)
            s% q(k) = qq
            qq = qq - s% dq(k)
            s% m(k) = xm * s% q(k)
            s% r(k) = 1.0d10 * real(NZ_MAX - k + 1, dp)
            s% rho(k) = 1.0d-1 * real(k, dp)
            s% T(k) = merge(1.0d7, 3.0d8, icase == 1)
            s% D_mix(k) = merge(1.0d14, 0d0, k >= 3 .and. k <= 7 .and. k /= 5)
            s% xa(:, k) = 0d0
            s% xa(1, k) = 0.1d0 * real(k, dp)
            s% xa(3, k) = 1.0d0 - s% xa(1, k)
         end do
         if (.not. associated(s% mix_bdy_loc)) allocate(s% mix_bdy_loc(6))
         if (.not. associated(s% mix_bdy_q)) allocate(s% mix_bdy_q(6))
         if (.not. associated(s% top_mix_bdy)) allocate(s% top_mix_bdy(6))
         s% num_mix_regions = 2
         s% num_mix_boundaries = 4
         ! Region 1: kbot=7 -> ktop=6; Region 2: kbot=4 -> ktop=3
         s% mix_bdy_loc(1:4) = [7, 6, 4, 3]
         s% top_mix_bdy(1:4) = [.false., .true., .false., .true.]
         s% mix_bdy_q(1:4) = [s% q(7), s% q(6), s% q(4), s% q(3)]

         call emit_real(cid, 'in', 'xmstar', xm)
         call emit_real(cid, 'in', 'dt', 1.0d5)
         call emit_real(cid, 'in', 'Tc', s% T(NZ_MAX))
         do k = 1, NZ_MAX
            call emit_real(cid, 'in', idx1('dq', k), s% dq(k))
            call emit_real(cid, 'in', idx1('dm', k), s% dm(k))
            call emit_real(cid, 'in', idx1('q', k), s% q(k))
            call emit_real(cid, 'in', idx1('m', k), s% m(k))
            call emit_real(cid, 'in', idx1('r', k), s% r(k))
            call emit_real(cid, 'in', idx1('rho', k), s% rho(k))
            call emit_real(cid, 'in', idx1('D_mix', k), s% D_mix(k))
            call emit_real(cid, 'in', idx1('xh1_', k), s% xa(1, k))
            call emit_real(cid, 'in', idx1('xhe4_', k), s% xa(3, k))
         end do

         call get_convection_sigmas(s, 1.0d5, ierr)
         if (ierr /= 0) stop 'get_convection_sigmas failed'
         do k = 1, NZ_MAX
            call emit_real(cid, 'out', idx1('sig', k), s% sig(k))
         end do
      end do

      ! set_dxdt_mix
      cid = 'mx_dxdtmix_1'
      call reset_star(NZ_MAX)
      do k = 1, NZ_MAX
         s% dm(k) = 1.0d32 * real(k, dp)
         s% sig(k) = merge(0d0, 1.0d24 * real(k, dp), k == 1)
         do j = 1, NSP
            s% xa(j, k) = 0.01d0 * real(j + k, dp)
         end do
         call emit_real(cid, 'in', idx1('dm', k), s% dm(k))
         call emit_real(cid, 'in', idx1('sig', k), s% sig(k))
         do j = 1, NSP
            call emit_real(cid, 'in', idx2('xa_', k, j), s% xa(j, k))
         end do
      end do
      call set_dxdt_mix(s)
      do k = 1, NZ_MAX
         do j = 1, NSP
            call emit_real(cid, 'out', idx2('dxdt_', k, j), s% dxdt_mix(j, k))
         end do
      end do
   end subroutine emit_mix_info_cases

   ! ------------------------------------------------------------------
   ! df_*: diffusion_procs.f90 & element_diffusion.f90
   ! ------------------------------------------------------------------

   subroutine emit_diffusion_proc_cases()
      use diffusion_procs, only: fixup, get_limit_coeffs, set_new_xa
      use element_diffusion, only: finish_element_diffusion
      integer, parameter :: NZD = 6, NCD = 3, MD = 4
      real(dp) :: cell_dm(NZD), xtotal_init(NCD), lnt(NZD), sum_mass(NZD)
      real(dp) :: X(MD, NZD), mass(NCD, NZD), dx_dm(NCD, NZD)
      real(dp) :: bad_X, bad_sum, bad_Xsum, mtotal
      integer :: bad_j, bad_k, k_max
      real(dp) :: gamma(NZD), T(NZD), lim_face(NZD)
      integer :: class_id(NSP)
      real(dp) :: x_init_xa(NCD, NZD), x_xa(MD, NZD), xa(NSP, NZD)
      character(len=48) :: cid
      integer :: k, j

      ! 1. finish_element_diffusion
      cid = 'df_finish_1'
      call reset_star(NZ_MAX)
      do k = 1, NZ_MAX
         s% energy_start(k) = 1.5d16 * real(k, dp)
         s% energy(k) = 1.2d16 * real(k, dp)
         call emit_real(cid, 'in', idx1('energy_start', k), s% energy_start(k))
         call emit_real(cid, 'in', idx1('energy', k), s% energy(k))
      end do
      call emit_real(cid, 'in', 'dt', 1.0d7)
      call finish_element_diffusion(s, 1.0d7)
      do k = 1, NZ_MAX
         call emit_real(cid, 'out', idx1('eps_diffusion', k), s% eps_diffusion(k))
      end do

      ! 2. get_limit_coeffs
      cid = 'df_limcoeff_1'
      call reset_star(NZD)
      gamma = [1.0d0, 15.0d0, 40.0d0, 90.0d0, 140.0d0, 220.0d0]
      T = [1.0d7, 5.0d6, 2.0d6, 1.0d6, 5.0d5, 1.0d5]
      s% phase(1:NZD) = [0d0, 0d0, 0.25d0, 0.5d0, 0.8d0, 1.0d0]
      lim_face = 0d0
      call emit_real(cid, 'in', 'gamma_full_on', 10.0d0)
      call emit_real(cid, 'in', 'gamma_full_off', 160.0d0)
      call emit_real(cid, 'in', 'T_full_on', 4.0d6)
      call emit_real(cid, 'in', 'T_full_off', 2.0d5)
      do k = 1, NZD
         call emit_real(cid, 'in', idx1('gamma', k), gamma(k))
         call emit_real(cid, 'in', idx1('T', k), T(k))
         call emit_real(cid, 'in', idx1('phase', k), s% phase(k))
      end do
      call get_limit_coeffs(s, NZD, 1, NZD, 10.0d0, 160.0d0, 4.0d6, 2.0d5, &
         gamma, T, lim_face, k_max)
      call emit_int(cid, 'out', 'k_max', k_max)
      do k = 1, NZD
         call emit_real(cid, 'out', idx1('limit_coeffs_face', k), lim_face(k))
      end do

      ! 3. set_new_xa
      cid = 'df_setnewxa_1'
      class_id = [1, 1, 2, 2, 3, 3, 3, 3]
      do k = 1, NZD
         x_init_xa(:, k) = [0.7d0, 0.28d0, 0.02d0]
         x_xa(1:NCD, k) = [0.68d0, 0.29d0, 0.03d0]
         x_xa(MD, k) = 0d0
         xa(:, k) = [0.69d0, 0.01d0, 0.28d0, 0.004d0, 0.004d0, 0.008d0, 0.002d0, 0.002d0]
         do j = 1, NCD
            call emit_real(cid, 'in', idx2('X_init_', k, j), x_init_xa(j, k))
            call emit_real(cid, 'in', idx2('X_', k, j), x_xa(j, k))
         end do
         do j = 1, NSP
            call emit_real(cid, 'in', idx2('xa_', k, j), xa(j, k))
         end do
      end do
      call set_new_xa(NZD, 1, NZD, NSP, NCD, MD, class_id, x_init_xa, x_xa, cell_dm, xa)
      do k = 1, NZD
         do j = 1, NSP
            call emit_real(cid, 'out', idx2('xa_', k, j), xa(j, k))
         end do
      end do

      ! 4. fixup (triggers fix_negative_masses, fix_species_conservation,
      !    fix_single_point_extremes, get1_dX_dm, redistribute_mass, integrate_mass)
      cid = 'df_fixup_1'
      call reset_star(NZD)
      cell_dm = 1.0d30
      mtotal = sum(cell_dm)
      lnt = 15.0d0
      X = 0d0
      X(1, 1:NZD) = [0.70d0, 0.72d0, 0.65d0, 0.73d0, 0.70d0, 0.70d0]
      X(2, 1:NZD) = [0.28d0, 0.26d0, 0.33d0, 0.25d0, 0.28d0, 0.28d0]
      X(3, 1:NZD) = [0.02d0, 0.02d0, 0.02d0, 0.02d0, -1.0d-12, 0.04d0 + 1.0d-12]
      xtotal_init = [0.70d0, 0.28d0, 0.02d0]
      sum_mass = 0d0; mass = 0d0; dx_dm = 0d0
      call emit_real(cid, 'in', 'mtotal', mtotal)
      do j = 1, NCD
         call emit_real(cid, 'in', idx1('xtotal_init', j), xtotal_init(j))
      end do
      do k = 1, NZD
         call emit_real(cid, 'in', idx1('cell_dm', k), cell_dm(k))
         call emit_real(cid, 'in', idx1('lnT', k), lnt(k))
         do j = 1, NCD
            call emit_real(cid, 'in', idx2('X_', k, j), X(j, k))
         end do
      end do
      call fixup(s, NZD, NCD, MD, 1, NZD, 1, -1.0d-4, 1.0d-9, 1.0d-6, &
         cell_dm, mtotal, xtotal_init, X, lnt, sum_mass, mass, dx_dm, &
         bad_j, bad_k, bad_X, bad_sum, bad_Xsum, ierr)
      if (ierr /= 0) stop 'fixup failed'
      do k = 1, NZD
         call emit_real(cid, 'out', idx1('sum_mass', k), sum_mass(k))
         do j = 1, NCD
            call emit_real(cid, 'out', idx2('X_', k, j), X(j, k))
            call emit_real(cid, 'out', idx2('mass_', k, j), mass(j, k))
            call emit_real(cid, 'out', idx2('dX_dm_', k, j), dx_dm(j, k))
         end do
      end do
   end subroutine emit_diffusion_proc_cases
