! SPDX-License-Identifier: GPL-3.0-or-later
! Batch 2 oracle cases for gen_star_step_r2_oracles.f90 (#1574):
!   - ov_* : star/private/{overshoot,overshoot_exp,overshoot_step,overshoot_utils}.f90
!   - gd_* : star/private/gravity_darkening.f90
!   - ti_* : star/private/turb_info.f90 (set_gradT_excess_alpha)
!   - ev_* : star/private/evolve.f90 (set_age)
! Included inside the generator's `contains` section.

   subroutine emit_mix_misc_cases()
      call emit_overshoot_cases()
      call emit_gravity_darkening_cases()
      call emit_turb_excess_cases()
      call emit_evolve_age_cases()
   end subroutine emit_mix_misc_cases

   ! ------------------------------------------------------------------
   ! ov_*: overshoot, overshoot_exp, overshoot_step, overshoot_utils
   ! ------------------------------------------------------------------

   subroutine fill_overshoot_star(cid, star_mass_msun, limit_hp, ov_alpha, bunt_max, calc_b, calc_n2, d_min)
      character(len=*), intent(in) :: cid
      real(dp), intent(in) :: star_mass_msun, ov_alpha, bunt_max, d_min
      logical, intent(in) :: limit_hp, calc_b, calc_n2
      real(dp), parameter :: rr(NZ_MAX) = [7.0d10, 6.0d10, 5.0d10, 4.0d10, 3.0d10, 2.0d10, 1.0d10, 4.0d9]
      real(dp), parameter :: dq(NZ_MAX) = [0.04d0, 0.06d0, 0.10d0, 0.15d0, 0.15d0, 0.20d0, 0.15d0, 0.15d0]
      real(dp), parameter :: rho(NZ_MAX) = [1d-4, 5d-4, 2d-3, 1d-2, 5d-2, 2d-1, 1.0d0, 5.0d0]
      real(dp), parameter :: lnp(NZ_MAX) = [22.0d0, 24.0d0, 26.0d0, 28.0d0, 30.0d0, 32.0d0, 34.0d0, 36.0d0]
      real(dp), parameter :: lnd(NZ_MAX) = [-9.2d0, -7.6d0, -6.2d0, -4.6d0, -3.0d0, -1.6d0, 0.0d0, 1.6d0]
      real(dp), parameter :: hp(NZ_MAX) = [1.0d9, 2.0d9, 3.0d9, 4.0d9, 5.0d9, 6.0d9, 7.0d9, 8.0d9]
      real(dp), parameter :: mlt_l(NZ_MAX) = [2.0d9, 4.0d9, 6.0d9, 8.0d9, 1.0d10, 1.2d10, 1.4d10, 1.6d10]
      real(dp), parameter :: vc0(NZ_MAX) = [0d0, 0d0, 5d4, 8d4, 1.2d5, 1.6d5, 2.0d5, 2.4d5]
      real(dp), parameter :: dm0(NZ_MAX) = [0d0, 0d0, 1d14, 2.133333333333333d14, 4d14, 6.4d14, 9.333333333333333d14, 1.28d15]
      real(dp), parameter :: bb(NZ_MAX) = [0.2d0, 0.15d0, 0.02d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0]
      real(dp) :: xm, qq
      integer :: k

      call reset_star(NZ_MAX)
      xm = star_mass_msun * msun
      s% star_mass = star_mass_msun
      s% mstar = xm
      s% xmstar = xm
      s% M_center = 0d0
      s% R_center = 0d0
      s% mixing_length_alpha = 2.0d0
      s% limit_overshoot_Hp_using_size_of_convection_zone = limit_hp
      s% overshoot_alpha = ov_alpha
      s% overshoot_brunt_B_max = bunt_max
      s% calculate_Brunt_B = calc_b
      s% calculate_Brunt_N2 = calc_n2
      s% overshoot_D_min = d_min
      s% min_overshoot_q = 0d0

      call emit_real(cid, 'in', 'star_mass', star_mass_msun)
      call emit_real(cid, 'in', 'xmstar', xm)
      call emit_bool(cid, 'in', 'limit_hp', limit_hp)
      call emit_real(cid, 'in', 'overshoot_alpha', ov_alpha)
      call emit_real(cid, 'in', 'overshoot_brunt_B_max', bunt_max)
      call emit_bool(cid, 'in', 'calculate_Brunt_B', calc_b)
      call emit_bool(cid, 'in', 'calculate_Brunt_N2', calc_n2)
      call emit_real(cid, 'in', 'overshoot_D_min', d_min)

      qq = 1d0
      do k = 1, NZ_MAX
         s% dq(k) = dq(k)
         s% dm(k) = xm * dq(k)
         s% q(k) = qq
         qq = qq - dq(k)
         s% m(k) = xm * s% q(k)
         s% r(k) = rr(k)
         s% rho(k) = rho(k)
         s% lnPeos(k) = lnp(k)
         s% lnd(k) = lnd(k)
         s% cgrav(k) = standard_cgrav
         s% scale_height(k) = hp(k)
         s% alpha_mlt(k) = 2.0d0
         s% mlt_mixing_length(k) = mlt_l(k)
         s% conv_vel(k) = vc0(k)
         s% D_mix(k) = dm0(k)
         s% cdc(k) = 0d0
         s% mixing_type(k) = merge(1, 0, dm0(k) > 0d0)
         s% cz_bdy_dq(k) = 0.5d0 * dq(k)
         s% unsmoothed_brunt_B(k) = bb(k)
         call emit_real(cid, 'in', idx1('dq', k), s% dq(k))
         call emit_real(cid, 'in', idx1('r', k), s% r(k))
         call emit_real(cid, 'in', idx1('rho', k), s% rho(k))
         call emit_real(cid, 'in', idx1('lnPeos', k), s% lnPeos(k))
         call emit_real(cid, 'in', idx1('lnd', k), s% lnd(k))
         call emit_real(cid, 'in', idx1('cgrav', k), s% cgrav(k))
         call emit_real(cid, 'in', idx1('scale_height', k), s% scale_height(k))
         call emit_real(cid, 'in', idx1('mlt_mixing_length', k), s% mlt_mixing_length(k))
         call emit_real(cid, 'in', idx1('conv_vel', k), s% conv_vel(k))
         call emit_real(cid, 'in', idx1('D_mix', k), s% D_mix(k))
         call emit_real(cid, 'in', idx1('cz_bdy_dq', k), s% cz_bdy_dq(k))
         call emit_real(cid, 'in', idx1('unsmoothed_brunt_B', k), s% unsmoothed_brunt_B(k))
      end do

      ! Two boundaries:
      ! i=1: top of convective core at k=3 (loc=3, top=.true.), burn_H
      ! i=2: bottom of convective envelope at k=5 (loc=6, top=.false.), nonburn
      if (.not. associated(s% conv_bdy_loc)) allocate(s% conv_bdy_loc(4))
      if (.not. associated(s% conv_bdy_q)) allocate(s% conv_bdy_q(4))
      if (.not. associated(s% top_conv_bdy)) allocate(s% top_conv_bdy(4))
      if (.not. associated(s% burn_h_conv_region)) allocate(s% burn_h_conv_region(4))
      if (.not. associated(s% burn_he_conv_region)) allocate(s% burn_he_conv_region(4))
      if (.not. associated(s% burn_z_conv_region)) allocate(s% burn_z_conv_region(4))

      s% num_conv_boundaries = 2
      s% conv_bdy_loc(1) = 3
      s% top_conv_bdy(1) = .true.
      s% conv_bdy_q(1) = s% q(3) - s% cz_bdy_dq(3)
      s% burn_h_conv_region(1) = .true.
      s% burn_he_conv_region(1) = .false.
      s% burn_z_conv_region(1) = .false.

      s% conv_bdy_loc(2) = 6
      s% top_conv_bdy(2) = .false.
      s% conv_bdy_q(2) = s% q(5) - s% cz_bdy_dq(5)
      s% burn_h_conv_region(2) = .false.
      s% burn_he_conv_region(2) = .false.
      s% burn_z_conv_region(2) = .false.

      call emit_real(cid, 'in', 'conv_bdy_q1', s% conv_bdy_q(1))
      call emit_real(cid, 'in', 'conv_bdy_q2', s% conv_bdy_q(2))
   end subroutine fill_overshoot_star

   subroutine emit_overshoot_cases()
      use overshoot, only: add_overshooting
      use overshoot_exp, only: eval_overshoot_exp
      use overshoot_step, only: eval_overshoot_step
      use overshoot_utils, only: eval_conv_bdy_k, eval_conv_bdy_r, eval_conv_bdy_Hp, eval_over_bdy_params
      character(len=48) :: cid
      integer :: icase, i, k, k_cb, k_ob, k_a, k_b
      real(dp) :: r_cb, hp_cb, r_ob, d_ob, vc_ob, d_arr(NZ_MAX), vc_arr(NZ_MAX)

      ! 1. overshoot_utils across both boundaries and Hp limiting modes.
      do icase = 1, 3
         cid = cidn('ov_utils_', icase)
         if (icase == 1) then
            call fill_overshoot_star(cid, 3.0d0, .true., -1.0d0, 0d0, .true., .true., 1d-2)
         else if (icase == 2) then
            call fill_overshoot_star(cid, 3.0d0, .true., 0.8d0, 0d0, .true., .true., 1d-2)
         else
            call fill_overshoot_star(cid, 3.0d0, .false., -1.0d0, 0d0, .true., .true., 1d-2)
         end if
         do i = 1, 2
            call eval_conv_bdy_k(s, i, k_cb, ierr)
            if (ierr /= 0) stop 'eval_conv_bdy_k failed'
            call eval_conv_bdy_r(s, i, r_cb, ierr)
            if (ierr /= 0) stop 'eval_conv_bdy_r failed'
            call eval_conv_bdy_Hp(s, i, hp_cb, ierr)
            if (ierr /= 0) stop 'eval_conv_bdy_Hp failed'
            call eval_over_bdy_params(s, i, 0.05d0, k_ob, r_ob, d_ob, vc_ob, ierr)
            if (ierr /= 0) stop 'eval_over_bdy_params failed'
            call emit_int(cid, 'out', idx1('k_cb_', i), k_cb)
            call emit_real(cid, 'out', idx1('r_cb_', i), r_cb)
            call emit_real(cid, 'out', idx1('Hp_cb_', i), hp_cb)
            call emit_int(cid, 'out', idx1('k_ob_', i), k_ob)
            call emit_real(cid, 'out', idx1('r_ob_', i), r_ob)
            call emit_real(cid, 'out', idx1('D_ob_', i), d_ob)
            call emit_real(cid, 'out', idx1('vc_ob_', i), vc_ob)
         end do
      end do

      ! Extra eval_over_bdy_params branch where conv_vel has one zero face
      ! (k=2 has conv_vel=0, k=3 has conv_vel>0, and f0 pushes into k=2..3 or 3..4).
      cid = 'ov_bdy_onezero'
      call fill_overshoot_star(cid, 3.0d0, .false., -1.0d0, 0d0, .true., .true., 1d-2)
      ! Top bdy i=1 is in cell k=3; step back with f0=0.02 stays near k=3, whereas
      ! setting conv_vel(4)=0 tests the vc_k /= 0, vc_kp1 == 0 branch.
      s% conv_vel(4) = 0d0
      call eval_over_bdy_params(s, 1, 0.05d0, k_ob, r_ob, d_ob, vc_ob, ierr)
      if (ierr /= 0) stop 'eval_over_bdy_params onezero(1) failed'
      call emit_int(cid, 'out', 'k_ob_1', k_ob)
      call emit_real(cid, 'out', 'r_ob_1', r_ob)
      call emit_real(cid, 'out', 'D_ob_1', d_ob)
      call emit_real(cid, 'out', 'vc_ob_1', vc_ob)
      ! Bottom bdy i=2 is in cell k=5 (loc=6, top=.false.); set conv_vel(5)=0 to
      ! exercise vc_k == 0, vc_kp1 /= 0.
      s% conv_vel(5) = 0d0
      call eval_over_bdy_params(s, 2, 0.05d0, k_ob, r_ob, d_ob, vc_ob, ierr)
      if (ierr /= 0) stop 'eval_over_bdy_params onezero(2) failed'
      call emit_int(cid, 'out', 'k_ob_2', k_ob)
      call emit_real(cid, 'out', 'r_ob_2', r_ob)
      call emit_real(cid, 'out', 'D_ob_2', d_ob)
      call emit_real(cid, 'out', 'vc_ob_2', vc_ob)

      ! 2. eval_overshoot_exp and eval_overshoot_step (normal, mass taper, full off).
      do icase = 1, 3
         cid = cidn('ov_profiles_', icase)
         if (icase == 1) then
            call fill_overshoot_star(cid, 3.0d0, .false., -1.0d0, 0d0, .true., .true., 1d2)
         else if (icase == 2) then
            ! mid cosine taper between mass_full_off=1.2 and mass_full_on=2.0
            call fill_overshoot_star(cid, 1.55d0, .false., -1.0d0, 0d0, .true., .true., 1d2)
         else
            ! below mass_full_off=1.2 -> f = f0 = 0
            call fill_overshoot_star(cid, 1.0d0, .false., -1.0d0, 0d0, .true., .true., 1d2)
         end if
         s% overshoot_f(1) = 0.25d0
         s% overshoot_f0(1) = 0.05d0
         s% overshoot_D0(1) = 1d6
         s% overshoot_Delta0(1) = 1.0d0
         s% overshoot_mass_full_on(1) = 2.0d0
         s% overshoot_mass_full_off(1) = 1.2d0

         d_arr = 0d0; vc_arr = 0d0
         call eval_overshoot_exp(s, 1, 1, k_a, k_b, d_arr, vc_arr, ierr)
         if (ierr /= 0) stop 'eval_overshoot_exp failed'
         call emit_int(cid, 'out', 'exp_ka', k_a)
         call emit_int(cid, 'out', 'exp_kb', k_b)
         do k = k_a, k_b, -1
            call emit_real(cid, 'out', idx1('exp_D', k), d_arr(k))
            call emit_real(cid, 'out', idx1('exp_vc', k), vc_arr(k))
         end do

         d_arr = 0d0; vc_arr = 0d0
         call eval_overshoot_step(s, 2, 1, k_a, k_b, d_arr, vc_arr, ierr)
         if (ierr /= 0) stop 'eval_overshoot_step failed'
         call emit_int(cid, 'out', 'step_ka', k_a)
         call emit_int(cid, 'out', 'step_kb', k_b)
         do k = k_a, k_b, 1
            call emit_real(cid, 'out', idx1('step_D', k), d_arr(k))
            call emit_real(cid, 'out', idx1('step_vc', k), vc_arr(k))
         end do
      end do

      ! 3. add_overshooting (exp core + step shell + Brunt cutoff).
      do icase = 1, 2
         cid = cidn('ov_add_', icase)
         if (icase == 1) then
            call fill_overshoot_star(cid, 3.0d0, .true., -1.0d0, 0d0, .true., .true., 1d13)
         else
            call fill_overshoot_star(cid, 3.0d0, .true., -1.0d0, 0.1d0, .true., .true., 1d2)
         end if
         s% overshoot_scheme(1) = 'exponential'
         s% overshoot_zone_type(1) = 'burn_H'
         s% overshoot_zone_loc(1) = 'core'
         s% overshoot_bdy_loc(1) = 'top'
         s% overshoot_f(1) = 0.25d0
         s% overshoot_f0(1) = 0.05d0
         s% overshoot_D0(1) = 0d0
         s% overshoot_Delta0(1) = 1.0d0

         s% overshoot_scheme(2) = 'step'
         s% overshoot_zone_type(2) = 'nonburn'
         s% overshoot_zone_loc(2) = 'shell'
         s% overshoot_bdy_loc(2) = 'bottom'
         s% overshoot_f(2) = 0.25d0
         s% overshoot_f0(2) = 0.05d0
         s% overshoot_D0(2) = 1d6
         s% overshoot_Delta0(2) = 0.5d0

         call add_overshooting(s, ierr)
         if (ierr /= 0) stop 'add_overshooting failed'
         do k = 1, NZ_MAX
            call emit_real(cid, 'out', idx1('D_mix', k), s% D_mix(k))
            call emit_real(cid, 'out', idx1('cdc', k), s% cdc(k))
            call emit_real(cid, 'out', idx1('conv_vel', k), s% conv_vel(k))
            call emit_int(cid, 'out', idx1('mixing_type', k), s% mixing_type(k))
            call emit_real(cid, 'out', idx1('cz_bdy_dq', k), s% cz_bdy_dq(k))
         end do
      end do
   end subroutine emit_overshoot_cases

   ! ------------------------------------------------------------------
   ! gd_*: gravity_darkening.f90
   ! ------------------------------------------------------------------

   subroutine emit_gravity_darkening_cases()
      use gravity_darkening, only: gravity_darkening_Teff_coeff, gravity_darkening_L_coeff
      real(dp), parameter :: oms(7) = [-0.1d0, 0.0d0, 0.125d0, 0.525d0, 0.873d0, 1.0d0, 1.25d0]
      real(dp), parameter :: incs(7) = [-0.2d0, 0.0d0, 0.3d0, 0.7853981633974483d0, 1.2d0, 1.5707963267948966d0, 2.0d0]
      character(len=48) :: cid
      integer :: i, j

      do i = 1, size(oms)
         do j = 1, size(incs)
            cid = idx2('gd_pt_', i, j)
            call emit_real(cid, 'in', 'omega', oms(i))
            call emit_real(cid, 'in', 'inclination', incs(j))
            call emit_real(cid, 'out', 'Teff_coeff', gravity_darkening_Teff_coeff(oms(i), incs(j)))
            call emit_real(cid, 'out', 'L_coeff', gravity_darkening_L_coeff(oms(i), incs(j)))
         end do
      end do
   end subroutine emit_gravity_darkening_cases

   ! ------------------------------------------------------------------
   ! ti_*: turb_info::set_gradT_excess_alpha
   ! ------------------------------------------------------------------

   subroutine emit_turb_excess_cases()
      use turb_info, only: set_gradT_excess_alpha
      use chem_def, only: ih1, ihe4
      real(dp) :: betas(8), lams(8), tmp
      character(len=48) :: cid
      integer :: icase, k, h1, he4

      ! 12 cases covering early returns, all (beta, lambda) regions, and time smoothing.
      do icase = 1, 12
         cid = cidn('ti_alpha_', icase)
         call reset_star(NZ_MAX)
         s% okay_to_reduce_gradT_excess = .true.
         s% gradT_excess_max_center_h1 = 0.5d0
         s% gradT_excess_min_center_he4 = 0.1d0
         s% gradT_excess_lambda1 = 1.0d0
         s% gradT_excess_beta1 = 0.35d0
         s% gradT_excess_lambda2 = 0.5d0
         s% gradT_excess_beta2 = 0.25d0
         s% gradT_excess_dlambda = 0.1d0
         s% gradT_excess_dbeta = 0.1d0
         s% gradT_excess_age_fraction = 0.9d0
         s% gradT_excess_max_change = -1.0d0
         s% generations = 1
         s% gradT_excess_alpha_old = 0.5d0

         ! Default cell arrays with controlled min Pgas/Peos and Lrad/Ledd.
         do k = 1, NZ_MAX
            s% xa(:, k) = 0d0
            h1 = s% net_iso(ih1); he4 = s% net_iso(ihe4)
            if (h1 > 0) s% xa(h1, k) = 0.2d0
            if (he4 > 0) s% xa(he4, k) = 0.78d0
            s% cgrav(k) = standard_cgrav
            s% m_grav(k) = 10d0 * msun * real(NZ_MAX - k + 1, dp) / real(NZ_MAX, dp)
            s% dm_bar(k) = 1.0d33
            s% r(k) = 1.0d11 * real(NZ_MAX - k + 1, dp) / real(NZ_MAX, dp)
            s% T(k) = 5.0d6 * real(k, dp)
            s% Peos(k) = 1.0d15
            s% Pgas(k) = 0.8d15
         end do
         ! Put min Pgas/Peos at k=5.
         s% Pgas(5) = 0.25d15

         select case (icase)
         case (1)
            s% okay_to_reduce_gradT_excess = .false.
         case (2)
            s% xa(s% net_iso(ih1), NZ_MAX) = 0.7d0
         case (3)
            s% xa(s% net_iso(ihe4), NZ_MAX) = 0.05d0
         case (4)
            s% gradT_excess_lambda1 = -1.0d0
         case (5) ! lambda >= lambda1, beta <= beta1
            s% Pgas(5) = 0.15d15
            s% T(3) = 2.0d7; s% T(4) = 1.0d6
         case (6) ! lambda >= lambda1, beta1 < beta < beta1 + dbeta
            s% Pgas(5) = 0.32d15
            s% T(3) = 2.0d7; s% T(4) = 1.0d6
         case (7) ! lambda2 <= lambda < lambda1, beta_limit < beta < beta_limit + dbeta
            s% Pgas(5) = 0.27d15
            s% T(3) = 4.0d6; s% T(4) = 3.9d6; s% dm_bar(4) = 5.0d30
         case (8) ! lambda2 - dlambda < lambda < lambda2, beta2 < beta < beta2 + dbeta
            s% Pgas(5) = 0.24d15
            s% T(3) = 4.0d6; s% T(4) = 3.95d6; s% dm_bar(4) = 1.0d31
         case (9) ! lambda <= lambda2 - dlambda -> alpha = 0
            s% Pgas(5) = 0.20d15
         case (10) ! time smoothing with max_change cap (up)
            s% generations = 2
            s% gradT_excess_alpha_old = 0.2d0
            s% gradT_excess_max_change = 0.02d0
            s% Pgas(5) = 0.15d15
            s% T(3) = 2.0d7; s% T(4) = 1.0d6
         case (11) ! time smoothing with max_change cap (down)
            s% generations = 2
            s% gradT_excess_alpha_old = 0.8d0
            s% gradT_excess_max_change = 0.03d0
            s% Pgas(5) = 0.90d15
         case (12) ! snap > 0.9999 -> 1
            s% generations = 2
            s% gradT_excess_alpha_old = 0.99995d0
            s% Pgas(5) = 0.15d15
            s% T(3) = 2.0d7; s% T(4) = 1.0d6
         end select

         call emit_bool(cid, 'in', 'okay_to_reduce', s% okay_to_reduce_gradT_excess)
         call emit_real(cid, 'in', 'lambda1', s% gradT_excess_lambda1)
         call emit_real(cid, 'in', 'alpha_old', s% gradT_excess_alpha_old)
         call emit_real(cid, 'in', 'max_change', s% gradT_excess_max_change)
         call emit_int(cid, 'in', 'generations', s% generations)
         do k = 1, NZ_MAX
            call emit_real(cid, 'in', idx1('Pgas', k), s% Pgas(k))
            call emit_real(cid, 'in', idx1('Peos', k), s% Peos(k))
            call emit_real(cid, 'in', idx1('T', k), s% T(k))
            call emit_real(cid, 'in', idx1('r', k), s% r(k))
            call emit_real(cid, 'in', idx1('dm_bar', k), s% dm_bar(k))
            call emit_real(cid, 'in', idx1('m_grav', k), s% m_grav(k))
            call emit_real(cid, 'in', idx1('cgrav', k), s% cgrav(k))
            call emit_real(cid, 'in', idx1('xh1_', k), s% xa(s% net_iso(ih1), k))
            call emit_real(cid, 'in', idx1('xhe4_', k), s% xa(s% net_iso(ihe4), k))
         end do
         call emit_real(cid, 'in', 'xa1_nz', s% xa(1, NZ_MAX))

         s% gradT_excess_min_beta = -1d0
         s% gradT_excess_max_lambda = -1d0
         call set_gradT_excess_alpha(s, ierr)
         if (ierr /= 0) stop 'set_gradT_excess_alpha failed'
         call emit_real(cid, 'out', 'alpha', s% gradT_excess_alpha)
         call emit_real(cid, 'out', 'min_beta', s% gradT_excess_min_beta)
         call emit_real(cid, 'out', 'max_lambda', s% gradT_excess_max_lambda)
      end do
   end subroutine emit_turb_excess_cases

   ! ------------------------------------------------------------------
   ! ev_*: evolve::set_age
   ! ------------------------------------------------------------------

   subroutine emit_evolve_age_cases()
      use evolve, only: set_age
      real(dp), parameter :: ages(3) = [0d0, 4.57d9, 1.23456789d7]
      character(len=48) :: cid
      integer :: i

      call reset_star(NZ_MAX)
      do i = 1, size(ages)
         cid = cidn('ev_age_', i)
         call emit_real(cid, 'in', 'age', ages(i))
         call set_age(s% id, ages(i), ierr)
         if (ierr /= 0) stop 'set_age failed'
         call emit_real(cid, 'out', 'time', s% time)
         call emit_real(cid, 'out', 'star_age', s% star_age)
      end do
   end subroutine emit_evolve_age_cases
