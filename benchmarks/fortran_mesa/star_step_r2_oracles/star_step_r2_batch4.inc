   ! ------------------------------------------------------------------
   ! Batch 4 oracle emitters (#1574):
   !   - rm_* : star/private/rotation_mix_info.f90, magnetic_diffusion.f90,
   !            mix_info.f90::update_rotation_mixing_info
   !   - jf_* : star/private/hydro_rotation.f90::compute_j_fluxes_and_extra_jdot
   !   - wn_* : star/private/winds.f90::set_mdot
   !   - cl_* : star/private/do_one_utils.f90::do_check_limits
   ! ------------------------------------------------------------------

   subroutine emit_batch4_cases()
      call emit_rotmix_cases()
      call emit_jflux_cases()
      call emit_winds_set_mdot_cases()
      call emit_check_limits_cases()
   end subroutine emit_batch4_cases

   ! rm_*: rotation_mix_info + magnetic_diffusion + update_rotation_mixing_info
   subroutine emit_rotmix_cases()
      use mix_info, only: update_rotation_mixing_info
      use star_def, only: result_reason_str
      use const_def, only: convective_mixing, no_mixing, pi4
      integer, parameter :: NMX = NZ_MAX
      character(len=48) :: cid
      integer :: icase, k
      real(dp) :: xm, qq, d_nr
      logical :: d_om

      do icase = 1, 2
         cid = cidn('rm_rotmix_', icase)
         call reset_star(NMX)
         d_om = (icase == 1)
         xm = 10.0d0 * msun
         s% mstar = xm
         s% xmstar = xm
         s% mstar_old = xm
         s% R_center = 0d0
         s% M_center = 0d0
         s% dt = 1.0d10
         s% rotation_flag = .true.
         s% D_omega_flag = d_om
         s% job% use_D_omega_for_am_nu_rot = d_om
         s% am_nu_rot_flag = .false.
         s% doing_relax = .false.
         s% doing_first_model_of_run = (icase == 2)
         s% prev_mesh_have_st_start_info = (icase == 1)
         s% prev_mesh_nz = NMX
         s% skip_rotation_in_convection_zones = (icase == 1)

         s% D_DSI_factor = 1.0d0
         s% D_SH_factor = 1.0d0
         s% D_SSI_factor = 1.0d0
         s% D_ES_factor = 1.0d0
         s% D_GSF_factor = 1.0d0
         s% D_ST_factor = 1.0d0
         s% D_visc_factor = 1.0d0
         s% am_D_mix_factor = 0.5d0
         s% am_nu_factor = 1.0d0
         s% am_nu_non_rotation_factor = 1.0d0
         s% am_nu_DSI_factor = 1.0d0
         s% am_nu_SH_factor = 1.0d0
         s% am_nu_SSI_factor = 1.0d0
         s% am_nu_ES_factor = 1.0d0
         s% am_nu_GSF_factor = 1.0d0
         s% am_nu_ST_factor = 1.0d0
         s% am_nu_visc_factor = 1.0d0
         s% am_nu_omega_rot_factor = 1.0d0
         s% am_nu_omega_non_rot_factor = 1.0d0
         s% am_nu_j_rot_factor = 1.0d0
         s% am_nu_j_non_rot_factor = 1.0d0
         s% smooth_D_DSI = merge(1, 0, icase == 1)
         s% smooth_D_SH = merge(1, 0, icase == 1)
         s% smooth_D_SSI = 0
         s% smooth_D_ES = 0
         s% smooth_D_GSF = 0
         s% smooth_D_ST = merge(1, 0, icase == 1)
         s% smooth_nu_ST = merge(1, 0, icase == 1)
         s% smooth_D_omega = merge(1, 0, icase == 1)
         s% smooth_am_nu_rot = 0
         s% D_mix_rotation_max_logT_full_on = 10.0d0
         s% D_mix_rotation_min_logT_full_off = 12.0d0
         s% D_mix_rotation_min_tau_full_off = 0.2d0
         s% D_mix_rotation_min_tau_full_on = 2.0d0

         qq = 1.0d0
         do k = 1, NMX
            s% dq(k) = 1.0d0 / real(NMX, dp)
            s% dm(k) = xm * s% dq(k)
            s% q(k) = qq
            qq = qq - s% dq(k)
            s% m(k) = xm * s% q(k)
            s% cgrav(k) = standard_cgrav
            s% r(k) = 5.0d10 * real(NMX - k + 1, dp)
            s% rmid(k) = s% r(k) - 2.5d10
            s% grav(k) = s% cgrav(k) * s% m(k) / (s% r(k) * s% r(k))
            s% L(k) = 1.0d36 * (1.0d0 + 0.1d0 * real(NMX - k, dp))
            ! Differential rotation with negative domega_dlnr and decreasing j_rot inward.
            s% omega(k) = 1.0d-4 * (1.0d0 + 0.4d0 * real(k - 1, dp))
            s% j_rot(k) = 0.6666666666666666d0 * s% r(k) * s% r(k) * s% omega(k)
            s% i_rot(k)% val = 0.6666666666666666d0 * s% r(k) * s% r(k)
            s% gradT(k) = 0.15d0 + 0.01d0 * real(k, dp)
            s% grada_face(k) = 0.25d0
            s% eps_nuc(k) = 1.0d4 * real(k, dp)
            s% eps_nuc_neu_total(k) = 1.0d1
            s% non_nuc_neu(k) = 1.0d0
            s% csound(k) = 5.0d7
            ! Hit multiple xlg regimes in magnetic_diffusion:
            !   icase=1: xlg < -1.5 (sige1) & transition [-1.5, 0] (sige1 + sige2)
            !   icase=2: xlg in (0, 0.5) (sige2) & transition
            if (icase == 1) then
               if (k <= 4) then
                  s% rho(k) = 1.0d-2 * real(k, dp)
                  s% T(k) = 2.0d7
                  s% abar(k) = 2.0d0
                  s% zbar(k) = 1.5d0
               else
                  s% rho(k) = 1.0d2
                  s% T(k) = 1.0d7
                  s% abar(k) = 8.0d0
                  s% zbar(k) = 4.0d0
               end if
            else
               if (k <= 4) then
                  s% rho(k) = 1.0d3
                  s% T(k) = 2.0d7
                  s% abar(k) = 12.0d0
                  s% zbar(k) = 6.0d0
               else
                  s% rho(k) = 1.0d2
                  s% T(k) = 1.0d7
                  s% abar(k) = 8.0d0
                  s% zbar(k) = 4.0d0
               end if
            end if
            s% lnT(k) = log(s% T(k))
            s% Peos(k) = 1.0d15 * real(k, dp)
            s% cp(k) = 2.5d8
            s% Cv(k) = 1.5d8
            s% chiRho(k) = 1.0d0
            s% chiT(k) = 1.0d0
            s% opacity(k) = 0.35d0
            s% gamma1(k) = 5.0d0 / 3.0d0
            s% ye(k) = 0.5d0
            s% tau(k) = 0.05d0 * (4.0d0 ** real(k - 1, dp))
            ! Instability-favorable grad_density & grad_temperature & brunt_B.
            s% grad_density(k) = 0.55d0
            s% grad_temperature(k) = 0.25d0
            s% smoothed_brunt_B(k) = 1.0d-3 * real(k, dp)
            if (k == NMX .and. icase == 1) then
               s% mixing_type(k) = convective_mixing
               d_nr = 1.0d14
            else
               s% mixing_type(k) = no_mixing
               d_nr = 1.0d2 * real(k, dp)
            end if
            s% D_mix_non_rotation(k) = d_nr
            s% D_mix(k) = d_nr
            s% prev_mesh_dq(k) = s% dq(k)
            s% prev_mesh_D_ST_start(k) = 1.0d6
            s% prev_mesh_nu_ST_start(k) = 1.0d6
         end do

         call emit_bool(cid, 'in', 'd_omega_flag', s% D_omega_flag)
         call emit_bool(cid, 'in', 'doing_first', s% doing_first_model_of_run)
         call emit_bool(cid, 'in', 'prev_st', s% prev_mesh_have_st_start_info)
         call emit_bool(cid, 'in', 'skip_cz', s% skip_rotation_in_convection_zones)
         call emit_real(cid, 'in', 'xmstar', s% xmstar)
         call emit_real(cid, 'in', 'dt', s% dt)
         do k = 1, NMX
            call emit_real(cid, 'in', idx1('dq', k), s% dq(k))
            call emit_real(cid, 'in', idx1('dm', k), s% dm(k))
            call emit_real(cid, 'in', idx1('q', k), s% q(k))
            call emit_real(cid, 'in', idx1('m', k), s% m(k))
            call emit_real(cid, 'in', idx1('r', k), s% r(k))
            call emit_real(cid, 'in', idx1('rmid', k), s% rmid(k))
            call emit_real(cid, 'in', idx1('grav', k), s% grav(k))
            call emit_real(cid, 'in', idx1('L', k), s% L(k))
            call emit_real(cid, 'in', idx1('omega', k), s% omega(k))
            call emit_real(cid, 'in', idx1('j_rot', k), s% j_rot(k))
            call emit_real(cid, 'in', idx1('gradT', k), s% gradT(k))
            call emit_real(cid, 'in', idx1('grada_face', k), s% grada_face(k))
            call emit_real(cid, 'in', idx1('eps_nuc', k), s% eps_nuc(k))
            call emit_real(cid, 'in', idx1('csound', k), s% csound(k))
            call emit_real(cid, 'in', idx1('rho', k), s% rho(k))
            call emit_real(cid, 'in', idx1('T', k), s% T(k))
            call emit_real(cid, 'in', idx1('Peos', k), s% Peos(k))
            call emit_real(cid, 'in', idx1('abar', k), s% abar(k))
            call emit_real(cid, 'in', idx1('zbar', k), s% zbar(k))
            call emit_real(cid, 'in', idx1('tau', k), s% tau(k))
            call emit_real(cid, 'in', idx1('brunt_B', k), s% smoothed_brunt_B(k))
            call emit_int(cid, 'in', idx1('mt', k), s% mixing_type(k))
            call emit_real(cid, 'in', idx1('d_nr', k), s% D_mix_non_rotation(k))
         end do

         call update_rotation_mixing_info(s, ierr)
         if (ierr /= 0) stop 'update_rotation_mixing_info failed'

         do k = 1, NMX
            call emit_real(cid, 'out', idx1('D_visc', k), s% D_visc(k))
            call emit_real(cid, 'out', idx1('D_DSI', k), s% D_DSI(k))
            call emit_real(cid, 'out', idx1('D_SH', k), s% D_SH(k))
            call emit_real(cid, 'out', idx1('D_SSI', k), s% D_SSI(k))
            call emit_real(cid, 'out', idx1('D_ES', k), s% D_ES(k))
            call emit_real(cid, 'out', idx1('D_GSF', k), s% D_GSF(k))
            call emit_real(cid, 'out', idx1('D_ST', k), s% D_ST(k))
            call emit_real(cid, 'out', idx1('nu_ST', k), s% nu_ST(k))
            call emit_real(cid, 'out', idx1('B_r', k), s% dynamo_B_r(k))
            call emit_real(cid, 'out', idx1('B_phi', k), s% dynamo_B_phi(k))
            call emit_real(cid, 'out', idx1('omega_shear', k), s% omega_shear(k))
            call emit_real(cid, 'out', idx1('Ri', k), s% richardson_number(k))
            call emit_real(cid, 'out', idx1('domega_dlnR', k), s% domega_dlnR(k))
            call emit_real(cid, 'out', idx1('D_omega', k), s% D_omega(k))
            call emit_real(cid, 'out', idx1('D_mix_rot', k), s% D_mix_rotation(k))
            call emit_real(cid, 'out', idx1('D_mix', k), s% D_mix(k))
            call emit_real(cid, 'out', idx1('am_nu_rot', k), s% am_nu_rot(k))
            call emit_real(cid, 'out', idx1('am_nu_non_rot', k), s% am_nu_non_rot(k))
            call emit_real(cid, 'out', idx1('am_nu_omega', k), s% am_nu_omega(k))
            call emit_real(cid, 'out', idx1('am_nu_j', k), s% am_nu_j(k))
         end do
      end do
   end subroutine emit_rotmix_cases

   ! jf_*: hydro_rotation::compute_j_fluxes_and_extra_jdot
   subroutine emit_jflux_cases()
      use hydro_rotation, only: compute_j_fluxes_and_extra_jdot
      use auto_diff_support, only: i_lnR_00, i_lnR_p1, i_lnd_00, i_jrot_00, i_jrot_p1
      integer, parameter :: NMX = NZ_MAX
      character(len=48) :: cid
      integer :: icase, k

      do icase = 1, 2
         cid = cidn('jf_flux_', icase)
         call reset_star(NMX)
         s% am_D_mix_factor = merge(0.5d0, 0d0, icase == 1)
         s% use_other_torque = .false.
         s% R_center = 0d0
         do k = 1, NMX
            s% r(k) = 2.0d10 * real(NMX - k + 1, dp)
            s% rho(k) = 1.0d-2 * real(k * k, dp)
            s% dm(k) = 2.0d32
            s% i_rot(k)% val = 0.5d21 * real(NMX - k + 1, dp)
            s% i_rot(k)% d1Array(:) = 0d0
            s% i_rot(k)% d1Array(i_lnR_00) = 1.0d21 * real(NMX - k + 1, dp)
            if (icase == 1) then
               s% j_rot(k) = 5.0d16 * real(NMX - k + 2, dp)
            else
               s% j_rot(k) = 5.0d16 * real(NMX - k + 1, dp)**2
            end if
            s% am_nu_omega(k) = 1.0d12 * real(k, dp)
            call emit_real(cid, 'in', idx1('r', k), s% r(k))
            call emit_real(cid, 'in', idx1('rho', k), s% rho(k))
            call emit_real(cid, 'in', idx1('dm', k), s% dm(k))
            call emit_real(cid, 'in', idx1('i_rot', k), s% i_rot(k)% val)
            call emit_real(cid, 'in', idx1('di_dlnr', k), s% i_rot(k)% d1Array(i_lnR_00))
            call emit_real(cid, 'in', idx1('j_rot', k), s% j_rot(k))
            call emit_real(cid, 'in', idx1('am_nu_omega', k), s% am_nu_omega(k))
         end do
         call emit_real(cid, 'in', 'am_D_mix_factor', s% am_D_mix_factor)

         call compute_j_fluxes_and_extra_jdot(id, ierr)
         if (ierr /= 0) stop 'compute_j_fluxes_and_extra_jdot failed'

         do k = 1, NMX
            call emit_real(cid, 'out', idx1('am_nu_omega', k), s% am_nu_omega(k))
            call emit_real(cid, 'out', idx1('extra_jdot', k), s% extra_jdot(k))
            call emit_real(cid, 'out', idx1('jf_val', k), s% j_flux(k)% val)
            emit_jr: if (icase == 1) then
               call emit_real(cid, 'out', idx1('jf_d_jr00', k), s% j_flux(k)% d1Array(i_jrot_00))
            end if emit_jr
            call emit_real(cid, 'out', idx1('jf_d_jrp1', k), s% j_flux(k)% d1Array(i_jrot_p1))
         end do
      end do
   end subroutine emit_jflux_cases

   ! wn_*: winds::set_mdot (Reimers and Dutch schemes)
   subroutine emit_winds_set_mdot_cases()
      use winds, only: set_mdot
      use chem_def, only: ih1, ihe4, ic12
      integer, parameter :: NMX = NZ_MAX
      character(len=48) :: cid
      integer :: icase, k, ih, ihe, ic
      real(dp) :: lp, mp, tp, rp

      do icase = 1, 2
         cid = cidn('wn_mdot_', icase)
         call reset_star(NMX)
         s% mstar = 4.0d0 * msun
         s% xmstar = s% mstar
         s% m(1) = s% mstar
         s% cgrav(1:NMX) = standard_cgrav
         ih = s% net_iso(ih1); ihe = s% net_iso(ihe4); ic = s% net_iso(ic12)
         do k = 1, NMX
            s% dm(k) = s% mstar / real(NMX, dp)
            s% dq(k) = 1.0d0 / real(NMX, dp)
            s% q(k) = 1.0d0 - real(k - 1, dp) * s% dq(k)
            s% m(k) = s% mstar * s% q(k)
            s% xa(:, k) = 0d0
            s% xa(ih, k) = 0.70d0
            s% xa(ihe, k) = 0.28d0
            s% xa(ic, k) = 0.02d0
            s% tau(k) = 0.5d0 * real(k, dp)
            s% omega(k) = 0d0
         end do
         if (icase == 1) then
            ! Cool giant -> Reimers wind
            lp = 1.0d3 * lsun; mp = 1.5d0 * msun; tp = 4.0d3
            s% cool_wind_RGB_scheme = 'Reimers'
            s% cool_wind_AGB_scheme = 'Reimers'
            s% hot_wind_scheme = 'Dutch'
            s% Reimers_scaling_factor = 0.5d0
            s% Dutch_scaling_factor = 0.8d0
         else
            ! Hot star -> Dutch wind
            lp = 5.0d4 * lsun; mp = 15.0d0 * msun; tp = 3.0d4
            s% cool_wind_RGB_scheme = 'Dutch'
            s% cool_wind_AGB_scheme = 'Dutch'
            s% hot_wind_scheme = 'Dutch'
            s% Dutch_wind_lowT_scheme = 'de Jager'
            s% Dutch_scaling_factor = 0.8d0
         end if
         rp = sqrt(lp / (3.14159265358979323846d0 * 7.565733250033928d-15 * 2.99792458d10 * tp**4))
         s% L(1) = lp
         s% L_phot = lp / lsun
         s% photosphere_L = lp / lsun
         s% photosphere_r = rp / rsun
         s% photosphere_T = tp
         s% Teff = tp
         s% r(1) = rp
         s% m(1) = mp
         s% mstar = mp
         s% xmstar = mp
         s% prev_Ledd = 1.0d9 * lsun

         call emit_bool(cid, 'in', 'is_hot', icase == 2)
         call emit_real(cid, 'in', 'L_phot', lp)
         call emit_real(cid, 'in', 'M_phot', mp)
         call emit_real(cid, 'in', 'T_phot', tp)
         call emit_real(cid, 'in', 'R_phot', rp)

         call set_mdot(s, lp, mp, tp, ierr)
         if (ierr /= 0) stop 'winds set_mdot failed'
         call emit_real(cid, 'out', 'mstar_dot', s% mstar_dot)
      end do
   end subroutine emit_winds_set_mdot_cases

   ! cl_*: do_one_utils::do_check_limits (+ compare_to_target, get_species_mass)
   subroutine emit_check_limits_cases()
      use do_one_utils, only: do_check_limits
      use report, only: do_report
      use star_utils, only: set_phase_of_evolution
      use chem_def, only: ih1, ihe4, ic12
      integer, parameter :: NMX = NZ_MAX
      character(len=48) :: cid
      integer :: icase, k, ih, ihe, ic, res
      real(dp) :: xm, qq

      do icase = 1, 5
         cid = cidn('cl_lim_', icase)
         call reset_star(NMX)
         xm = 2.0d0 * msun
         s% mstar = xm
         s% xmstar = xm
         s% star_mass = 2.0d0
         s% M_center = 0d0
         s% R_center = 0d0
         s% model_number = 10
         s% time = 1.0d7 * secyer
         s% dt = 1.0d5 * secyer
         s% doing_first_model_of_run = .false.
         s% RSP_flag = .false.
         s% u_flag = .false.
         s% v_flag = .false.
         s% rotation_flag = .false.
         ih = s% net_iso(ih1); ihe = s% net_iso(ihe4); ic = s% net_iso(ic12)

         qq = 1.0d0
         do k = 1, NMX
            s% dq(k) = 1.0d0 / real(NMX, dp)
            s% dm(k) = xm * s% dq(k)
            s% dm_bar(k) = s% dm(k)
            s% q(k) = qq
            qq = qq - s% dq(k)
            s% m(k) = xm * s% q(k)
            s% m_grav(k) = s% m(k)
            s% cgrav(k) = standard_cgrav
            s% r(k) = 1.0d11 * real(NMX - k + 1, dp)
            s% L(k) = 2.0d34
            s% T(k) = 6.0d3 + 2.0d6 * real(k - 1, dp)
            s% lnT(k) = log(s% T(k))
            s% rho(k) = 1.0d-7 + 1.0d-1 * real(k - 1, dp)
            s% lnd(k) = log(s% rho(k))
            s% Peos(k) = 1.0d5 * real(k, dp)
            s% lnPeos(k) = log(s% Peos(k))
            s% gam(k) = 1.0d-2
            s% gamma1(k) = 5.0d0 / 3.0d0
            s% csound(k) = 1.0d6
            s% csound_face(k) = 1.0d6
            s% grav(k) = s% cgrav(k) * s% m(k) / (s% r(k) * s% r(k))
            s% opacity(k) = 0.4d0
            s% tau(k) = 0.3d0 + 1.0d2 * real(k - 1, dp)
            s% eta(k) = -5.0d0
            s% abar(k) = 1.3d0
            s% zbar(k) = 1.0d0
            s% mu(k) = 0.6d0
            s% ye(k) = 0.85d0
            s% lnS(k) = log(1.0d8)
            s% cp(k) = 2.5d8
            s% Cv(k) = 1.5d8
            s% energy(k) = 1.0d13
            s% eps_nuc(k) = 0d0
            s% eps_nuc_categories(:, k) = 0d0
            s% xa(:, k) = 0d0
            s% xa(ih, k) = merge(0.70d0, 0.30d0, k < NMX)
            s% xa(ihe, k) = 1.0d0 - s% xa(ih, k) - 0.02d0
            s% xa(ic, k) = 0.02d0
            if (icase == 3) s% xa(ih, NMX) = 0.10002d0  ! inside rtol window -> Redo
            if (icase == 4) s% xa(ih, NMX) = 0.090d0    ! past limit -> Terminate
         end do

         if (icase == 2) then
            s% max_age = 5.0d6
         else if (icase == 3 .or. icase == 4) then
            s% xa_central_lower_limit_species(1) = 'h1'
            s% xa_central_lower_limit(1) = 0.10d0
            s% when_to_stop_rtol = 1.0d-3
            s% when_to_stop_atol = 1.0d-4
         else if (icase == 5) then
            s% star_species_mass_min_limit_iso = 'h1'
            s% star_species_mass_min_limit = 1.5d0
         end if

         call do_report(s, ierr)
         if (ierr /= 0) stop 'do_report in cl_* failed'
         call set_phase_of_evolution(s)

         call emit_int(cid, 'in', 'icase', icase)
         call emit_real(cid, 'in', 'xmstar', s% xmstar)
         call emit_real(cid, 'in', 'time', s% time)
         call emit_real(cid, 'in', 'dt', s% dt)
         do k = 1, NMX
            call emit_real(cid, 'in', idx1('dq', k), s% dq(k))
            call emit_real(cid, 'in', idx1('dm', k), s% dm(k))
            call emit_real(cid, 'in', idx1('q', k), s% q(k))
            call emit_real(cid, 'in', idx1('m', k), s% m(k))
            call emit_real(cid, 'in', idx1('r', k), s% r(k))
            call emit_real(cid, 'in', idx1('L', k), s% L(k))
            call emit_real(cid, 'in', idx1('T', k), s% T(k))
            call emit_real(cid, 'in', idx1('rho', k), s% rho(k))
            call emit_real(cid, 'in', idx1('Peos', k), s% Peos(k))
            call emit_real(cid, 'in', idx1('tau', k), s% tau(k))
            call emit_real(cid, 'in', idx1('xh1_', k), s% xa(ih, k))
            call emit_real(cid, 'in', idx1('xhe4_', k), s% xa(ihe, k))
            call emit_real(cid, 'in', idx1('xc12_', k), s% xa(ic, k))
         end do

         res = do_check_limits(id)
         call emit_int(cid, 'out', 'res', res)
         call emit_int(cid, 'out', 'phase', s% phase_of_evolution)
      end do
   end subroutine emit_check_limits_cases
