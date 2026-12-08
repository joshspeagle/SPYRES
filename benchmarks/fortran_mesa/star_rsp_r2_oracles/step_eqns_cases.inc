! SPDX-License-Identifier: GPL-3.0-or-later
! Step equations, energies, Teff, rsp_def helpers, and calc_Fr parity cases (#1575).

   subroutine emit_calc_fr_cases()
      integer, parameter :: N = 4
      integer :: i, k
      real(dp) :: fr00, dfr_drout, dfr_dr00, dfr_drin, dfr_dvout, dfr_dv00
      real(dp) :: dfr_dtout, dfr_dt00, dfr_derout, dfr_der00
      character(len=64) :: cid

      do i = 1, 2
         call alloc_kernel_star_arrays(N)
         s% RSP_hydro_only = (i == 2)
         call init_def(s)
         if (i == 1) then
            call turn_on_time_weighting(s)
         else
            call turn_off_time_weighting(s)
         end if
         call init_allocate(s, N)
         s% L_center = 1.45d36
         s% R_center = 1.2d11
         s% g_Edd = 0.5d0
         do k = 1, N
            s% r(k) = 1.0d12 - 1.5d11 * dble(k - 1)
            s% dm_bar(k) = 1.0d29 + 2.0d28 * dble(k)
            s% opacity(k) = 0.35d0 + 0.12d0 * dble(k)
            s% Prad(k) = 2.0d4 * dble(k)
            s% Fr(k) = 1.0d10 * dble(k)
            s% erad(k) = 3.0d0 * s% Prad(k) * (10.0d0 + dble(k))
            s% Vol(k) = 10.0d0 + dble(k)
         end do
         do k = 1, N
            d_Pr_dVol(k) = -1.0d3 * dble(k)
            d_Pr_dr_in(k) = 2.0d-8 * dble(k)
            d_Pr_dr_00(k) = -3.0d-8 * dble(k)
            d_Pr_der(k) = 1.0d-2 * dble(k)
            dk_dr_in(k) = 1.0d-13 * dble(k)
            dk_dr_00(k) = -1.5d-13 * dble(k)
            dk_dVol(k) = 1.0d-3 * dble(k)
            dk_dT(k) = -2.0d-6 * dble(k)
         end do

         if (i == 1) then
            cid = 'fr_d_prad_active'
         else
            cid = 'fr_d_prad_hydro_only'
         end if
         call emit_i(cid, 'in', 'nzn', N)
         call emit_i(cid, 'in', 'hydro_only', merge(1, 0, s% RSP_hydro_only))
         call emit_r(cid, 'in', 'L_center', s% L_center)
         call emit_r(cid, 'in', 'R_center', s% R_center)
         call emit_r(cid, 'in', 'g_Edd', s% g_Edd)
         do k = 1, N
            call emit_r(cid, 'in', fk('r', k), s% r(k))
            call emit_r(cid, 'in', fk('dm_bar', k), s% dm_bar(k))
            call emit_r(cid, 'in', fk('opacity', k), s% opacity(k))
            call emit_r(cid, 'in', fk('Prad', k), s% Prad(k))
            call emit_r(cid, 'in', fk('Vol', k), s% Vol(k))
            call emit_r(cid, 'in', fi('d_Pr_dVol', k), d_Pr_dVol(k))
            call emit_r(cid, 'in', fi('d_Pr_dr_in', k), d_Pr_dr_in(k))
            call emit_r(cid, 'in', fi('d_Pr_dr_00', k), d_Pr_dr_00(k))
            call emit_r(cid, 'in', fi('d_Pr_der', k), d_Pr_der(k))
            call emit_r(cid, 'in', fi('dk_dr_in', k), dk_dr_in(k))
            call emit_r(cid, 'in', fi('dk_dr_00', k), dk_dr_00(k))
            call emit_r(cid, 'in', fi('dk_dVol', k), dk_dVol(k))
            call emit_r(cid, 'in', fi('dk_dT', k), dk_dT(k))
         end do

         do k = 0, N
            call calc_Fr(s, k, fr00, dfr_drout, dfr_dr00, dfr_drin, &
               dfr_dvout, dfr_dv00, dfr_dtout, dfr_dt00, dfr_derout, dfr_der00)
            call emit_r(cid, 'out', fi('Fr_00', k), fr00)
            call emit_r(cid, 'out', fi('dFr_dr_out', k), dfr_drout)
            call emit_r(cid, 'out', fi('dFr_dr_00', k), dfr_dr00)
            call emit_r(cid, 'out', fi('dFr_dr_in', k), dfr_drin)
            call emit_r(cid, 'out', fi('dFr_dVol_out', k), dfr_dvout)
            call emit_r(cid, 'out', fi('dFr_dVol_00', k), dfr_dv00)
            call emit_r(cid, 'out', fi('dFr_dT_out', k), dfr_dtout)
            call emit_r(cid, 'out', fi('dFr_dT_00', k), dfr_dt00)
            call emit_r(cid, 'out', fi('dFr_der_out', k), dfr_derout)
            call emit_r(cid, 'out', fi('dFr_der_00', k), dfr_der00)
         end do
      end do
   end subroutine emit_calc_fr_cases

   subroutine emit_energies_teff_and_def_cases()
      integer, parameter :: N = 6
      integer :: k, ic, ierr
      real(dp) :: total_rad, e_int, e_grv, e_kin, e_rot, e_trb, e_sum
      character(len=64) :: cid

      do ic = 1, 3
         s% nz = N
         s% RSP_hydro_only = (ic == 2)
         s% RSP_theta = 0.52d0
         s% RSP_wtr = 0.53d0
         s% RSP_wtc = 0.54d0
         s% RSP_wtt = 0.55d0
         s% RSP_gam = 0.56d0
         call init_def(s)
         if (ic <= 2) then
            call turn_on_time_weighting(s)
         else
            call turn_off_time_weighting(s)
         end if
         call init_allocate(s, N)
         s% tau_base = 2.0d0 / 3.0d0
         if (ic == 3) then
            s% tau_factor = 1.25d0
         else
            s% tau_factor = 1.5d-3
         end if
         s% dt = 1200.0d0
         s% mstar = 8.2d33
         s% M_center = 6.7d33
         s% R_center = 3.0d11
         s% L_center = 5.5d36
         s% v_center = 0.0d0
         s% Fr(1:N) = 0.0d0
         s% Lc(1:N) = 0.0d0
         s% Lt(1:N) = 0.0d0
         s% xh(:, 1:N) = 0.0d0
         do k = 1, N
            s% dm(k) = (s% mstar - s% M_center) / dble(N)
            s% r(k) = 2.5d12 - 3.4d11 * dble(k - 1)
            s% v(k) = -1.2d5 + 3.0d4 * dble(k - 1)
            s% T(k) = 5.8d3 + 4.0d3 * dble(k - 1)
            s% Pgas(k) = 2.0d3 * dble(k)
            s% Prad(k) = 5.0d2 * dble(k)
            s% Peos(k) = s% Pgas(k) + s% Prad(k)
            s% egas(k) = 1.5d12 * dble(k)
            s% erad(k) = 2.5d10 * dble(k)
            s% RSP_w(k) = 1.2d5 * dble(k)
            s% RSP_Et(k) = s% RSP_w(k)**2
            s% L(k) = 5.4d36 + 2.0d34 * dble(k)
            s% L_start(k) = 5.3d36 + 1.5d34 * dble(k)
            s% opacity(k) = 0.02d0 * dble(k) * dble(k)
            s% grada(k) = 0.25d0 + 0.01d0 * dble(k)
            s% Y_face(k) = -0.05d0 + 0.02d0 * dble(k)
            s% m(k) = s% mstar - sum(s% dm(1:k-1))
         end do
         s% xmstar = sum(s% dm(1:N))
         s% m_grav(1:N) = s% m(1:N)
         s% cgrav(1:N) = standard_cgrav
         E0 = 1.0d45
         EDE_start = 1.5d45
         EKMAX = -1.0d50
         EKMIN = 1.0d50

         if (ic == 1) cid = 'energy_teff_tw_on'
         if (ic == 2) cid = 'energy_teff_hydro_only'
         if (ic == 3) cid = 'energy_teff_tw_off_tau_ge1'

         call emit_i(cid, 'in', 'nzn', N)
         call emit_i(cid, 'in', 'tw', merge(1, 0, ic <= 2))
         call emit_i(cid, 'in', 'hydro_only', merge(1, 0, s% RSP_hydro_only))
         call emit_r(cid, 'in', 'dt', s% dt)
         call emit_r(cid, 'in', 'tau_base', s% tau_base)
         call emit_r(cid, 'in', 'tau_factor', s% tau_factor)
         call emit_r(cid, 'in', 'mstar', s% mstar)
         call emit_r(cid, 'in', 'M_center', s% M_center)
         call emit_r(cid, 'in', 'R_center', s% R_center)
         call emit_r(cid, 'in', 'L_center', s% L_center)
         call emit_r(cid, 'in', 'v_center', s% v_center)
         call emit_r(cid, 'in', 'E0', E0)
         call emit_r(cid, 'in', 'EDE_start', EDE_start)
         do k = 1, N
            call emit_r(cid, 'in', fk('dm', k), s% dm(k))
            call emit_r(cid, 'in', fk('m', k), s% m(k))
            call emit_r(cid, 'in', fk('r', k), s% r(k))
            call emit_r(cid, 'in', fk('v', k), s% v(k))
            call emit_r(cid, 'in', fk('T', k), s% T(k))
            call emit_r(cid, 'in', fk('Pgas', k), s% Pgas(k))
            call emit_r(cid, 'in', fk('Prad', k), s% Prad(k))
            call emit_r(cid, 'in', fk('egas', k), s% egas(k))
            call emit_r(cid, 'in', fk('erad', k), s% erad(k))
            call emit_r(cid, 'in', fk('RSP_w', k), s% RSP_w(k))
            call emit_r(cid, 'in', fk('L', k), s% L(k))
            call emit_r(cid, 'in', fk('L_start', k), s% L_start(k))
            call emit_r(cid, 'in', fk('opacity', k), s% opacity(k))
            call emit_r(cid, 'in', fk('grada', k), s% grada(k))
            call emit_r(cid, 'in', fk('Y_face', k), s% Y_face(k))
         end do

         ! Test set_star_vars -> rsp_total_energy_integrals -> rsp_set_Teff -> finish_after_build_model -> check_R -> check_for_T_or_P_inversions
         ierr = 0
         call set_star_vars(s, ierr)
         if (ierr /= 0) stop 'set_star_vars failed'
         s% m_grav(1:N) = s% m(1:N)
         do k = 1, N
            call emit_r(cid, 'out', fk('ssv_Vol', k), s% Vol(k))
            call emit_r(cid, 'out', fk('ssv_lnd', k), s% lnd(k))
            call emit_r(cid, 'out', fk('ssv_rho', k), s% rho(k))
            call emit_r(cid, 'out', fk('ssv_lnT', k), s% lnT(k))
            call emit_r(cid, 'out', fk('ssv_lnR', k), s% lnR(k))
         end do

         s% f_Edd(1:N) = 1.0d0 / 3.0d0
         call finish_after_build_model(s)
         do k = 1, N
            call emit_r(cid, 'out', fk('fab_erad', k), s% erad(k))
            call emit_r(cid, 'out', fk('fab_Prad', k), s% Prad(k))
         end do

         call copy_results(s)
         do k = 1, N
            call emit_r(cid, 'out', fk('cr_gradT', k), s% gradT(k))
         end do

         call rsp_total_energy_integrals(s, e_int, e_grv, e_kin, e_rot, e_trb, e_sum, total_rad)
         call emit_r(cid, 'out', 'etot', e_sum)
         call emit_r(cid, 'out', 'total_radiation', total_rad)
         call emit_r(cid, 'out', 'ethe', e_int)
         call emit_r(cid, 'out', 'econ', e_trb)
         call emit_r(cid, 'out', 'ekin', e_kin)
         call emit_r(cid, 'out', 'egrv', e_grv)
         call emit_r(cid, 'out', 'erot', e_rot)
         call emit_r(cid, 'out', 'ede_start', EDE_start)

         call rsp_set_Teff(s)
         call emit_r(cid, 'out', 'Teff', s% Teff)

         call copy_from_xh_to_rsp(s, -1)
         do k = 1, N
            call emit_r(cid, 'out', fk('cfx_Vol', k), s% Vol(k))
            call emit_r(cid, 'out', fk('cfx_Prad', k), s% Prad(k))
         end do

         call check_R(s, 'ok')
         call check_for_T_or_P_inversions(s, 'ok')
      end do
   end subroutine emit_energies_teff_and_def_cases
