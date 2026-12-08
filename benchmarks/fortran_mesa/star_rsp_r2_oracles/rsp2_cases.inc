      subroutine emit_rsp2_cases()
         use star_def, only: star_ptr
         use star_lib, only: alloc_star
         use alloc, only: set_var_info, allocate_star_info_arrays
         use const_def, only: dp, pi, pi4, msun, standard_cgrav
         use eos_def, only: i_lnE, i_Cp, i_grad_ad, i_chiT, i_chiRho
         use hydro_rsp2, only: do1_rsp2_L_eqn, do1_turbulent_energy_eqn, do1_rsp2_Hp_eqn, &
            compute_Eq_cell, compute_Uq_face, set_RSP2_vars, Hp_face_for_rsp2_val, &
            Hp_face_for_rsp2_eqn, set_etrb_start_vars, RSP2_adjust_vars_before_call_solver, &
            get_RSP2_alfa_beta_face_weights
         use auto_diff, only: auto_diff_real_star_order1
         use auto_diff_support, only: i_lnR_00, i_lnd_00, i_lnT_00
         use math_lib, only: m_exp => exp, m_log => log

         integer :: id4, ierr, nz, k, nvar
         type (star_info), pointer :: s
         real(dp) :: dm_val(8), m_val(8), r_val(8), t_val(8), d_val(8), p_val(8)
         real(dp) :: l_val(8), v_val(8), w_val(8), hp_val(8), alfa, beta
         real(dp) :: r_center, m_center, xmstar, dt_val, hp_v
         type(auto_diff_real_star_order1) :: hp_ad, uq_ad, eq_ad

         call alloc_star(id4, ierr)
         if (ierr /= 0) stop 'emit_rsp2_cases alloc_star failed'
         call star_ptr(id4, s, ierr)
         if (ierr /= 0) stop 'emit_rsp2_cases star_ptr failed'

         nz = 8
         s% species = 0
         s% nvar_chem = 0
         s% nz = nz
         s% RSP2_flag = .true.
         s% v_flag = .true.
         s% RSP_flag = .false.
         s% fill_arrays_with_NaNs = .false.
         s% zero_when_allocate = .true.
         call set_var_info(s, ierr)
         if (ierr /= 0) stop 'emit_rsp2_cases set_var_info failed'
         call allocate_star_info_arrays(s, ierr)
         if (ierr /= 0) stop 'emit_rsp2_cases allocate_star_info_arrays failed'

         nvar = s% nvar_hydro
         allocate(s% x_scale(nvar, nz), s% equ(nvar, nz))
         allocate(s% ublk(nvar, nvar, nz), s% dblk(nvar, nvar, nz), s% lblk(nvar, nvar, nz))
         s% x_scale = 1d0
         s% equ = 0d0
         s% ublk = 0d0; s% dblk = 0d0; s% lblk = 0d0

         s% mixing_length_alpha = 1.5d0
         s% alt_scale_height_flag = .false.
         s% RSP2_alfap = 0.0d0
         s% RSP2_alfad = 1.0d0
         s% RSP2_alfam = 0.25d0
         s% RSP2_alfat = 0.01d0
         s% RSP2_alfar = 1.0d0
         s% RSP2_Lsurf_factor = 1.0d0
         s% RSP2_source_seed = 1.0d-4
         s% RSP2_w_min_for_damping = 1.0d2
         s% RSP2_num_outermost_cells_forced_nonturbulent = 2
         s% RSP2_nz_div_IBOTOM = 4.0d0
         s% RSP_nz_div_IBOTOM = 4.0d0
         s% RSP2_assume_HSE = .false.
         s% RSP2_use_RSP_eqn_for_Y_face = .true.
         s% RSP2_use_mass_interp_face_values = .true.
         s% use_TDC_enthalpy_flux_limiter = .true.
         s% RSP2_use_Stellingwerf_Lr = .true.
         s% RSP2_report_adjust_w = .false.
         s% RSP2_min_Lt_div_L_for_overshooting_mixing_type = 0d0
         s% dedt_eqn_r_scale = 0d0
         s% using_velocity_time_centering = .true.
         s% include_P_in_velocity_time_centering = .true.
         s% include_L_in_velocity_time_centering = .true.
         s% P_theta_for_velocity_time_centering = 0.6d0
         s% L_theta_for_velocity_time_centering = 0.7d0
         s% u_flag = .false.
         s% rotation_flag = .false.
         s% stop_for_bad_nums = .true.

         dt_val = 25.0d0
         s% dt = dt_val
         m_center = 3.0d0 * msun
         r_center = 1.5d11
         s% M_center = m_center
         s% r_center = r_center
         s% v_center = 0d0
         dm_val = (/ 1d29, 2d29, 3d29, 4d29, 5d29, 6d29, 8d29, 1d30 /)
         xmstar = sum(dm_val)
         s% xmstar = xmstar
         s% mstar = m_center + xmstar
         m_val(nz) = m_center + dm_val(nz)
         do k = nz - 1, 1, -1
            m_val(k) = m_val(k + 1) + dm_val(k)
         end do
         r_val = (/ 5.0d11, 4.7d11, 4.3d11, 3.8d11, 3.3d11, 2.8d11, 2.3d11, 1.9d11 /)
         t_val = (/ 6.5d3, 1.1d4, 1.9d4, 3.2d4, 5.2d4, 8.0d4, 1.2d5, 1.7d5 /)
         d_val = (/ 1.2d-9, 4.0d-9, 1.4d-8, 5.0d-8, 1.8d-7, 6.0d-7, 1.8d-6, 5.0d-6 /)
         p_val = (/ 7.0d2, 4.5d3, 2.8d4, 1.6d5, 9.0d5, 4.5d6, 2.0d7, 8.0d7 /)
         l_val = (/ 4.0d36, 3.98d36, 3.95d36, 3.90d36, 3.84d36, 3.78d36, 3.70d36, 3.60d36 /)
         v_val = (/ 1.2d6, 1.0d6, 8.0d5, 5.0d5, 2.0d5, -1.0d5, -3.0d5, -4.0d5 /)
         w_val = (/ 0d0, 0d0, 2.5d5, 4.0d5, 3.2d5, 1.8d5, 0d0, 0d0 /)
         hp_val = (/ -1d0, 8.0d9, 9.5d9, 1.1d10, 1.3d10, 1.5d10, 1.7d10, 1.9d10 /)

         do k = 1, nz
            s% dm(k) = dm_val(k)
            s% dq(k) = dm_val(k) / xmstar
            if (k == 1) then
               s% dm_bar(k) = 0.5d0 * dm_val(1)
            else
               s% dm_bar(k) = 0.5d0 * (dm_val(k - 1) + dm_val(k))
            end if
            s% m(k) = m_val(k)
            s% m_grav(k) = m_val(k)
            s% cgrav(k) = standard_cgrav
            s% lnR(k) = m_log(r_val(k))
            s% r(k) = m_exp(s% lnR(k))
            s% lnR_start(k) = m_log(r_val(k) * 0.999d0)
            s% r_start(k) = m_exp(s% lnR_start(k))
            s% lnT(k) = m_log(t_val(k))
            s% T(k) = m_exp(s% lnT(k))
            s% lnd(k) = m_log(d_val(k))
            s% rho(k) = m_exp(s% lnd(k))
            s% rho_start(k) = d_val(k) * 1.001d0
            s% lnPeos(k) = m_log(p_val(k))
            s% Peos(k) = m_exp(s% lnPeos(k))
            s% Pgas(k) = 0.92d0 * s% Peos(k)
            s% L(k) = l_val(k)
            s% L_start(k) = l_val(k) * 0.99d0
            s% v(k) = v_val(k)
            s% v_start(k) = v_val(k) * 0.95d0
            s% w(k) = w_val(k)
            s% w_start(k) = w_val(k) * 0.97d0
            s% Hp_face(k) = hp_val(k)
            s% Hp_face_start(k) = abs(hp_val(k))
            s% Ptrb_start(k) = 2d0/3d0 * s% rho_start(k) * (s% w_start(k)**2)
            s% gradT(k) = 0.35d0 + 0.04d0 * dble(k)
            s% grada(k) = 0.30d0
            s% cp(k) = 2.5d8
            s% chiT(k) = 1.08d0
            s% chiRho(k) = 1.01d0
            s% chiT_for_partials(k) = s% chiT(k)
            s% chiRho_for_partials(k) = s% chiRho(k)
            s% csound(k) = sqrt(1.6d0 * p_val(k) / d_val(k))
            s% opacity(k) = 0.6d0 + 0.15d0 * dble(k)
            s% d_opacity_dlnd(k) = 0.12d0
            s% d_opacity_dlnT(k) = -0.25d0
            s% energy(k) = 1.8d12 + 2.0d11 * dble(k)
            s% energy_start(k) = s% energy(k) * 0.995d0
            s% lnE(k) = log(s% energy(k))
            s% d_eos_dlnd(:, k) = 0d0
            s% d_eos_dlnT(:, k) = 0d0
            s% d_eos_dlnd(i_lnE, k) = 0.05d0
            s% d_eos_dlnT(i_lnE, k) = 1.02d0
            s% d_eos_dlnd(i_Cp, k) = -0.02d0 * s% cp(k)
            s% d_eos_dlnT(i_Cp, k) = 0.10d0 * s% cp(k)
            s% d_eos_dlnd(i_grad_ad, k) = -0.01d0
            s% d_eos_dlnT(i_grad_ad, k) = 0.02d0
            s% d_eos_dlnd(i_chiT, k) = 0.01d0
            s% d_eos_dlnT(i_chiT, k) = -0.01d0
            s% d_eos_dlnd(i_chiRho, k) = 0.01d0
            s% d_eos_dlnT(i_chiRho, k) = 0.005d0
            s% xh(s% i_lnd, k) = s% lnd(k)
            s% xh(s% i_lnT, k) = s% lnT(k)
            s% xh(s% i_lnR, k) = s% lnR(k)
            s% xh(s% i_lum, k) = s% L(k)
            s% xh(s% i_v, k) = s% v(k)
            s% xh(s% i_w, k) = s% w(k)
            s% xh(s% i_Hp, k) = s% Hp_face(k)
         end do
         s% total_internal_energy_old = sum(s% energy_start(1:nz) * s% dm(1:nz))

         ! Emit inputs
         call emit_int('rsp2_state', 'in', 'nz', nz)
         call emit_real('rsp2_state', 'in', 'dt', dt_val)
         call emit_real('rsp2_state', 'in', 'm_center', m_center)
         call emit_real('rsp2_state', 'in', 'r_center', r_center)
         call emit_real('rsp2_state', 'in', 'xmstar', xmstar)
         call emit_real('rsp2_state', 'in', 'mstar', s% mstar)
         call emit_real('rsp2_state', 'in', 'alpha', s% mixing_length_alpha)
         call emit_real('rsp2_state', 'in', 'alfap', s% RSP2_alfap)
         call emit_real('rsp2_state', 'in', 'alfad', s% RSP2_alfad)
         call emit_real('rsp2_state', 'in', 'alfam', s% RSP2_alfam)
         call emit_real('rsp2_state', 'in', 'alfat', s% RSP2_alfat)
         call emit_real('rsp2_state', 'in', 'alfar', s% RSP2_alfar)
         call emit_real('rsp2_state', 'in', 'lsurf_factor', s% RSP2_Lsurf_factor)
         call emit_real('rsp2_state', 'in', 'source_seed', s% RSP2_source_seed)
         call emit_real('rsp2_state', 'in', 'w_min', s% RSP2_w_min_for_damping)
         call emit_real('rsp2_state', 'in', 'p_theta', s% P_theta_for_velocity_time_centering)
         call emit_real('rsp2_state', 'in', 'l_theta', s% L_theta_for_velocity_time_centering)
         call emit_real('rsp2_state', 'in', 'total_internal_energy_old', s% total_internal_energy_old)

         do k = 1, nz
            call emit_real('rsp2_state', 'in', r2_fk('dm', k), s% dm(k))
            call emit_real('rsp2_state', 'in', r2_fk('dm_bar', k), s% dm_bar(k))
            call emit_real('rsp2_state', 'in', r2_fk('dq', k), s% dq(k))
            call emit_real('rsp2_state', 'in', r2_fk('m', k), s% m(k))
            call emit_real('rsp2_state', 'in', r2_fk('r', k), s% r(k))
            call emit_real('rsp2_state', 'in', r2_fk('lnR', k), s% lnR(k))
            call emit_real('rsp2_state', 'in', r2_fk('r_start', k), s% r_start(k))
            call emit_real('rsp2_state', 'in', r2_fk('lnR_start', k), s% lnR_start(k))
            call emit_real('rsp2_state', 'in', r2_fk('T', k), s% T(k))
            call emit_real('rsp2_state', 'in', r2_fk('lnT', k), s% lnT(k))
            call emit_real('rsp2_state', 'in', r2_fk('rho', k), s% rho(k))
            call emit_real('rsp2_state', 'in', r2_fk('lnd', k), s% lnd(k))
            call emit_real('rsp2_state', 'in', r2_fk('rho_start', k), s% rho_start(k))
            call emit_real('rsp2_state', 'in', r2_fk('Peos', k), s% Peos(k))
            call emit_real('rsp2_state', 'in', r2_fk('lnPeos', k), s% lnPeos(k))
            call emit_real('rsp2_state', 'in', r2_fk('L', k), s% L(k))
            call emit_real('rsp2_state', 'in', r2_fk('L_start', k), s% L_start(k))
            call emit_real('rsp2_state', 'in', r2_fk('v', k), s% v(k))
            call emit_real('rsp2_state', 'in', r2_fk('v_start', k), s% v_start(k))
            call emit_real('rsp2_state', 'in', r2_fk('w', k), s% w(k))
            call emit_real('rsp2_state', 'in', r2_fk('w_start', k), s% w_start(k))
            call emit_real('rsp2_state', 'in', r2_fk('Hp_face', k), s% Hp_face(k))
            call emit_real('rsp2_state', 'in', r2_fk('Hp_face_start', k), s% Hp_face_start(k))
            call emit_real('rsp2_state', 'in', r2_fk('Ptrb_start', k), s% Ptrb_start(k))
            call emit_real('rsp2_state', 'in', r2_fk('gradT', k), s% gradT(k))
            call emit_real('rsp2_state', 'in', r2_fk('grada', k), s% grada(k))
            call emit_real('rsp2_state', 'in', r2_fk('cp', k), s% cp(k))
            call emit_real('rsp2_state', 'in', r2_fk('chiT', k), s% chiT(k))
            call emit_real('rsp2_state', 'in', r2_fk('chiRho', k), s% chiRho(k))
            call emit_real('rsp2_state', 'in', r2_fk('csound', k), s% csound(k))
            call emit_real('rsp2_state', 'in', r2_fk('opacity', k), s% opacity(k))
            call emit_real('rsp2_state', 'in', r2_fk('d_opacity_dlnd', k), s% d_opacity_dlnd(k))
            call emit_real('rsp2_state', 'in', r2_fk('d_opacity_dlnT', k), s% d_opacity_dlnT(k))
            call emit_real('rsp2_state', 'in', r2_fk('energy', k), s% energy(k))
            call emit_real('rsp2_state', 'in', r2_fk('energy_start', k), s% energy_start(k))
            call emit_real('rsp2_state', 'in', r2_fk('dcp_dlnd', k), s% d_eos_dlnd(i_Cp, k))
            call emit_real('rsp2_state', 'in', r2_fk('dcp_dlnT', k), s% d_eos_dlnT(i_Cp, k))
            call emit_real('rsp2_state', 'in', r2_fk('dgradad_dlnd', k), s% d_eos_dlnd(i_grad_ad, k))
            call emit_real('rsp2_state', 'in', r2_fk('dgradad_dlnT', k), s% d_eos_dlnT(i_grad_ad, k))
            call emit_real('rsp2_state', 'in', r2_fk('dchit_dlnd', k), s% d_eos_dlnd(i_chiT, k))
            call emit_real('rsp2_state', 'in', r2_fk('dchit_dlnT', k), s% d_eos_dlnT(i_chiT, k))
            call emit_real('rsp2_state', 'in', r2_fk('dchirho_dlnd', k), s% d_eos_dlnd(i_chiRho, k))
            call emit_real('rsp2_state', 'in', r2_fk('dchirho_dlnT', k), s% d_eos_dlnT(i_chiRho, k))
         end do

         ! Face weights + Hp_face val/eqn (assume_HSE = F and T)
         do k = 1, nz
            if (k > 1) then
               call get_RSP2_alfa_beta_face_weights(s, k, alfa, beta)
               call emit_real('rsp2_hp_nohse', 'out', r2_fk('alfa', k), alfa)
               call emit_real('rsp2_hp_nohse', 'out', r2_fk('beta', k), beta)
            end if
            hp_v = Hp_face_for_rsp2_val(s, k, ierr)
            hp_ad = Hp_face_for_rsp2_eqn(s, k, ierr)
            call emit_real('rsp2_hp_nohse', 'out', r2_fk('hp_val', k), hp_v)
            call emit_real('rsp2_hp_nohse', 'out', r2_fk('hp_ad', k), hp_ad% val)
            call emit_real('rsp2_hp_nohse', 'out', r2_fk('dhp_dlnr', k), hp_ad% d1Array(i_lnR_00))
            call emit_real('rsp2_hp_nohse', 'out', r2_fk('dhp_dlnd', k), hp_ad% d1Array(i_lnd_00))
            call emit_real('rsp2_hp_nohse', 'out', r2_fk('dhp_dlnt', k), hp_ad% d1Array(i_lnT_00))
         end do
         s% RSP2_assume_HSE = .true.
         do k = 1, nz
            hp_v = Hp_face_for_rsp2_val(s, k, ierr)
            call emit_real('rsp2_hp_hse', 'out', r2_fk('hp_val', k), hp_v)
         end do
         s% RSP2_assume_HSE = .false.

         ! set_RSP2_vars, compute_Eq_cell, compute_Uq_face
         call set_RSP2_vars(s, ierr)
         if (ierr /= 0) stop 'set_RSP2_vars failed'
         do k = 1, nz
            eq_ad = compute_Eq_cell(s, k, ierr)
            uq_ad = compute_Uq_face(s, k, ierr)
            call emit_real('rsp2_vars', 'out', r2_fk('Hp_face', k), s% Hp_face(k))
            call emit_real('rsp2_vars', 'out', r2_fk('Y_face', k), s% Y_face(k))
            call emit_real('rsp2_vars', 'out', r2_fk('PII', k), s% PII(k))
            call emit_real('rsp2_vars', 'out', r2_fk('Chi', k), s% Chi(k))
            call emit_real('rsp2_vars', 'out', r2_fk('Eq', k), s% Eq(k))
            call emit_real('rsp2_vars', 'out', r2_fk('COUPL', k), s% COUPL(k))
            call emit_real('rsp2_vars', 'out', r2_fk('Lr', k), s% Lr(k))
            call emit_real('rsp2_vars', 'out', r2_fk('Lc', k), s% Lc(k))
            call emit_real('rsp2_vars', 'out', r2_fk('Lt', k), s% Lt(k))
            call emit_real('rsp2_vars', 'out', r2_fk('xh_Hp', k), s% xh(s% i_Hp, k))
            call emit_real('rsp2_vars', 'out', r2_fk('eq_cell', k), eq_ad% val)
            call emit_real('rsp2_vars', 'out', r2_fk('uq_face', k), uq_ad% val)
         end do

         ! set_etrb_start_vars + profile equations
         call set_etrb_start_vars(s, ierr)
         if (ierr /= 0) stop 'set_etrb_start_vars failed'
         do k = 1, nz
            call emit_real('rsp2_etrb_start', 'out', r2_fk('Y_face_start', k), s% Y_face_start(k))
            call emit_real('rsp2_etrb_start', 'out', r2_fk('Lt_start', k), s% Lt_start(k))
            call emit_real('rsp2_etrb_start', 'out', r2_fk('w_start', k), s% w_start(k))
            call emit_real('rsp2_etrb_start', 'out', r2_fk('Hp_face_start', k), s% Hp_face_start(k))
         end do

         s% equ = 0d0
         do k = 1, nz
            call do1_rsp2_L_eqn(s, k, nvar, ierr)
            if (ierr /= 0) stop 'do1_rsp2_L_eqn failed'
            call do1_rsp2_Hp_eqn(s, k, nvar, ierr)
            if (ierr /= 0) stop 'do1_rsp2_Hp_eqn failed'
            call do1_turbulent_energy_eqn(s, k, nvar, ierr)
            if (ierr /= 0) stop 'do1_turbulent_energy_eqn failed'
            call emit_real('rsp2_eqns', 'out', r2_fk('equL', k), s% equ(s% i_equL, k))
            call emit_real('rsp2_eqns', 'out', r2_fk('equHp', k), s% equ(s% i_equ_Hp, k))
            call emit_real('rsp2_eqns', 'out', r2_fk('equw', k), s% equ(s% i_detrb_dt, k))
            call emit_real('rsp2_eqns', 'out', r2_fk('dL_dL', k), s% dblk(s% i_equL, s% i_lum, k))
            call emit_real('rsp2_eqns', 'out', r2_fk('dL_dw', k), s% dblk(s% i_equL, s% i_w, k))
            call emit_real('rsp2_eqns', 'out', r2_fk('dHp_dHp', k), s% dblk(s% i_equ_Hp, s% i_Hp, k))
         end do

         ! RSP2_adjust_vars_before_call_solver (trigger w <= w_min branch on k=3..6)
         s% w(3:6) = 50.0d0
         call RSP2_adjust_vars_before_call_solver(s, ierr)
         if (ierr /= 0) stop 'RSP2_adjust_vars_before_call_solver failed'
         do k = 1, nz
            call emit_real('rsp2_adjust_w', 'out', r2_fk('w', k), s% w(k))
         end do
      end subroutine emit_rsp2_cases

      character(len=32) function r2_fk(name, k_idx)
         character(len=*), intent(in) :: name
         integer, intent(in) :: k_idx
         write(r2_fk, '(A,"(",I0,")")') trim(name), k_idx
      end function r2_fk
