! SPDX-License-Identifier: GPL-3.0-or-later
! Microphysics, HYD/init_HYD/eval_vars/eval_eqns/HYD, and RSP setup/step cases (#1575).

   subroutine emit_micro_and_hyd_cases(star_id)
      use star_lib, only: starlib_init, starlib_shutdown, star_set_net, &
         star_set_RSP_flag, star_set_v_flag
      use eos_lib, only: alloc_eos_handle, eos_ptr
      use kap_lib, only: alloc_kap_handle, kap_ptr
      use rsp_eval_eos_and_kap
      use rsp_lina, only: mesa_eos_kap
      use rsp_relax_env, only: EOP
      use rsp_step, only: eval_vars, eval_eqns, init_HYD, HYD, do1_eos_and_kap
      use rsp, only: rsp_setup_part1, rsp_setup_part2, rsp_one_step
      use alloc, only: set_var_info, allocate_star_info_arrays
      integer, intent(in) :: star_id
      integer :: ierr, k, j
      character(len=512) :: caches_dir, log_tmp
      real(dp) :: Pg, dPgdV, dPgdT, Pr, dPrdT, eg, degdV, degdT, er, derdV, derdT
      real(dp) :: CSND, CP, CPV, CPT, Q, QV, QT, OP, OPV, OPT
      real(dp) :: T_out, Pg_out, CSND_o, CP_o, Q_o, OP_o, rho_o, V_o, e_val
      real(dp) :: T_s, P_s, kap_s, Teff_s, P_surf_val
      character(len=64) :: cid

      call get_environment_variable('MESA_CACHES_DIR', caches_dir)
      if (len_trim(caches_dir) > 0) then
         s% job% eosDT_cache_dir = trim(caches_dir) // '/eosDT_cache'
         s% job% kap_cache_dir = trim(caches_dir) // '/kap_cache'
         s% job% ionization_cache_dir = trim(caches_dir) // '/ionization_cache'
         s% job% rates_cache_dir = trim(caches_dir) // '/rates_cache'
      end if
      s% job% mesa_dir = trim(mesa_dir)
      call get_environment_variable('ORACLE_LOG_DIR', log_tmp)
      if (len_trim(log_tmp) == 0) log_tmp = 'build'
      s% log_directory = trim(log_tmp)

      ierr = 0
      call starlib_init(s, ierr)
      if (ierr /= 0) stop 'starlib_init failed'
      s% eos_handle = alloc_eos_handle(ierr)
      if (ierr /= 0) stop 'alloc_eos_handle failed'
      call eos_ptr(s% eos_handle, s% eos_rq, ierr)
      if (ierr /= 0) stop 'eos_ptr failed'
      s% kap_handle = alloc_kap_handle(ierr)
      if (ierr /= 0) stop 'alloc_kap_handle failed'
      call kap_ptr(s% kap_handle, s% kap_rq, ierr)
      if (ierr /= 0) stop 'kap_ptr failed'
      s% kap_rq% Zbase = 0.007d0
      call star_set_net(star_id, 'o18_and_ne22.net', ierr)
      if (ierr /= 0) stop 'star_set_net failed'

      ! Size star to NZN=6 envelope cleanly for unit/step/micro tests
      s% RSP_flag = .true.
      s% v_flag = .true.
      call set_var_info(s, ierr)
      if (ierr /= 0) stop 'set_var_info failed'
      s% nz = 6
      NZN = 6
      call allocate_star_info_arrays(s, ierr)
      if (ierr /= 0) stop 'allocate_star_info_arrays failed'
      call init_def(s)
      call init_allocate(s, 6)

      s% job% initial_zfracs = 6 ! AGSS09
      s% initial_dump_missing_heaviest = .true.
      s% RSP_X = 0.73d0
      s% RSP_Z = 0.007d0
      s% initial_he3 = -1.0d0
      s% cgrav(:) = standard_cgrav
      call init_for_rsp_eos_and_kap(s)
      s% solver_iter = 0
      do k = 1, s% nz
         s% xa(:, k) = xa(1:s% species)
         s% X(k) = X
         s% Y(k) = Y
         s% Z(k) = Z
         s% abar(k) = abar
         s% zbar(k) = zbar
         s% opacity(k) = 1.0d-2
      end do

      ! 1. init_for_rsp_eos_and_kap
      cid = 'micro_init_chem'
      call emit_r(cid, 'in', 'RSP_X', s% RSP_X)
      call emit_r(cid, 'in', 'RSP_Z', s% RSP_Z)
      call emit_r(cid, 'out', 'X', X)
      call emit_r(cid, 'out', 'Y', Y)
      call emit_r(cid, 'out', 'Z', Z)
      call emit_r(cid, 'out', 'abar', abar)
      call emit_r(cid, 'out', 'zbar', zbar)
      call emit_r(cid, 'out', 'z53bar', z53bar)
      call emit_r(cid, 'out', 'XC', XC)
      call emit_r(cid, 'out', 'XN', XN)
      call emit_r(cid, 'out', 'XO', XO)
      call emit_r(cid, 'out', 'Xne', Xne)
      do j = 1, s% species
         call emit_r(cid, 'out', fk('xa', j), xa(j))
      end do

      ! 2. Standalone RSP EOS/kap + inversion routines across 3 regime points
      call emit_single_micro_point('micro_pt_cool', 1, 6.0d3, 1.0d9)
      call emit_single_micro_point('micro_pt_he_ion', 2, 4.2d4, 5.0d6)
      call emit_single_micro_point('micro_pt_deep', 3, 2.5d5, 1.0d3)

      ! 3. Atmosphere surface P, T, kap:
      ! Upstream MESA 26.4.1 get_surf_P_T_kap (rsp_eval_eos_and_kap.f90:809-823)
      ! declares Teff intent(out) and passes it uninitialized to intent(in)
      ! get_atm_PT_legacy_grey_and_kap (logT = -Infinity / UB). Skip direct oracle
      ! emission here and document in handoff.

      ! 4. 6-zone hydrostatic-like envelope for init_HYD, eval_vars, eval_eqns, HYD, get_Psurf
      call emit_6zone_hyd_cases()

      Pg = 0d0; dPgdV = 0d0; dPgdT = 0d0; Pr = 0d0; dPrdT = 0d0
      eg = 0d0; degdV = 0d0; degdT = 0d0; er = 0d0; derdV = 0d0; derdT = 0d0
      CSND = 0d0; CP = 0d0; CPV = 0d0; CPT = 0d0; Q = 0d0; QV = 0d0; QT = 0d0
      OP = 0d0; OPV = 0d0; OPT = 0d0; T_out = 0d0; Pg_out = 0d0
      CSND_o = 0d0; CP_o = 0d0; Q_o = 0d0; OP_o = 0d0; rho_o = 0d0
      V_o = 0d0; e_val = 0d0; P_surf_val = 0d0; k = 0
      T_s = 0d0; P_s = 0d0; kap_s = 0d0; Teff_s = 0d0
   end subroutine emit_micro_and_hyd_cases

   subroutine emit_single_micro_point(cid, k, T_in, V_in)
      use rsp_eval_eos_and_kap
      use rsp_lina, only: mesa_eos_kap
      use rsp_relax_env, only: EOP
      character(len=*), intent(in) :: cid
      integer, intent(in) :: k
      real(dp), intent(in) :: T_in, V_in
      integer :: ierr
      real(dp) :: Pg, dPgdV, dPgdT, Pr, dPrdT, eg, degdV, degdT, er, derdV, derdT
      real(dp) :: CSND, CP, CPV, CPT, Q, QV, QT, OP, OPV, OPT
      real(dp) :: T_o, Pg_o, CSND_o, CP_o, Q_o, OP_o, rho_g, rho_o, V_o, e_val, SVEL_o

      ierr = 0
      s% opacity_factor = 1.0d0
      s% T(k) = T_in
      s% lnT(k) = log(T_in)
      s% rho(k) = 1.0d0 / V_in
      s% lnd(k) = log(s% rho(k))

      call emit_r(cid, 'in', 'T_in', T_in)
      call emit_r(cid, 'in', 'V_in', V_in)

      call eval_mesa_eos_and_kap(s, k, T_in, V_in, &
         Pg, dPgdV, dPgdT, Pr, dPrdT, eg, degdV, degdT, er, derdV, derdT, &
         CSND, CP, CPV, CPT, Q, QV, QT, OP, OPV, OPT, ierr)
      if (ierr /= 0) stop 'eval_mesa_eos_and_kap failed'
      call emit_r(cid, 'out', 'Pg', Pg)
      call emit_r(cid, 'out', 'dPgdV', dPgdV)
      call emit_r(cid, 'out', 'dPgdT', dPgdT)
      call emit_r(cid, 'out', 'Pr', Pr)
      call emit_r(cid, 'out', 'dPrdT', dPrdT)
      call emit_r(cid, 'out', 'egas', eg)
      call emit_r(cid, 'out', 'degdV', degdV)
      call emit_r(cid, 'out', 'degdT', degdT)
      call emit_r(cid, 'out', 'erad', er)
      call emit_r(cid, 'out', 'derdV', derdV)
      call emit_r(cid, 'out', 'derdT', derdT)
      call emit_r(cid, 'out', 'CSND', CSND)
      call emit_r(cid, 'out', 'CP', CP)
      call emit_r(cid, 'out', 'CPV', CPV)
      call emit_r(cid, 'out', 'CPT', CPT)
      call emit_r(cid, 'out', 'Q', Q)
      call emit_r(cid, 'out', 'QV', QV)
      call emit_r(cid, 'out', 'QT', QT)
      call emit_r(cid, 'out', 'OP', OP)
      call emit_r(cid, 'out', 'OPV', OPV)
      call emit_r(cid, 'out', 'OPT', OPT)

      ! EOP (rsp_relax_env)
      call EOP(s, k, T_in, Pg + Pr, V_o, e_val, CP_o, Q_o, SVEL_o, OP_o, ierr)
      if (ierr /= 0) stop 'EOP failed'
      call emit_r(cid, 'out', 'eop_V', V_o)
      call emit_r(cid, 'out', 'eop_E', e_val)
      call emit_r(cid, 'out', 'eop_CP', CP_o)
      call emit_r(cid, 'out', 'eop_Q', Q_o)
      call emit_r(cid, 'out', 'eop_OP', OP_o)

      ! mesa_eos_kap (rsp_lina)
      call mesa_eos_kap(s, k, T_in, V_in, Pg_o, dPgdV, dPgdT, &
         e_val, degdV, degdT, CP_o, CPV, CPT, &
         Q_o, QV, QT, OP_o, OPV, OPT, ierr)
      if (ierr /= 0) stop 'mesa_eos_kap failed'
      call emit_r(cid, 'out', 'lina_P', Pg_o)
      call emit_r(cid, 'out', 'lina_E', e_val)
      call emit_r(cid, 'out', 'lina_OP', OP_o)
      call emit_r(cid, 'out', 'lina_CP', CP_o)

      ! eval1_gamma_PT_getRho & inverse P/T solvers
      rho_g = eval1_gamma_PT_getRho(s, k, Pg + Pr, T_in, ierr)
      if (ierr /= 0) stop 'eval1_gamma_PT_getRho failed'
      call emit_r(cid, 'out', 'gamma_rho', rho_g)
      call eval1_mesa_Rho_given_PT(s, k, Pg + Pr, T_in, 0.98d0*(1.0d0/V_in), rho_o, ierr)
      if (ierr /= 0) stop 'eval1_mesa_Rho_given_PT failed'
      call emit_r(cid, 'out', 'rho_given_pt', rho_o)
      call eval1_mesa_T_given_DP(s, k, V_in, Pg + Pr, 0.99d0*T_in, T_o, ierr)
      if (ierr /= 0) stop 'eval1_mesa_T_given_DP failed'
      call emit_r(cid, 'out', 't_given_dp', T_o)

      ! eval1_mesa_eosDEgas_and_kap & eval1_mesa_eosDE_and_kap
      s% T(k) = 0.98d0 * T_in
      s% lnT(k) = log(s% T(k))
      call eval1_mesa_eosDEgas_and_kap(s, k, .false., eg, V_in, T_o, Pg_o, CSND_o, CP_o, Q_o, OP_o, ierr)
      if (ierr /= 0) stop 'eval1_mesa_eosDEgas_and_kap failed'
      call emit_r(cid, 'out', 'degas_T', T_o)
      call emit_r(cid, 'out', 'degas_Pg', Pg_o)
      call emit_r(cid, 'out', 'degas_OP', OP_o)

      s% T(k) = 0.98d0 * T_in
      s% lnT(k) = log(s% T(k))
      call eval1_mesa_eosDE_and_kap(s, k, .false., eg + er, V_in, T_o, Pg_o, CSND_o, CP_o, Q_o, OP_o, ierr)
      if (ierr /= 0) stop 'eval1_mesa_eosDE_and_kap failed'
      call emit_r(cid, 'out', 'de_T', T_o)
      call emit_r(cid, 'out', 'de_Pg', Pg_o)
      call emit_r(cid, 'out', 'de_OP', OP_o)

      ! set_Rho_for_new_Pgas, set_T_for_new_egas, set_T_for_new_Pgas, set_T_for_new_energy
      s% T(k) = T_in
      s% lnT(k) = log(T_in)
      s% rho(k) = 0.99d0 / V_in
      s% lnd(k) = log(s% rho(k))
      s% Pgas(k) = Pg
      call set_Rho_for_new_Pgas(s, k, ierr)
      if (ierr /= 0) stop 'set_Rho_for_new_Pgas failed'
      call emit_r(cid, 'out', 'new_pgas_rho', s% rho(k))

      s% T(k) = 0.99d0 * T_in
      s% lnT(k) = log(s% T(k))
      s% rho(k) = 1.0d0 / V_in
      s% lnd(k) = log(s% rho(k))
      s% egas(k) = eg
      call set_T_for_new_egas(s, k, ierr)
      if (ierr /= 0) stop 'set_T_for_new_egas failed'
      call emit_r(cid, 'out', 'new_egas_T', s% T(k))

      s% T(k) = 0.99d0 * T_in
      s% lnT(k) = log(s% T(k))
      s% Pgas(k) = Pg
      call set_T_for_new_Pgas(s, k, ierr)
      if (ierr /= 0) stop 'set_T_for_new_Pgas failed'
      call emit_r(cid, 'out', 'new_pgas_T', s% T(k))

      s% T(k) = 0.99d0 * T_in
      s% lnT(k) = log(s% T(k))
      s% energy(k) = eg + er
      call set_T_for_new_energy(s, k, 1.0d-11, 1.0d-11*log(10.0d0), ierr)
      if (ierr /= 0) stop 'set_T_for_new_energy failed'
      call emit_r(cid, 'out', 'new_energy_T', s% T(k))
   end subroutine emit_single_micro_point

   subroutine emit_6zone_hyd_cases()
      use rsp_eval_eos_and_kap
      use rsp_step, only: eval_vars, eval_eqns, init_HYD, HYD, do1_eos_and_kap, get_Psurf
      integer, parameter :: N = 6
      integer :: ierr, i, k, row, col
      real(dp) :: p_surf
      character(len=64) :: cid

      call init_def(s)
      s% RSP_nz = N
      s% RSP_nz_outer = 2
      s% RSP_T_anchor = 1.1d4
      s% RSP_T_inner = 2.0d5
      s% RSP_mass = 4.165d0
      s% RSP_L = 1438.8d0
      s% RSP_Teff = 6057.2d0
      s% RSP_alfa = 1.2d0
      s% RSP_alfap = 1.0d0
      s% RSP_alfam = 0.25d0
      s% RSP_alfat = 0.01d0
      s% RSP_alfac = 1.0d0
      s% RSP_alfas = 1.0d0
      s% RSP_alfad = 1.0d0
      s% RSP_gammar = 1.0d0
      s% RSP_nz_div_IBOTOM = 6.0d0
      s% RSP_min_tau_for_turbulent_flux = 0.0d0
      s% RSP_use_Prad_for_Psurf = .true.
      s% RSP_use_atm_grey_with_kap_for_Psurf = .false.
      s% RSP_fixed_Psurf = .false.
      s% RSP_hydro_only = .false.
      s% tau_factor = 1.5d-3
      s% tau_base = 2.0d0 / 3.0d0
      call init_def(s)
      call turn_on_time_weighting(s)
      call init_allocate(s, N)
      call init_for_rsp_eos_and_kap(s)

      s% mstar = 8.28172711145738d33
      s% M_center = 6.69650916619927d33
      s% xmstar = s% mstar - s% M_center
      s% R_center = 3.34612271027266d11
      s% L_center = 5.5077264d36
      s% v_center = 0.0d0
      s% dt = 1200.0d0

      do k = 1, N
         s% dm(k) = s% xmstar / dble(N)
         s% m(k) = s% mstar - dble(k - 1) * s% dm(k)
         s% r(k) = 2.4d12 - 3.4d11 * dble(k - 1)
         s% T(k) = 6.0d3 + 2.0d4 * dble(k - 1)
         s% v(k) = -1.0d4 * dble(N + 1 - k)
         s% RSP_w(k) = 2.0d4 * dble(k)
         s% RSP_Et(k) = s% RSP_w(k)**2
         s% f_Edd(k) = 1.0d0 / 3.0d0
         s% erad(k) = 7.56573325028d-15 * (s% T(k)**4) * 1.0d5
         s% Fr(k) = 5.5d36 / (4.0d0 * 3.1415926535897932d0 * s% r(k)**2)
         s% L(k) = 5.5d36
         s% L_start(k) = 5.5d36
         s% xa(:, k) = xa(1:s% species)
      end do
      cid = 'hyd_6zone_eqns'
      call emit_i(cid, 'in', 'nzn', N)
      call emit_r(cid, 'in', 'dt', s% dt)
      call emit_r(cid, 'in', 'mstar', s% mstar)
      call emit_r(cid, 'in', 'M_center', s% M_center)
      call emit_r(cid, 'in', 'R_center', s% R_center)
      call emit_r(cid, 'in', 'L_center', s% L_center)
      call emit_r(cid, 'in', 'v_center', s% v_center)
      do k = 1, N
         call emit_r(cid, 'in', fk('dm', k), s% dm(k))
         call emit_r(cid, 'in', fk('r', k), s% r(k))
         call emit_r(cid, 'in', fk('T', k), s% T(k))
         call emit_r(cid, 'in', fk('v', k), s% v(k))
         call emit_r(cid, 'in', fk('RSP_w', k), s% RSP_w(k))
         call emit_r(cid, 'in', fk('Fr', k), s% Fr(k))
         call emit_r(cid, 'in', fk('L', k), s% L(k))
         call emit_r(cid, 'in', fk('L_start', k), s% L_start(k))
      end do

      call set_star_vars(s, ierr)
      if (ierr /= 0) stop 'set_star_vars in 6zone failed'
      s% m_grav(1:N) = s% m(1:N)

      call init_HYD(s, ierr)
      if (ierr /= 0) stop 'init_HYD failed'
      do k = 1, N
         call emit_r(cid, 'out', fk('init_Pgas', k), s% Pgas(k))
         call emit_r(cid, 'out', fk('init_Prad', k), s% Prad(k))
         call emit_r(cid, 'out', fk('init_op', k), s% opacity(k))
         call emit_r(cid, 'out', fk('init_Fr', k), s% Fr(k))
         call emit_r(cid, 'out', fk('init_Lc', k), s% Lc(k))
         call emit_r(cid, 'out', fk('init_Lt', k), s% Lt(k))
      end do
      do row = 1, 5*N + 1
         call emit_r(cid, 'out', fi('init_HR', row), HR(row))
      end do
      do row = 1, 5*N + 1
         do col = 1, LD_HD
            call emit_r(cid, 'out', fk_2('init_HD', row, col), HD(col, row))
         end do
      end do

      p_surf = get_Psurf(s, ierr)
      if (ierr /= 0) stop 'get_Psurf failed'
      call emit_r(cid, 'out', 'p_surf', p_surf)

      call eval_eqns(s, p_surf)
      do row = 1, 5*N + 1
         call emit_r(cid, 'out', fi('psurf_HR', row), HR(row))
      end do

      ! Also test 1 full HYD step if it converges cleanly
      s% RSP_max_retries_per_step = 4
      s% RSP_max_iters_per_try = 25
      s% RSP_tol_max_corr = 1.0d-8
      s% RSP_tol_max_resid = 1.0d-6
      call HYD(s, ierr)
      call emit_i(cid, 'out', 'hyd_ierr', ierr)
      if (ierr == 0) then
         do k = 1, N
            call emit_r(cid, 'out', fk('hyd_r', k), s% r(k))
            call emit_r(cid, 'out', fk('hyd_T', k), s% T(k))
            call emit_r(cid, 'out', fk('hyd_v', k), s% v(k))
            call emit_r(cid, 'out', fk('hyd_w', k), s% RSP_w(k))
            call emit_r(cid, 'out', fk('hyd_Fr', k), s% Fr(k))
         end do
      end if
   end subroutine emit_6zone_hyd_cases

   character(len=64) function fk_2(name, i1, i2)
      character(len=*), intent(in) :: name
      integer, intent(in) :: i1, i2
      write(fk_2, '(A,A,I0,A,I0,A)') trim(name), '(', i1, ',', i2, ')'
   end function fk_2
