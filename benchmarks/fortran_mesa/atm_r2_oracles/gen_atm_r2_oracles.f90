! SPDX-License-Identifier: GPL-3.0-or-later
! Generate MESA 26.4.1 Round-2 IEEE-754 hex oracles for the `atm` module (#1557).

module r2_callbacks
  use const_def, only: dp, strlen
  use eos_def, only: num_eos_basic_results, &
       i_lnPgas, i_lnE, i_lnS, i_mu, i_lnfree_e, i_eta, &
       i_grad_ad, i_chiRho, i_chiT, i_Cp, i_Cv, i_gamma1, i_gamma3
  use math_lib, only: exp, log, pow

  implicit none

  real(dp), save :: eos_lnP_floor = -1.0e99_dp
  integer, save :: eos_fail_countdown = -1
  integer, save :: kap_fail_countdown = -1
  logical, save :: kap_slow_mode = .false.
  integer, save :: kap_call_count = 0

contains

  subroutine reset_callbacks()
    eos_lnP_floor = -1.0e99_dp
    eos_fail_countdown = -1
    kap_fail_countdown = -1
    kap_slow_mode = .false.
    kap_call_count = 0
  end subroutine reset_callbacks

  subroutine analytic_eos_proc( &
       lnP, lnT, lnRho, res, dres_dlnRho, dres_dlnT, ierr)
    real(dp), intent(in) :: lnP, lnT
    real(dp), intent(out) :: lnRho
    real(dp), dimension(:), intent(out) :: res, dres_dlnRho, dres_dlnT
    integer, intent(out) :: ierr

    real(dp), parameter :: R_SPEC = 8.31446261815324e7_dp / 0.6_dp
    real(dp), parameter :: ARAD_THIRD = 7.565733250280005e-15_dp / 3.0_dp
    real(dp) :: P, T, P_rad, P_gas, rho, beta_gas, chi_rho, chi_T
    real(dp) :: gamma3m1, gamma1, grad_ad, cv, cp

    ierr = 0
    lnRho = 0.0_dp
    res = 0.0_dp
    dres_dlnRho = 0.0_dp
    dres_dlnT = 0.0_dp

    if (eos_fail_countdown > 0) then
       eos_fail_countdown = eos_fail_countdown - 1
       if (eos_fail_countdown == 0) then
          ierr = -1
          return
       end if
    end if

    if (lnP < eos_lnP_floor .or. lnP /= lnP .or. lnT /= lnT .or. &
        abs(lnP) > 1.0e300_dp .or. abs(lnT) > 1.0e300_dp) then
       ierr = -1
       return
    end if

    P = exp(lnP)
    T = exp(lnT)
    P_rad = ARAD_THIRD * (T * T * T * T)
    P_gas = P - P_rad
    if (P_gas <= 1.0e-30_dp * P .or. P_gas /= P_gas) then
       ierr = -1
       return
    end if

    rho = P_gas / (R_SPEC * T)
    if (rho <= 0.0_dp .or. rho /= rho) then
       ierr = -1
       return
    end if
    lnRho = log(rho)

    beta_gas = P_gas / P
    chi_rho = beta_gas
    chi_T = 4.0_dp - 3.0_dp * beta_gas
    gamma3m1 = (2.0_dp * (4.0_dp - 3.0_dp * beta_gas)) / &
               (3.0_dp * beta_gas + 24.0_dp * (1.0_dp - beta_gas))
    gamma1 = beta_gas + gamma3m1 * chi_T
    grad_ad = gamma3m1 / gamma1
    cv = R_SPEC * (1.5_dp + 12.0_dp * (1.0_dp - beta_gas) / beta_gas)
    cp = cv + (P * (chi_T * chi_T)) / (rho * T * chi_rho)

    res(i_lnPgas) = log(P_gas)
    res(i_lnE) = log(cv * T)
    res(i_lnS) = 1.0_dp
    res(i_mu) = 0.6_dp
    res(i_lnfree_e) = -0.35_dp
    res(i_eta) = -5.0_dp
    res(i_grad_ad) = grad_ad
    res(i_chiRho) = chi_rho
    res(i_chiT) = chi_T
    res(i_Cp) = cp
    res(i_Cv) = cv
    res(i_gamma1) = gamma1
    res(i_gamma3) = 1.0_dp + gamma3m1

    dres_dlnRho(i_lnPgas) = 1.0_dp
    dres_dlnT(i_lnPgas) = 1.0_dp
  end subroutine analytic_eos_proc

  subroutine analytic_kap_proc( &
       lnRho, lnT, res, dres_dlnRho, dres_dlnT, &
       kap, dlnkap_dlnRho, dlnkap_dlnT, ierr)
    real(dp), intent(in) :: lnRho, lnT
    real(dp), dimension(:), intent(in) :: res, dres_dlnRho, dres_dlnT
    real(dp), intent(out) :: kap, dlnkap_dlnRho, dlnkap_dlnT
    integer, intent(out) :: ierr

    real(dp) :: rho, T, kap_es, kap_kr, kap_hminus, k_tot

    ierr = 0
    kap = 0.0_dp
    dlnkap_dlnRho = 0.0_dp
    dlnkap_dlnT = 0.0_dp
    kap_call_count = kap_call_count + 1

    if (kap_fail_countdown > 0) then
       kap_fail_countdown = kap_fail_countdown - 1
       if (kap_fail_countdown == 0) then
          ierr = -1
          return
       end if
    end if

    if (lnRho /= lnRho .or. lnT /= lnT .or. &
        abs(lnRho) > 1.0e300_dp .or. abs(lnT) > 1.0e300_dp) then
       ierr = -1
       return
    end if

    if (kap_slow_mode) then
       ! Oscillate gently so max_iters = 1 cannot converge.
       kap = 0.35_dp + 0.05_dp * mod(kap_call_count, 2)
       dlnkap_dlnRho = 0.0_dp
       dlnkap_dlnT = 0.0_dp
       return
    end if

    rho = exp(lnRho)
    T = exp(lnT)
    kap_es = 0.34_dp
    kap_kr = 1.0e23_dp * 0.02_dp * 0.7_dp * rho * pow(T, -3.5_dp)
    kap_hminus = 0.05_dp * pow(rho / 1.0e-7_dp, 0.3_dp) * pow(T / 5000.0_dp, 1.5_dp)
    k_tot = kap_es + kap_kr + kap_hminus
    kap = k_tot
    dlnkap_dlnRho = (kap_kr + 0.3_dp * kap_hminus) / k_tot
    dlnkap_dlnT = (-3.5_dp * kap_kr + 1.5_dp * kap_hminus) / k_tot
  end subroutine analytic_kap_proc

end module r2_callbacks

program gen_atm_r2_oracles
  use atm_def
  use atm_lib
  use atm_utils
  use table_atm
  use atm_table
  use atm_t_tau_relations
  use atm_t_tau_uniform
  use atm_t_tau_varying
  use atm_irradiated
  use const_def
  use eos_lib, only: eos_init, eos_shutdown
  use kap_lib, only: kap_init, kap_shutdown
  use math_lib, only: math_init
  use utils_lib, only: realloc_double2
  use r2_callbacks
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic

  implicit none

  integer, parameter :: out_unit = 42
  character(len=512) :: out_path, synth_root, saved_data_dir
  character(len=256) :: mesa_dir_env, sdk_ver, fflags_env
  integer :: ierr, n_args
  real(dp) :: pos_zero, neg_zero, pos_sub, neg_sub, pos_tiny, neg_tiny
  real(dp) :: pos_huge, neg_huge, pos_inf, neg_inf, qnan, neg_qnan

  n_args = command_argument_count()
  if (n_args >= 1) then
     call get_command_argument(1, out_path)
  else
     out_path = 'mesa_26_4_1_atm_r2_oracles.tsv'
  end if
  if (n_args >= 2) then
     call get_command_argument(2, synth_root)
  else
     synth_root = 'build/synth_data'
  end if

  call get_environment_variable('MESA_DIR', mesa_dir_env)
  call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
  call get_environment_variable('ORACLE_FFLAGS', fflags_env)
  if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'

  pos_zero = transfer(int(Z'0000000000000000', int64), 0.0_dp)
  neg_zero = transfer(int(Z'8000000000000000', int64), 0.0_dp)
  pos_sub  = transfer(int(Z'0000000000000001', int64), 0.0_dp)
  neg_sub  = transfer(int(Z'8000000000000001', int64), 0.0_dp)
  pos_tiny = tiny(1.0_dp)
  neg_tiny = -tiny(1.0_dp)
  pos_huge = huge(1.0_dp)
  neg_huge = -huge(1.0_dp)
  pos_inf  = ieee_value(1.0_dp, ieee_positive_inf)
  neg_inf  = ieee_value(1.0_dp, ieee_negative_inf)
  qnan     = transfer(int(Z'7FF8000000000000', int64), 0.0_dp)
  neg_qnan = transfer(int(Z'FFF8000000000000', int64), 0.0_dp)

  call do_const_init(trim(mesa_dir_env), ierr)
  if (ierr /= 0) stop 'do_const_init failed'
  call math_init()
  call eos_init(' ', .false., ierr)
  if (ierr /= 0) stop 'eos_init failed'
  call kap_init(.false., ' ', ierr)
  if (ierr /= 0) stop 'kap_init failed'
  call atm_init(.false., ierr)
  if (ierr /= 0) stop 'atm_init failed'

  open(unit=out_unit, file=trim(out_path), status='replace', action='write', iostat=ierr)
  if (ierr /= 0) stop 'failed to open output TSV'

  write(out_unit, '(a)') '# MESA 26.4.1 atm Round-2 IEEE-754 hex oracles (#1557)'
  write(out_unit, '(a)') '# sdk_version: ' // trim(sdk_ver)
  write(out_unit, '(a)') '# fflags: ' // trim(fflags_env)
  write(out_unit, '(a)') 'kind' // char(9) // 'id' // char(9) // 'k1' // char(9) // &
    'k2' // char(9) // 'k3' // char(9) // 'ierr' // char(9) // 'n_vals' // char(9) // 'hex_vals'

  call emit_t_tau_relations()
  flush(out_unit)
  call emit_atm_utils_and_lib()
  flush(out_unit)
  call emit_table_atm_and_eval_table()
  flush(out_unit)
  call emit_t_tau_uniform_and_build()
  flush(out_unit)
  call emit_t_tau_varying_and_build()
  flush(out_unit)
  call emit_irradiated()
  flush(out_unit)
  call emit_synth_table_loader()
  flush(out_unit)

  close(out_unit)

  call atm_shutdown()
  call kap_shutdown()
  call eos_shutdown()

contains

  character(len=16) function hex64(x)
    real(dp), intent(in) :: x
    integer(int64) :: bits
    bits = transfer(x, bits)
    write(hex64, '(z16.16)') bits
  end function hex64

  subroutine write_row(kind, cid, k1, k2, k3, err, vals, n)
    character(len=*), intent(in) :: kind, cid
    integer, intent(in) :: k1, k2, k3, err, n
    real(dp), intent(in) :: vals(:)
    integer :: i
    write(out_unit, '(a,a,a,a,i0,a,i0,a,i0,a,i0,a,i0)', advance='no') &
         trim(kind), char(9), trim(cid), char(9), k1, char(9), k2, char(9), &
         k3, char(9), err, char(9), n
    if (n == 0) then
       write(out_unit, '(a)') char(9)//'-'
    else
       write(out_unit, '(a)', advance='no') char(9)
       do i = 1, n
          if (i > 1) write(out_unit, '(a)', advance='no') ','
          write(out_unit, '(a)', advance='no') hex64(vals(i))
       end do
       write(out_unit, *)
    end if
  end subroutine write_row

  subroutine emit_t_tau_relations()
    integer :: ids(4), ii, j, k, err
    character(len=16) :: names(4)
    real(dp) :: taus(24), teffs(16), vals(4), tau_base, lnT, dq
    ids = [ATM_T_TAU_EDDINGTON, ATM_T_TAU_SOLAR_HOPF, &
           ATM_T_TAU_KRISHNA_SWAMY, ATM_T_TAU_TRAMPEDACH_SOLAR]
    names = ['Eddington       ', 'solar_Hopf      ', &
             'Krishna_Swamy   ', 'Trampedach_solar']

    do ii = 1, 4
       tau_base = 0.0_dp
       call get_T_tau_base(ids(ii), tau_base, err)
       vals(1) = tau_base
       call write_row('T_TAU_BASE', trim(names(ii)), ids(ii), 0, 0, err, vals, 1)
    end do

    taus = [1.0e-6_dp, 1.0e-4_dp, 0.05_dp, 0.07407426_dp, 0.07407427_dp, &
            0.07407428_dp, 0.1_dp, 2.0_dp/3.0_dp, 1.0_dp, 2.0_dp, 10.0_dp, &
            100.0_dp, -1.0_dp, pos_zero, neg_zero, pos_sub, neg_sub, &
            pos_tiny, neg_tiny, pos_huge, neg_huge, pos_inf, neg_inf, qnan]
    teffs = [2000.0_dp, 5772.0_dp, 10000.0_dp, 40000.0_dp, -5772.0_dp, &
             pos_zero, neg_zero, pos_sub, neg_sub, pos_tiny, neg_tiny, &
             pos_huge, neg_huge, pos_inf, neg_inf, qnan]

    do ii = 1, 4
       do j = 1, size(taus)
          dq = 0.0_dp
          err = 0
          call eval_T_tau_dq_dtau(ids(ii), taus(j), dq, err)
          vals(1) = taus(j)
          vals(2) = dq
          call write_row('T_TAU_DQ', trim(names(ii)), ids(ii), j, 0, err, vals, 2)
       end do
       do j = 1, 14
          do k = 1, 6
             lnT = 0.0_dp
             err = 0
             call eval_T_tau(ids(ii), taus(j), teffs(k), lnT, err)
             vals(1) = taus(j)
             vals(2) = teffs(k)
             vals(3) = lnT
             call write_row('T_TAU_EVAL', trim(names(ii)), ids(ii), j, k, err, vals, 3)
          end do
       end do
       ! Edge combinations across Teff edges and tau edges
       do j = 14, size(taus)
          do k = 6, size(teffs)
             if (j == k + 8 .or. j == 15 .or. k == 16) then
                lnT = 0.0_dp
                err = 0
                call eval_T_tau(ids(ii), taus(j), teffs(k), lnT, err)
                vals(1) = taus(j)
                vals(2) = teffs(k)
                vals(3) = lnT
                call write_row('T_TAU_EVAL_EDGE', trim(names(ii)), ids(ii), j, k, err, vals, 3)
             end if
          end do
       end do
       ! Negative qNaN spot check
       dq = 0.0_dp
       call eval_T_tau_dq_dtau(ids(ii), neg_qnan, dq, err)
       vals(1) = neg_qnan
       vals(2) = dq
       call write_row('T_TAU_DQ', trim(names(ii)), ids(ii), 99, 0, err, vals, 2)
    end do
  end subroutine emit_t_tau_relations

  subroutine emit_atm_utils_and_lib()
    integer :: i, err
    real(dp) :: xs(13), val, slope, vals(12)
    real(dp) :: ls(8), rs(8), ms(8), cs(4), teff, g, Lout, Tout, gradr
    real(dp) :: ts(4), ps(4), rhos(4), taus(4), kaps(4)

    ! Dense sweep across E2 interpolant knots and midpoints [0, 30]
    do i = 0, 600
       val = 0.0_dp
       slope = 0.0_dp
       err = 0
       if (i <= 400) then
          vals(1) = real(i, dp) * 0.005_dp
       else
          vals(1) = 2.0_dp + real(i - 400, dp) * 0.14_dp
       end if
       call eval_E2(vals(1), val, slope, err)
       vals(2) = val
       vals(3) = slope
       call write_row('E2_GRID', 'knot_sweep', i, 0, 0, err, vals, 3)
    end do

    xs = [-1.0e3_dp, -1.0_dp, neg_tiny, neg_zero, pos_zero, pos_sub, neg_sub, &
          pos_tiny, 30.0_dp, 30.01_dp, pos_huge, pos_inf, qnan]
    do i = 1, size(xs)
       val = 0.0_dp
       slope = 0.0_dp
       call eval_E2(xs(i), val, slope, err)
       vals(1) = xs(i)
       vals(2) = val
       vals(3) = slope
       call write_row('E2_EDGE', 'edge', i, 0, 0, err, vals, 3)
    end do
    val = 0.0_dp; slope = 0.0_dp
    call eval_E2(neg_inf, val, slope, err)
    vals(1) = neg_inf; vals(2) = val; vals(3) = slope
    call write_row('E2_EDGE', 'edge_ninf', 14, 0, 0, err, vals, 3)
    val = 0.0_dp; slope = 0.0_dp
    call eval_E2(neg_qnan, val, slope, err)
    vals(1) = neg_qnan; vals(2) = val; vals(3) = slope
    call write_row('E2_EDGE', 'edge_nqnan', 15, 0, 0, err, vals, 3)

    ls = [Lsun, 1.0e-4_dp*Lsun, 1.0e4_dp*Lsun, pos_zero, pos_tiny, pos_huge, pos_inf, qnan]
    rs = [Rsun, 0.1_dp*Rsun, 100.0_dp*Rsun, pos_zero, pos_tiny, pos_huge, pos_inf, qnan]
    ms = [Msun, 0.08_dp*Msun, 50.0_dp*Msun, pos_zero, pos_tiny, pos_huge, pos_inf, qnan]
    cs = [standard_cgrav, 0.0_dp, pos_huge, qnan]
    do i = 1, 8
       teff = 0.0_dp; g = 0.0_dp
       call eval_Teff_g(ls(i), rs(i), ms(i), cs(min(i,4)), teff, g)
       vals(1) = ls(i); vals(2) = rs(i); vals(3) = ms(i); vals(4) = cs(min(i,4))
       vals(5) = teff; vals(6) = g
       vals(7) = atm_Teff(ls(i), rs(i))
       Lout = atm_L(vals(7), rs(i))
       vals(8) = Lout
       Tout = atm_black_body_T(2.0_dp/3.0_dp, max(1.0_dp, teff))
       if (i > 3) Tout = atm_black_body_T(pos_zero, ls(i))
       vals(9) = Tout
       call write_row('ATM_LIB_TG', 'teff_g', i, 0, 0, 0, vals, 9)
    end do

    ts = [5772.0_dp, 1.0e4_dp, pos_zero, qnan]
    ps = [1.0e5_dp, 1.0e6_dp, pos_tiny, pos_inf]
    rhos = [1.0e-7_dp, 1.0e-6_dp, pos_sub, qnan]
    taus = [0.1_dp, 2.0_dp/3.0_dp, 10.0_dp, pos_zero]
    kaps = [0.35_dp, 1.0_dp, pos_huge, neg_sub]
    do i = 1, 4
       gradr = eval_Paczynski_gradr(ts(i), ps(i), rhos(i), taus(i), kaps(i), ls(i), ms(i), rs(i), cs(1))
       vals(1) = ts(i); vals(2) = ps(i); vals(3) = rhos(i); vals(4) = taus(i)
       vals(5) = kaps(i); vals(6) = ls(i); vals(7) = ms(i); vals(8) = rs(i)
       vals(9) = cs(1); vals(10) = gradr
       call write_row('PACZ_GRADR', 'paczynski', i, 0, 0, 0, vals, 10)
    end do
  end subroutine emit_atm_utils_and_lib

  subroutine dump_table_meta_and_splines(tid, tname, ai)
    integer, intent(in) :: tid
    character(len=*), intent(in) :: tname
    type(Atm_Info), intent(in) :: ai
    real(dp) :: vals(16)
    integer :: iz, ig, iT, k, ig_samples(3), it_samples(4), err
    real(dp) :: pg, dpg_T, dpg_g, T, dT_T, dT_g, zval

    ! First force load all Z slices via get_table_values so Pgas_interp/T_interp are populated
    do iz = 1, ai% nZ
       zval = 0.02_dp * pow(10.0_dp, ai% logZ(iz))
       call get_table_values(tid, zval, ai% logg_array(2), ai% Teff_array(2), &
            pg, dpg_T, dpg_g, T, dT_T, dT_g, err)
       vals(1) = ai% logZ(iz)
       vals(2) = ai% alphaFe(iz)
       call write_row('TBL_ZMETA', tname, tid, iz, 0, err, vals, 2)
    end do

    vals(1) = real(ai% nZ, dp)
    vals(2) = real(ai% nT, dp)
    vals(3) = real(ai% ng, dp)
    call write_row('TBL_DIMS', tname, tid, ai% nZ, ai% nT, ai% ng, vals, 3)

    do ig = 1, ai% ng
       vals(1) = ai% logg_array(ig)
       vals(2) = ai% Teff_bound(ig)
       call write_row('TBL_GLOG', tname, tid, ig, 0, 0, vals, 2)
    end do
    do iT = 1, ai% nT
       vals(1) = ai% Teff_array(iT)
       call write_row('TBL_TEFF', tname, tid, iT, 0, 0, vals, 1)
    end do

    ig_samples = [1, max(1, (ai% ng + 1)/2), ai% ng]
    it_samples = [1, 2, max(1, (ai% nT + 1)/2), ai% nT]
    do iz = 1, ai% nZ
       do ig = 1, 3
          do iT = 1, 4
             do k = 1, 4
                vals(k) = ai% Pgas_interp(k, ig_samples(ig), it_samples(iT), iz)
             end do
             if (tid /= ATM_TABLE_PHOTOSPHERE) then
                do k = 1, 4
                   vals(4+k) = ai% T_interp(k, ig_samples(ig), it_samples(iT), iz)
                end do
                call write_row('TBL_SPLINE', tname, tid, iz, &
                     ig_samples(ig)*1000 + it_samples(iT), 0, vals, 8)
             else
                call write_row('TBL_SPLINE', tname, tid, iz, &
                     ig_samples(ig)*1000 + it_samples(iT), 0, vals, 4)
             end if
          end do
       end do
    end do
  end subroutine dump_table_meta_and_splines

  subroutine emit_table_atm_and_eval_table()
    integer :: tids(7), i, j, err
    character(len=20) :: tnames(7)
    real(dp) :: vals(16), tb, zs(9), loggs(7), teffs(7)
    real(dp) :: pg, dpg_T, dpg_g, T, dT_T, dT_g
    real(dp) :: alfa, beta
    real(dp) :: lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap
    real(dp) :: lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap
    real(dp) :: l_v, r_v, m_v, g_v, teff_v
    logical :: skip

    tids = [ATM_TABLE_PHOTOSPHERE, ATM_TABLE_TAU_100, ATM_TABLE_TAU_10, &
            ATM_TABLE_TAU_1, ATM_TABLE_TAU_1M1, ATM_TABLE_WD_TAU_25, &
            ATM_TABLE_DB_WD_TAU_25]
    tnames = ['photosphere         ', 'tau_100             ', 'tau_10              ', &
              'tau_1               ', 'tau_1m1             ', 'wd_25               ', &
              'db_wd_25            ']

    do i = 1, 7
       tb = 0.0_dp; err = 0
       call get_table_base(tids(i), tb, err)
       vals(1) = tb
       call write_row('TBL_BASE', trim(tnames(i)), tids(i), 0, 0, err, vals, 1)
    end do

    call dump_table_meta_and_splines(ATM_TABLE_PHOTOSPHERE, 'photosphere', ai_two_thirds)
    call dump_table_meta_and_splines(ATM_TABLE_TAU_100, 'tau_100', ai_100)
    call dump_table_meta_and_splines(ATM_TABLE_TAU_10, 'tau_10', ai_10)
    call dump_table_meta_and_splines(ATM_TABLE_TAU_1, 'tau_1', ai_1)
    call dump_table_meta_and_splines(ATM_TABLE_TAU_1M1, 'tau_1m1', ai_1m1)
    call dump_table_meta_and_splines(ATM_TABLE_WD_TAU_25, 'wd_25', ai_wd_25)
    call dump_table_meta_and_splines(ATM_TABLE_DB_WD_TAU_25, 'db_wd_25', ai_db_wd_25)

    ! Exercise all Z windows (nZ=8), clamping, and IEEE edges in get_table_values
    zs = [1.0e-10_dp, 0.02_dp*pow(10.0_dp, -2.2_dp), 0.02_dp*pow(10.0_dp, -1.2_dp), &
          0.02_dp*pow(10.0_dp, -0.2_dp), 0.02_dp*pow(10.0_dp, 0.2_dp), 0.5_dp, &
          pos_zero, pos_sub, pos_huge]
    loggs = [-2.0_dp, 0.0_dp, 2.5_dp, 4.4_dp, 9.5_dp, 12.0_dp, pos_inf]
    ! Note: use off-knot interior Teff (2517, 18123) rather than exact knots (2500, 18000)
    ! because interp_evbicub_db (interp_2d/public/interp_2d_lib_db.f90:165, #1270) passes
    ! uninitialized stack (i, j) into herm2xy_db/zonfind_db, breaking tie selection at knots.
    teffs = [50.0_dp, 2517.0_dp, 5772.0_dp, 18123.0_dp, 50000.0_dp, 75000.0_dp, neg_inf]

    do i = 1, size(zs)
       pg = 0; dpg_T = 0; dpg_g = 0; T = 0; dT_T = 0; dT_g = 0; err = 0
       call get_table_values(ATM_TABLE_PHOTOSPHERE, zs(i), loggs(4), teffs(3), &
            pg, dpg_T, dpg_g, T, dT_T, dT_g, err)
       vals(1:9) = [zs(i), loggs(4), teffs(3), pg, dpg_T, dpg_g, T, dT_T, dT_g]
       call write_row('GTV_ZWIN', 'photosphere', i, 0, 0, err, vals, 9)
    end do
    do i = 1, 7
       do j = 1, size(loggs)
          pg = 0; dpg_T = 0; dpg_g = 0; T = 0; dT_T = 0; dT_g = 0; err = 0
          call get_table_values(tids(i), 0.02_dp, loggs(j), teffs(j), &
               pg, dpg_T, dpg_g, T, dT_T, dT_g, err)
          vals(1:9) = [0.02_dp, loggs(j), teffs(j), pg, dpg_T, dpg_g, T, dT_T, dT_g]
          call write_row('GTV_ALL', trim(tnames(i)), tids(i), j, 0, err, vals, 9)
       end do
    end do
    ! Check invalid Z (<0, -0, Inf) and invalid table ID
    do i = 1, 4
       select case (i)
       case (1); vals(1) = neg_zero
       case (2); vals(1) = -0.02_dp
       case (3); vals(1) = pos_inf
       case (4); vals(1) = neg_inf
       end select
       pg = 0; dpg_T = 0; dpg_g = 0; T = 0; dT_T = 0; dT_g = 0; err = 0
       call get_table_values(ATM_TABLE_TAU_100, vals(1), 4.0_dp, 5500.0_dp, &
            pg, dpg_T, dpg_g, T, dT_T, dT_g, err)
       vals(2:9) = [4.0_dp, 5500.0_dp, pg, dpg_T, dpg_g, T, dT_T, dT_g]
       call write_row('GTV_EDGE', 'tau_100', i, 0, 0, err, vals, 9)
    end do
    pg = 0; dpg_T = 0; dpg_g = 0; T = 0; dT_T = 0; dT_g = 0; err = 0
    call get_table_values(-999, 0.02_dp, 4.0_dp, 5500.0_dp, &
         pg, dpg_T, dpg_g, T, dT_T, dT_g, err)
    vals(1:6) = [pg, dpg_T, dpg_g, T, dT_T, dT_g]
    call write_row('GTV_BAD_ID', 'invalid', -999, 0, 0, err, vals, 6)

    ! get_table_alfa_beta + eval_table across all blend regions (including hot corners & lo-g blend_in_x)
    do i = 1, 9
       select case (i)
       case (1); teff_v = 5500.0_dp; g_v = 10.0_dp**4.0_dp ! pure_table
       case (2); teff_v = 2100.0_dp; g_v = 10.0_dp**3.0_dp ! blend_in_y cool
       case (3); teff_v = 48000.0_dp; g_v = 10.0_dp**3.0_dp ! blend_in_y hot
       case (4); teff_v = 5500.0_dp; g_v = 10.0_dp**(-0.2_dp) ! blend_in_x lo-g
       case (5); teff_v = 5500.0_dp; g_v = 10.0_dp**5.3_dp ! blend_in_x hi-g
       case (6); teff_v = 2100.0_dp; g_v = 10.0_dp**(-0.2_dp) ! blend_corner_out cool+lo-g
       case (7); teff_v = 2100.0_dp; g_v = 10.0_dp**5.3_dp ! blend_corner_out cool+hi-g
       case (8); teff_v = 48000.0_dp; g_v = 10.0_dp**(-0.2_dp) ! blend_corner_out hot+lo-g
       case (9); teff_v = 48000.0_dp; g_v = 10.0_dp**5.3_dp ! blend_corner_out hot+hi-g
       end select
       r_v = Rsun
       m_v = g_v * r_v * r_v / standard_cgrav
       l_v = 4.0_dp * pi * r_v * r_v * boltz_sigma * (teff_v**4)
       alfa = 0; beta = 0; err = 0
       call atm_get_table_alfa_beta(l_v, teff_v, r_v, m_v, standard_cgrav, &
            ATM_TABLE_PHOTOSPHERE, alfa, beta, err)
       vals(1:6) = [l_v, r_v, m_v, teff_v, alfa, beta]
       call write_row('ALFA_BETA', 'photosphere', i, 0, 0, err, vals, 6)

       do j = 1, 2
          skip = (j == 2)
          lnT = 0; dlnT_dL = 0; dlnT_dlnR = 0; dlnT_dlnM = 0; dlnT_dlnkap = 0
          lnP = 0; dlnP_dL = 0; dlnP_dlnR = 0; dlnP_dlnM = 0; dlnP_dlnkap = 0
          err = 0
          call atm_eval_table(l_v, r_v, m_v, standard_cgrav, ATM_TABLE_PHOTOSPHERE, &
               0.02_dp, skip, teff_v, &
               lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
               lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
          vals(1:14) = [l_v, r_v, m_v, teff_v, lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, &
                        dlnT_dlnkap, lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap]
          call write_row('EVAL_TBL', 'photosphere', i, j, 0, err, vals, 14)
       end do
    end do

    ! Non-photosphere tables & L<=0 error paths in eval_table / get_table_alfa_beta
    do i = 2, 7
       teff_v = 12000.0_dp
       if (i >= 6) then
          g_v = 10.0_dp**8.0_dp
       else
          g_v = 10.0_dp**4.0_dp
       end if
       r_v = 0.02_dp * Rsun
       if (i < 6) r_v = Rsun
       m_v = g_v * r_v * r_v / standard_cgrav
       l_v = 4.0_dp * pi * r_v * r_v * boltz_sigma * (teff_v**4)
       lnT = 0; dlnT_dL = 0; dlnT_dlnR = 0; dlnT_dlnM = 0; dlnT_dlnkap = 0
       lnP = 0; dlnP_dL = 0; dlnP_dlnR = 0; dlnP_dlnM = 0; dlnP_dlnkap = 0
       err = 0
       call atm_eval_table(l_v, r_v, m_v, standard_cgrav, tids(i), &
            0.02_dp, .false., teff_v, &
            lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
            lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
       vals(1:14) = [l_v, r_v, m_v, teff_v, lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, &
                     dlnT_dlnkap, lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap]
       call write_row('EVAL_TBL_ALL', trim(tnames(i)), tids(i), 0, 0, err, vals, 14)
    end do

    ! Non-positive L/R/M checks on get_table_alfa_beta & eval_table
    alfa = 0; beta = 0; err = 0
    call atm_get_table_alfa_beta(0.0_dp, 5772.0_dp, Rsun, Msun, standard_cgrav, &
         ATM_TABLE_PHOTOSPHERE, alfa, beta, err)
    vals(1:2) = [alfa, beta]
    call write_row('ALFA_ERR', 'nonpos_L', 1, 0, 0, err, vals, 2)

    err = 0; lnT = 0; lnP = 0
    call atm_eval_table(Lsun, -1.0_dp, Msun, standard_cgrav, ATM_TABLE_PHOTOSPHERE, &
         0.02_dp, .true., 5772.0_dp, &
         lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
         lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
    vals(1:2) = [lnT, lnP]
    call write_row('EVAL_TBL_ERR', 'nonpos_R', 1, 0, 0, err, vals, 2)
  end subroutine emit_table_atm_and_eval_table

  subroutine emit_t_tau_uniform_and_build()
    integer :: ids(4), ii, j, k, err, npts
    character(len=16) :: names(4)
    real(dp) :: teff, tau_surf, lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap
    real(dp) :: lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, kap_guess, kap_out, pextra, vals(20)
    real(dp), pointer :: atm_structure(:,:)
    logical :: skip

    ids = [ATM_T_TAU_EDDINGTON, ATM_T_TAU_SOLAR_HOPF, &
           ATM_T_TAU_KRISHNA_SWAMY, ATM_T_TAU_TRAMPEDACH_SOLAR]
    names = ['Eddington       ', 'solar_Hopf      ', &
             'Krishna_Swamy   ', 'Trampedach_solar']

    do ii = 1, 4
       call get_T_tau_base(ids(ii), tau_surf, err)
       do j = 1, 2
          skip = (j == 2)
          pextra = merge(1.0_dp, 1.25_dp, j == 1)
          call reset_callbacks()
          kap_guess = 0.35_dp; kap_out = 0.0_dp; err = 0
          lnT = 0; dlnT_dL = 0; dlnT_dlnR = 0; dlnT_dlnM = 0; dlnT_dlnkap = 0
          lnP = 0; dlnP_dL = 0; dlnP_dlnR = 0; dlnP_dlnM = 0; dlnP_dlnkap = 0
          teff = atm_Teff(1.2_dp*Lsun, 1.1_dp*Rsun)
          call atm_eval_T_tau_uniform( &
               tau_surf, 1.2_dp*Lsun, 1.1_dp*Rsun, Msun, standard_cgrav, &
               kap_guess, pextra, ids(ii), analytic_eos_proc, analytic_kap_proc, &
               1.0e-6_dp, merge(0, 50, j == 1), skip, &
               teff, kap_out, &
               lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
               lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
          vals(1:15) = [tau_surf, 1.2_dp*Lsun, 1.1_dp*Rsun, Msun, pextra, kap_out, &
                        teff, lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
                        lnP, dlnP_dL, dlnP_dlnR]
          call write_row('UNIF_EVAL_1', trim(names(ii)), ids(ii), j, 0, err, vals, 15)
          vals(1:2) = [dlnP_dlnM, dlnP_dlnkap]
          call write_row('UNIF_EVAL_2', trim(names(ii)), ids(ii), j, 0, err, vals, 2)

          if (err == 0) then
             nullify(atm_structure)
             npts = 0
             call reset_callbacks()
             ! Small dlogtau=0.02 forces npts > 100 and triggers realloc_double2 in build_solout
             call atm_build_T_tau_uniform( &
                  tau_surf, 1.2_dp*Lsun, 1.1_dp*Rsun, teff, Msun, standard_cgrav, &
                  kap_out, pextra, 1.0e-4_dp, ids(ii), &
                  analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, &
                  merge(0.1_dp, 0.02_dp, j == 1), npts, atm_structure, err)
             vals(1) = real(npts, dp)
             call write_row('UNIF_BUILD_HDR', trim(names(ii)), ids(ii), j, npts, err, vals, 1)
             if (err == 0 .and. associated(atm_structure)) then
                do k = 1, npts
                   if (k == 1 .or. k == 2 .or. k == 100 .or. k == 101 .or. k == npts .or. mod(k, 25) == 0) then
                      vals(1:19) = atm_structure(1:19, k)
                      call write_row('UNIF_BUILD_PT', trim(names(ii)), ids(ii), j, k, err, vals, 19)
                   end if
                end do
                deallocate(atm_structure)
             end if
          end if
       end do
    end do

    ! Controlled build_solout early stop (build_data returns ierr /= 0) + eos_lnP_floor stop
    nullify(atm_structure); npts = 0
    call reset_callbacks()
    eos_lnP_floor = 7.5_dp
    call atm_build_T_tau_uniform( &
         2.0_dp/3.0_dp, Lsun, Rsun, 5772.0_dp, Msun, standard_cgrav, &
         0.35_dp, 1.0_dp, 1.0e-4_dp, ATM_T_TAU_EDDINGTON, &
         analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, 0.1_dp, npts, atm_structure, err)
    vals(1) = real(npts, dp)
    call write_row('UNIF_BUILD_ERR', 'solout_stop', 1, npts, 0, err, vals, 1)
    if (associated(atm_structure)) deallocate(atm_structure)

    nullify(atm_structure); npts = 0
    call reset_callbacks()
    eos_fail_countdown = 1
    call atm_build_T_tau_uniform( &
         2.0_dp/3.0_dp, Lsun, Rsun, 5772.0_dp, Msun, standard_cgrav, &
         0.35_dp, 1.0_dp, 1.0e-4_dp, ATM_T_TAU_EDDINGTON, &
         analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, 0.1_dp, npts, atm_structure, err)
    vals(1) = real(npts, dp)
    call write_row('UNIF_BUILD_ERR', 'build_fcn_eos_fail', 2, npts, 0, err, vals, 1)
    if (associated(atm_structure)) deallocate(atm_structure)

    nullify(atm_structure); npts = 0
    call reset_callbacks()
    eos_fail_countdown = 7
    call atm_build_T_tau_uniform( &
         2.0_dp/3.0_dp, Lsun, Rsun, 5772.0_dp, Msun, standard_cgrav, &
         0.35_dp, 1.0_dp, 1.0e-4_dp, ATM_T_TAU_EDDINGTON, &
         analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, 0.1_dp, npts, atm_structure, err)
    vals(1) = real(npts, dp)
    call write_row('UNIF_BUILD_ERR', 'build_solout_eos_fail', 3, npts, 0, err, vals, 1)
    if (associated(atm_structure)) deallocate(atm_structure)

    ! tau_outer > tau_surf -> empty profile
    nullify(atm_structure); npts = 0
    call reset_callbacks()
    call atm_build_T_tau_uniform( &
         1.0e-4_dp, Lsun, Rsun, 5772.0_dp, Msun, standard_cgrav, &
         0.35_dp, 1.0_dp, 1.0e-3_dp, ATM_T_TAU_EDDINGTON, &
         analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, 0.1_dp, npts, atm_structure, err)
    vals(1) = real(npts, dp)
    call write_row('UNIF_BUILD_EMPTY', 'tau_gt_surf', 1, npts, 0, err, vals, 1)
    if (associated(atm_structure)) deallocate(atm_structure)

    ! Edge/error checks for eval_T_tau_uniform (L<=0, eos fail, kap fail, NaN lnP/tau, max_iters)
    do k = 1, 6
       call reset_callbacks()
       kap_guess = 0.35_dp; kap_out = 0.0_dp; err = 0
       l_loop: block
          real(dp) :: lv, rv, mv, tv
          lv = Lsun; rv = Rsun; mv = Msun; tv = 2.0_dp/3.0_dp
          select case (k)
          case (1); lv = 0.0_dp
          case (2); rv = -1.0_dp
          case (3); eos_fail_countdown = 1
          case (4); kap_fail_countdown = 1
          case (5); kap_guess = qnan
          case (6); tv = -1.0_dp
          end select
          teff = atm_Teff(max(1.0_dp, lv), max(1.0_dp, rv))
          lnT = 0; lnP = 0
          call atm_eval_T_tau_uniform( &
               tv, lv, rv, mv, standard_cgrav, kap_guess, 1.0_dp, &
               ATM_T_TAU_EDDINGTON, analytic_eos_proc, analytic_kap_proc, &
               1.0e-6_dp, 20, .true., teff, kap_out, &
               lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
               lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
          vals(1:2) = [lnT, lnP]
          call write_row('UNIF_EVAL_ERR', 'err_case', k, 0, 0, err, vals, 2)
       end block l_loop
    end do
  end subroutine emit_t_tau_uniform_and_build

  subroutine emit_t_tau_varying_and_build()
    integer :: ids(4), ii, j, k, err, npts
    character(len=16) :: names(4)
    real(dp) :: teff, tau_surf, lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap
    real(dp) :: lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, vals(20)
    real(dp), pointer :: atm_structure(:,:)
    logical :: skip

    ids = [ATM_T_TAU_EDDINGTON, ATM_T_TAU_SOLAR_HOPF, &
           ATM_T_TAU_KRISHNA_SWAMY, ATM_T_TAU_TRAMPEDACH_SOLAR]
    names = ['Eddington       ', 'solar_Hopf      ', &
             'Krishna_Swamy   ', 'Trampedach_solar']

    do ii = 1, 4
       call get_T_tau_base(ids(ii), tau_surf, err)
       do j = 1, 2
          skip = (j == 2)
          call reset_callbacks()
          err = 0
          lnT = 0; dlnT_dL = 0; dlnT_dlnR = 0; dlnT_dlnM = 0; dlnT_dlnkap = 0
          lnP = 0; dlnP_dL = 0; dlnP_dlnR = 0; dlnP_dlnM = 0; dlnP_dlnkap = 0
          teff = atm_Teff(1.2_dp*Lsun, 1.1_dp*Rsun)
          call atm_eval_T_tau_varying( &
               tau_surf, 1.2_dp*Lsun, 1.1_dp*Rsun, Msun, standard_cgrav, &
               ids(ii), analytic_eos_proc, analytic_kap_proc, &
               1.0e-5_dp, 500, skip, teff, &
               lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
               lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
          vals(1:15) = [tau_surf, 1.2_dp*Lsun, 1.1_dp*Rsun, Msun, teff, &
                        lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
                        lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap]
          call write_row('VAR_EVAL', trim(names(ii)), ids(ii), j, 0, err, vals, 15)

          if (err == 0) then
             nullify(atm_structure); npts = 0
             call reset_callbacks()
             call atm_build_T_tau_varying( &
                  tau_surf, 1.2_dp*Lsun, 1.1_dp*Rsun, teff, Msun, standard_cgrav, &
                  lnP, 1.0e-4_dp, ids(ii), &
                  analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, &
                  merge(0.1_dp, 0.02_dp, j == 1), npts, atm_structure, err)
             vals(1) = real(npts, dp)
             call write_row('VAR_BUILD_HDR', trim(names(ii)), ids(ii), j, npts, err, vals, 1)
             if (err == 0 .and. associated(atm_structure)) then
                do k = 1, npts
                   if (k == 1 .or. k == 2 .or. k == 100 .or. k == 101 .or. k == npts .or. mod(k, 25) == 0) then
                      vals(1:19) = atm_structure(1:19, k)
                      call write_row('VAR_BUILD_PT', trim(names(ii)), ids(ii), j, k, err, vals, 19)
                   end if
                end do
                deallocate(atm_structure)
             end if
          end if
       end do
    end do

    ! MAX_TRIES retry sequence (try 2, try 3, all-fail) + error checks
    do k = 1, 6
       call reset_callbacks()
       block
         real(dp) :: lv, rv, mv, ts
         integer :: msteps
         lv = Lsun; rv = Rsun; mv = Msun; ts = 2.0_dp/3.0_dp; msteps = 500
         select case (k)
         case (1); eos_lnP_floor = 3.0_dp
         case (2); eos_lnP_floor = 3.6_dp
         case (3); eos_lnP_floor = 6.5_dp
         case (4); lv = -1.0_dp
         case (5); kap_fail_countdown = 1
         case (6); msteps = 1
         end select
         err = 0; lnT = 0; lnP = 0
         teff = atm_Teff(max(1.0_dp, lv), rv)
         call atm_eval_T_tau_varying( &
              ts, lv, rv, mv, standard_cgrav, &
              ATM_T_TAU_EDDINGTON, analytic_eos_proc, analytic_kap_proc, &
              1.0e-5_dp, msteps, .true., teff, &
              lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, &
              lnP, dlnP_dL, dlnP_dlnR, dlnP_dlnM, dlnP_dlnkap, err)
         vals(1:2) = [lnT, lnP]
         call write_row('VAR_EVAL_RETRY', 'retry_err', k, 0, 0, err, vals, 2)
       end block
    end do

    ! build_T_tau_varying error paths: solout early stop, L<=0, tau_outer > tau_surf
    nullify(atm_structure); npts = 0
    call reset_callbacks()
    eos_lnP_floor = 7.5_dp
    call atm_build_T_tau_varying( &
         2.0_dp/3.0_dp, Lsun, Rsun, 5772.0_dp, Msun, standard_cgrav, &
         9.469_dp, 1.0e-4_dp, ATM_T_TAU_EDDINGTON, &
         analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, 0.1_dp, npts, atm_structure, err)
    vals(1) = real(npts, dp)
    call write_row('VAR_BUILD_ERR', 'solout_stop', 1, npts, 0, err, vals, 1)
    if (associated(atm_structure)) deallocate(atm_structure)

    nullify(atm_structure); npts = 0
    call reset_callbacks()
    call atm_build_T_tau_varying( &
         1.0e-4_dp, Lsun, Rsun, 5772.0_dp, Msun, standard_cgrav, &
         9.469_dp, 1.0e-3_dp, ATM_T_TAU_EDDINGTON, &
         analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, 0.1_dp, npts, atm_structure, err)
    vals(1) = real(npts, dp)
    call write_row('VAR_BUILD_EMPTY', 'tau_gt_surf', 1, npts, 0, err, vals, 1)
    if (associated(atm_structure)) deallocate(atm_structure)

    nullify(atm_structure); npts = 0
    call reset_callbacks()
    call atm_build_T_tau_varying( &
         2.0_dp/3.0_dp, 0.0_dp, Rsun, 5772.0_dp, Msun, standard_cgrav, &
         9.469_dp, 1.0e-4_dp, ATM_T_TAU_EDDINGTON, &
         analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, 0.1_dp, npts, atm_structure, err)
    vals(1) = real(npts, dp)
    call write_row('VAR_BUILD_ERR', 'nonpos_L', 2, npts, 0, err, vals, 1)
    if (associated(atm_structure)) deallocate(atm_structure)
    nullify(atm_structure); npts = 0
    call reset_callbacks()
    kap_fail_countdown = 7
    call atm_build_T_tau_varying( &
         2.0_dp/3.0_dp, Lsun, Rsun, 5772.0_dp, Msun, standard_cgrav, &
         9.469_dp, 1.0e-4_dp, ATM_T_TAU_EDDINGTON, &
         analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, 0.1_dp, npts, atm_structure, err)
    vals(1) = real(npts, dp)
    call write_row('VAR_BUILD_ERR', 'solout_data_fail', 3, npts, 0, err, vals, 1)
    if (associated(atm_structure)) deallocate(atm_structure)

    nullify(atm_structure); npts = 0
    call reset_callbacks()
    kap_fail_countdown = 1
    call atm_build_T_tau_varying( &
         2.0_dp/3.0_dp, Lsun, Rsun, 5772.0_dp, Msun, standard_cgrav, &
         9.469_dp, 1.0e-4_dp, ATM_T_TAU_EDDINGTON, &
         analytic_eos_proc, analytic_kap_proc, 1.0e-5_dp, 0.1_dp, npts, atm_structure, err)
    vals(1) = real(npts, dp)
    call write_row('VAR_BUILD_ERR', 'build_fcn_kap_fail', 4, npts, 0, err, vals, 1)
    if (associated(atm_structure)) deallocate(atm_structure)
  end subroutine emit_t_tau_varying_and_build

  subroutine emit_irradiated()
    integer :: k, err, miters
    real(dp) :: lv, rv, mv, teq, p0, kap_guess, kap_out, kap_v, gam
    real(dp) :: teff, tau, lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap
    real(dp) :: vals(16)
    logical :: skip

    do k = 1, 7
       call reset_callbacks()
       lv = 1.0e-4_dp * Lsun
       rv = 0.1_dp * Rsun
       mv = 1.0e-3_dp * Msun
       teq = 1500.0_dp; p0 = 2.0e5_dp; kap_guess = 0.02_dp; kap_out = 0.0_dp
       kap_v = 1.0e-3_dp; gam = 0.5_dp
       miters = 100; skip = .false.
       select case (k)
       case (1) ! baseline
       case (2); teq = 0.0_dp; skip = .true.
       case (3); gam = 0.0_dp
       case (4); lv = 0.0_dp ! L<=0 error
       case (5); kap_fail_countdown = 1 ! kap_proc failure
       case (6); kap_slow_mode = .true.; miters = 1 ! max_iters exceeded
       case (7); teq = qnan; miters = 10 ! NaN input bounded
       end select

       teff = atm_Teff(max(1.0_dp, lv), rv)
       tau = 0; lnT = 0; dlnT_dL = 0; dlnT_dlnR = 0; dlnT_dlnM = 0; dlnT_dlnkap = 0; err = 0
       call atm_eval_irradiated( &
            lv, rv, mv, standard_cgrav, teq, p0, kap_guess, kap_v, gam, &
            analytic_eos_proc, analytic_kap_proc, 1.0e-7_dp, miters, skip, &
            teff, kap_out, tau, &
            lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap, err)
       vals(1:15) = [lv, rv, mv, teq, p0, kap_v, gam, kap_out, tau, teff, &
                     lnT, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap]
       call write_row('IRRAD', 'irr_case', k, 0, 0, err, vals, 15)
    end do
  end subroutine emit_irradiated

  subroutine write_synth_tbl(fpath, logZ_val, ib, with_T, scale)
    character(len=*), intent(in) :: fpath
    real(dp), intent(in) :: logZ_val, scale
    integer, intent(in) :: ib(4)
    logical, intent(in) :: with_T
    integer, parameter :: u = 55
    integer :: iT, ig
    real(dp) :: ts(4), gs(4), row(5)

    ts = [3000.0_dp, 4000.0_dp, 5000.0_dp, 6000.0_dp]
    gs = [1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp]

    open(unit=u, file=trim(fpath), status='replace', action='write')
    write(u, '(a)') '#Table Version   5'
    write(u, '("#[Z/Z_SOLAR]=",f5.2," [A/Fe]= 0.0 GN93     | VALID RANGE:",4i4)') &
         logZ_val, ib(1), ib(2), ib(3), ib(4)
    write(u, '("#Teff(K)| Pgas@",4("  log g =",f5.2," "))') gs
    do iT = 1, 4
       row(1) = ts(iT)
       do ig = 1, 4
          row(ig+1) = scale * (1.0e4_dp + 1.0e3_dp * ig + 100.0_dp * iT)
       end do
       write(u, '(5e15.7)') row
    end do
    if (with_T) then
       write(u, '("#Teff(K)|    T@",4("  log g =",f5.2," "))') gs
       do iT = 1, 4
          row(1) = ts(iT)
          do ig = 1, 4
             row(ig+1) = ts(iT) * (1.0_dp + 0.05_dp * ig)
          end do
          write(u, '(5e15.7)') row
       end do
    end if
    close(u)
  end subroutine write_synth_tbl

  subroutine write_synth_summary(fpath, nZ, f1, z1, ib1, f2, z2, ib2)
    character(len=*), intent(in) :: fpath, f1, f2
    integer, intent(in) :: nZ, ib1(4), ib2(4)
    real(dp), intent(in) :: z1, z2
    integer, parameter :: u = 56
    open(unit=u, file=trim(fpath), status='replace', action='write')
    write(u, '(a)') 'synthetic atm summary; Dimensions - nZ, nT, ng'
    write(u, '(i2,a)') nZ, ' 4 4'
    write(u, '(a)') 'nZ x 3 lines - Filename, version number, and header line'
    write(u, '(a)') trim(f1)
    write(u, '(a)') '#Table Version   5'
    write(u, '("#[Z/Z_SOLAR]=",f5.2," [A/Fe]= 0.0 GN93     | VALID RANGE:",4i4)') z1, ib1
    if (nZ >= 2) then
       write(u, '(a)') trim(f2)
       write(u, '(a)') '#Table Version   5'
       write(u, '("#[Z/Z_SOLAR]=",f5.2," [A/Fe]= 0.0 GN93     | VALID RANGE:",4i4)') z2, ib2
    end if
    write(u, '(a)') 'Teff_array(1:nT)'
    write(u, '(a)') '   3000   4000   5000   6000'
    write(u, '(a)') 'logg_array(1:ng)'
    write(u, '(a)') '   1.00   2.00   3.00   4.00'
    close(u)
  end subroutine write_synth_summary

  subroutine emit_synth_table_loader()
    character(len=512) :: adir
    integer :: err, k
    real(dp) :: pg, dpg_T, dpg_g, T, dT_T, dT_g, vals(12)

    adir = trim(synth_root)//'/atm_data'
    call write_synth_tbl(trim(adir)//'/s_photo_m20.tbl', -2.0_dp, [2,3,4,4], .false., 1.0_dp)
    call write_synth_tbl(trim(adir)//'/s_photo_p00.tbl',  0.0_dp, [3,4,4,4], .false., 1.2_dp)
    call write_synth_tbl(trim(adir)//'/s_tau100.tbl',     0.0_dp, [4,4,4,4], .true.,  2.0_dp)
    call write_synth_tbl(trim(adir)//'/s_tau10.tbl',      0.0_dp, [4,4,4,4], .true.,  1.5_dp)
    call write_synth_tbl(trim(adir)//'/s_tau1.tbl',       0.0_dp, [4,4,4,4], .true.,  1.1_dp)
    call write_synth_tbl(trim(adir)//'/s_tau1m1.tbl',     0.0_dp, [4,4,4,4], .true.,  0.8_dp)
    call write_synth_tbl(trim(adir)//'/s_wd25.tbl',       0.0_dp, [4,4,4,4], .true.,  5.0_dp)
    call write_synth_tbl(trim(adir)//'/s_dbwd25.tbl',     0.0_dp, [4,4,4,4], .true.,  6.0_dp)

    call write_synth_summary(trim(adir)//'/table_summary.txt', 2, &
         's_photo_m20.tbl', -2.0_dp, [2,3,4,4], 's_photo_p00.tbl', 0.0_dp, [3,4,4,4])
    call write_synth_summary(trim(adir)//'/table100_summary.txt', 1, &
         's_tau100.tbl', 0.0_dp, [4,4,4,4], '', 0.0_dp, [4,4,4,4])
    call write_synth_summary(trim(adir)//'/table10_summary.txt', 1, &
         's_tau10.tbl', 0.0_dp, [4,4,4,4], '', 0.0_dp, [4,4,4,4])
    call write_synth_summary(trim(adir)//'/table1_summary.txt', 1, &
         's_tau1.tbl', 0.0_dp, [4,4,4,4], '', 0.0_dp, [4,4,4,4])
    call write_synth_summary(trim(adir)//'/table1m1_summary.txt', 1, &
         's_tau1m1.tbl', 0.0_dp, [4,4,4,4], '', 0.0_dp, [4,4,4,4])
    call write_synth_summary(trim(adir)//'/table_wd_25_summary.txt', 1, &
         's_wd25.tbl', 0.0_dp, [4,4,4,4], '', 0.0_dp, [4,4,4,4])
    call write_synth_summary(trim(adir)//'/table_db_wd_25_summary.txt', 1, &
         's_dbwd25.tbl', 0.0_dp, [4,4,4,4], '', 0.0_dp, [4,4,4,4])

    saved_data_dir = mesa_data_dir
    call table_atm_shutdown()
    mesa_data_dir = trim(synth_root)
    call table_atm_init(.false., err)
    vals(1:4) = [real(ai_two_thirds% nZ, dp), ai_two_thirds% Teff_bound(1), &
                 ai_two_thirds% Teff_bound(2), ai_two_thirds% logZ(1)]
    call write_row('SYNTH_SUM', 'photo', err, ai_two_thirds% nT, ai_two_thirds% ng, err, vals, 4)

    pg = 0; dpg_T = 0; dpg_g = 0; T = 0; dT_T = 0; dT_g = 0
    call get_table_values(ATM_TABLE_PHOTOSPHERE, 0.002_dp, 2.5_dp, 4500.0_dp, &
         pg, dpg_T, dpg_g, T, dT_T, dT_g, err)
    vals(1:6) = [pg, dpg_T, dpg_g, T, dT_T, dT_g]
    call write_row('SYNTH_GTV', 'photo', 1, 0, 0, err, vals, 6)

    do k = 1, 4
       vals(k) = ai_two_thirds% Pgas_interp(k, 2, 2, 1)
       vals(4+k) = ai_two_thirds% Pgas_interp(k, 2, 2, 2)
    end do
    call write_row('SYNTH_SPL', 'photo', 1, 2, 2, err, vals, 8)

    pg = 0; dpg_T = 0; dpg_g = 0; T = 0; dT_T = 0; dT_g = 0
    call get_table_values(ATM_TABLE_TAU_100, 0.02_dp, 2.5_dp, 4500.0_dp, &
         pg, dpg_T, dpg_g, T, dT_T, dT_g, err)
    vals(1:6) = [pg, dpg_T, dpg_g, T, dT_T, dT_g]
    call write_row('SYNTH_GTV', 'tau_100', 1, 0, 0, err, vals, 6)

    do k = 1, 4
       vals(k) = ai_100% Pgas_interp(k, 2, 2, 1)
       vals(4+k) = ai_100% T_interp(k, 2, 2, 1)
    end do
    call write_row('SYNTH_SPL', 'tau_100', 1, 2, 2, err, vals, 8)

    call table_atm_shutdown()
    mesa_data_dir = saved_data_dir
    call table_atm_init(.false., err)
  end subroutine emit_synth_table_loader

end program gen_atm_r2_oracles
