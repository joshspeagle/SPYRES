! SPDX-License-Identifier: GPL-3.0-or-later
! Generate MESA 26.4.1 Round-2 Z16.16 IEEE-754 hex oracle vectors across all 13
! applicable routines of `neu` (#1560):
!   - mod_neu::ifermi12
!   - mod_neu::zfermim12
!   - mod_neu::set_inputs
!   - mod_neu::pair_neu
!   - mod_neu::plas_neu
!   - mod_neu::phot_neu
!   - mod_neu::brem_neu_weak_degen
!   - mod_neu::brem_neu_liquid_metal
!   - mod_neu::brem_neu
!   - mod_neu::reco_neu
!   - mod_neu::neutrinos & mod_neu::neutrinos::store
!   - neu_lib::neu_get

program gen_neu_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64
   use const_def, only: dp, one_third, two_thirds, arg_not_provided
   use const_lib, only: const_init
   use math_lib, only: math_init, exp10, log10, pow
   use neu_def, only: num_neu_types, num_neu_rvs, Tmin_neu, log10Tmin_neu
   use neu_lib, only: neu_get
   use mod_neu, only: inputs, t8s, ifermi12, zfermim12, set_inputs, &
      pair_neu, plas_neu, phot_neu, brem_neu_weak_degen, brem_neu_liquid_metal, &
      brem_neu, reco_neu, neutrinos
   implicit none

   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver
   integer :: ierr, u, row_count
   real(dp) :: pzero, nzero, psub, nsub, ptiny, ntiny, phuge, nhuge, pinf, ninf, pqnan, nqnan
   real(dp) :: tfermi_mid, u_mid, rho_mid
   logical :: all_on(num_neu_types), all_off(num_neu_types), stellar_flags(num_neu_types)
   logical :: ch_flags(num_neu_types)

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_neu_r2_oracles.tsv'
   end if

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call read_ver(mesa_dir, mesa_ver)

   pzero = 0.0_dp
   nzero = transfer(int(Z'8000000000000000', int64), 0.0_dp)
   psub  = transfer(int(Z'0000000000000001', int64), 0.0_dp)
   nsub  = transfer(int(Z'8000000000000001', int64), 0.0_dp)
   ptiny = tiny(1.0_dp)
   ntiny = -tiny(1.0_dp)
   phuge = huge(1.0_dp)
   nhuge = -huge(1.0_dp)
   pinf  = transfer(int(Z'7FF0000000000000', int64), 0.0_dp)
   ninf  = transfer(int(Z'FFF0000000000000', int64), 0.0_dp)
   pqnan = transfer(int(Z'7FF8000000000000', int64), 0.0_dp)
   nqnan = transfer(int(Z'FFF8000000000000', int64), 0.0_dp)

   all_on = .true.
   all_off = .false.
   stellar_flags = [.true., .true., .true., .true., .false.]
   row_count = 0

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output file'

   write(u, '(A)') '# SPYRES MESA 26.4.1 neu Round-2 comprehensive grid oracle vectors (#1560)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: CRMATH'
   write(u, '(A)') '# format: Z16.16 IEEE-754 binary64 hex (tab-separated by kind)'

   ! =========================================================================
   ! 1. ifermi12 (f < 4, f >= 4, boundary, subnormals, tiny, huge, Inf, NaN)
   ! =========================================================================
   call emit_ifermi12('ninf', ninf)
   call emit_ifermi12('nhuge', nhuge)
   call emit_ifermi12('neg_1d100', -1.0d100)
   call emit_ifermi12('neg_1', -1.0_dp)
   call emit_ifermi12('ntiny', ntiny)
   call emit_ifermi12('nsub', nsub)
   call emit_ifermi12('nzero', nzero)
   call emit_ifermi12('pzero', pzero)
   call emit_ifermi12('psub', psub)
   call emit_ifermi12('psub_1d_m315', 1.0d-315)
   call emit_ifermi12('ptiny', ptiny)
   call emit_ifermi12('tiny_1d_m200', 1.0d-200)
   call emit_ifermi12('tiny_1d_m50', 1.0d-50)
   call emit_ifermi12('small_1d_m12', 1.0d-12)
   call emit_ifermi12('small_1d_m5', 1.0d-5)
   call emit_ifermi12('small_0p01', 0.01_dp)
   call emit_ifermi12('mid_0p25', 0.25_dp)
   call emit_ifermi12('mid_1p0', 1.0_dp)
   call emit_ifermi12('mid_2p5', 2.5_dp)
   call emit_ifermi12('near_4_lo', nearest(4.0_dp, -1.0_dp))
   call emit_ifermi12('exact_4', 4.0_dp)
   call emit_ifermi12('near_4_hi', nearest(4.0_dp, 1.0_dp))
   call emit_ifermi12('hi_4p5', 4.5_dp)
   call emit_ifermi12('hi_10', 10.0_dp)
   call emit_ifermi12('hi_25', 25.0_dp)
   call emit_ifermi12('hi_100', 100.0_dp)
   call emit_ifermi12('hi_1d4', 1.0d4)
   call emit_ifermi12('hi_1d8', 1.0d8)
   call emit_ifermi12('hi_1d20', 1.0d20)
   call emit_ifermi12('hi_1d100', 1.0d100)
   call emit_ifermi12('hi_1d300', 1.0d300)
   call emit_ifermi12('phuge', phuge)
   call emit_ifermi12('pinf', pinf)
   call emit_ifermi12('pqnan', pqnan)
   call emit_ifermi12('nqnan', nqnan)

   ! =========================================================================
   ! 2. zfermim12 (x < 2, x >= 2, boundary, subnormals, tiny, huge, Inf, NaN)
   ! =========================================================================
   call emit_zfermim12('ninf', ninf)
   call emit_zfermim12('nhuge', nhuge)
   call emit_zfermim12('neg_1d10', -1.0d10)
   call emit_zfermim12('neg_800', -800.0_dp)
   call emit_zfermim12('neg_709', -709.0_dp)
   call emit_zfermim12('neg_100', -100.0_dp)
   call emit_zfermim12('neg_20', -20.0_dp)
   call emit_zfermim12('neg_8', -8.0_dp)
   call emit_zfermim12('neg_2', -2.0_dp)
   call emit_zfermim12('neg_0p5', -0.5_dp)
   call emit_zfermim12('neg_1d_m12', -1.0d-12)
   call emit_zfermim12('ntiny', ntiny)
   call emit_zfermim12('nsub', nsub)
   call emit_zfermim12('nzero', nzero)
   call emit_zfermim12('pzero', pzero)
   call emit_zfermim12('psub', psub)
   call emit_zfermim12('ptiny', ptiny)
   call emit_zfermim12('pos_1d_m12', 1.0d-12)
   call emit_zfermim12('pos_0p5', 0.5_dp)
   call emit_zfermim12('pos_1p5', 1.5_dp)
   call emit_zfermim12('near_2_lo', nearest(2.0_dp, -1.0_dp))
   call emit_zfermim12('exact_2', 2.0_dp)
   call emit_zfermim12('near_2_hi', nearest(2.0_dp, 1.0_dp))
   call emit_zfermim12('hi_3', 3.0_dp)
   call emit_zfermim12('hi_10', 10.0_dp)
   call emit_zfermim12('hi_12', 12.0_dp)
   call emit_zfermim12('hi_50', 50.0_dp)
   call emit_zfermim12('hi_1d4', 1.0d4)
   call emit_zfermim12('hi_1d10', 1.0d10)
   call emit_zfermim12('hi_1d100', 1.0d100)
   call emit_zfermim12('hi_1d154', 1.0d154)
   call emit_zfermim12('hi_1d200', 1.0d200)
   call emit_zfermim12('phuge', phuge)
   call emit_zfermim12('pinf', pinf)
   call emit_zfermim12('pqnan', pqnan)
   call emit_zfermim12('nqnan', nqnan)

   ! =========================================================================
   ! 3. set_inputs (regimes + edge values across all 41 fields)
   ! =========================================================================
   call emit_set_inputs_case('h_1e7_1e2', 1.0d7, 7.0_dp, 1.0d2, 2.0_dp, 1.0_dp, 1.0_dp)
   call emit_set_inputs_case('he_1e8_1e5', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 4.0_dp, 2.0_dp)
   call emit_set_inputs_case('co_5e8_1e8', 5.0d8, log10(5.0d8), 1.0d8, 8.0_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('fe_1e10_1e9', 1.0d10, 10.0_dp, 1.0d9, 9.0_dp, 56.0_dp, 26.0_dp)
   call emit_set_inputs_case('hot_dense_1e12_1e15', 1.0d12, 12.0_dp, 1.0d15, 15.0_dp, 54.1_dp, 23.5_dp)
   call emit_set_inputs_case('max_log20', 1.0d20, 20.0_dp, 1.0d20, 20.0_dp, 100.0_dp, 40.0_dp)
   call emit_set_inputs_case('dilute_1e_m20', 1.0d7, 7.0_dp, 1.0d-20, -20.0_dp, 1.3_dp, 1.1_dp)
   call emit_set_inputs_case('tiny_az', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 1.0d-10, 1.0d-12)
   call emit_set_inputs_case('temp_psub', psub, -323.306_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('temp_ptiny', ptiny, -307.65_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('temp_phuge', phuge, 308.25_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('temp_pzero', pzero, ninf, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('temp_nzero', nzero, ninf, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('temp_pinf', pinf, pinf, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('temp_ninf', ninf, ninf, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('temp_pqnan', pqnan, pqnan, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('den_psub', 1.0d8, 8.0_dp, psub, -323.306_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('den_ptiny', 1.0d8, 8.0_dp, ptiny, -307.65_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('den_phuge', 1.0d8, 8.0_dp, phuge, 308.25_dp, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('den_pzero', 1.0d8, 8.0_dp, pzero, ninf, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('den_nzero', 1.0d8, 8.0_dp, nzero, ninf, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('den_pinf', 1.0d8, 8.0_dp, pinf, pinf, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('den_pqnan', 1.0d8, 8.0_dp, pqnan, pqnan, 12.0_dp, 6.0_dp)
   call emit_set_inputs_case('abar_pzero', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, pzero, 6.0_dp)
   call emit_set_inputs_case('abar_phuge', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, phuge, 6.0_dp)
   call emit_set_inputs_case('abar_pqnan', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, pqnan, 6.0_dp)
   call emit_set_inputs_case('zbar_pzero', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, pzero)
   call emit_set_inputs_case('zbar_phuge', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, phuge)
   call emit_set_inputs_case('zbar_pqnan', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, pqnan)

   ! =========================================================================
   ! 4. All 7 individual channel routines over physical regimes + boundaries + edges
   ! =========================================================================
   ! Physical grid + boundaries
   call emit_all_channel_routines('below_tmin_5e6', 5.0d6, log10(5.0d6), 1.0d4, 4.0_dp, 4.0_dp, 2.0_dp)
   call emit_all_channel_routines('at_tmin_1e7', 1.0d7, 7.0_dp, 1.0d4, 4.0_dp, 4.0_dp, 2.0_dp)
   call emit_all_channel_routines('phot_band1_1p5e7', 1.5d7, log10(1.5d7), 1.0d2, 2.0_dp, 1.3_dp, 1.1_dp)
   call emit_all_channel_routines('phot_band1_7p5e7', 7.5d7, log10(7.5d7), 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('phot_band1_near_1e8', nearest(1.0d8, -1.0_dp), log10(nearest(1.0d8, -1.0_dp)), 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('phot_band2_exact_1e8', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('phot_band2_5e8', 5.0d8, log10(5.0d8), 1.0d6, 6.0_dp, 16.0_dp, 8.0_dp)
   call emit_all_channel_routines('phot_band2_near_1e9', nearest(1.0d9, -1.0_dp), log10(nearest(1.0d9, -1.0_dp)), 1.0d6, 6.0_dp, 16.0_dp, 8.0_dp)
   call emit_all_channel_routines('phot_band3_exact_1e9', 1.0d9, 9.0_dp, 1.0d6, 6.0_dp, 16.0_dp, 8.0_dp)
   call emit_all_channel_routines('phot_sphot_zero_degen', 1.5d7, log10(1.5d7), 1.0d10, 10.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('phot_sphot_neg_or_zero', 1.1d7, log10(1.1d7), 1.0d8, 8.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('plas_fxy_xden_neg', exp10(7.5_dp), 7.5_dp, 10.0_dp, 1.0_dp, 4.0_dp, 2.0_dp)
   call emit_all_channel_routines('plas_fxy_xnum_gt_0p7', exp10(7.5_dp), 7.5_dp, 1.0d10, 10.0_dp, 4.0_dp, 2.0_dp)
   call emit_all_channel_routines('plas_fxy_xnum_lt_m0p7', 1.0d10, 10.0_dp, 1.0d8, 8.0_dp, 4.0_dp, 2.0_dp)
   call emit_all_channel_routines('plas_fxy_c_neg', exp10(7.5_dp), 7.5_dp, 1.0d4, 4.0_dp, 4.0_dp, 2.0_dp)
   call emit_all_channel_routines('plas_fxy_c_zero', exp10(9.5_dp), 9.5_dp, exp10(9.5_dp), 9.5_dp, 4.0_dp, 2.0_dp)
   call emit_all_channel_routines('pair_t9_near_10_lo', nearest(1.0d10, -1.0_dp), log10(nearest(1.0d10, -1.0_dp)), 1.0d6, 6.0_dp, 16.0_dp, 8.0_dp)
   call emit_all_channel_routines('pair_t9_exact_10', 1.0d10, 10.0_dp, 1.0d6, 6.0_dp, 16.0_dp, 8.0_dp)
   call emit_all_channel_routines('pair_t9_near_10_hi', nearest(1.0d10, 1.0_dp), log10(nearest(1.0d10, 1.0_dp)), 1.0d6, 6.0_dp, 16.0_dp, 8.0_dp)
   call emit_all_channel_routines('pair_hot_1e12', 1.0d12, 12.0_dp, 1.0d8, 8.0_dp, 56.0_dp, 26.0_dp)
   call emit_all_channel_routines('pair_max_log20', 1.0d20, 20.0_dp, 1.0d20, 20.0_dp, 56.0_dp, 26.0_dp)

   ! Brem regimes including exact boundaries around T_fermi
   rho_mid = 1.0d8
   u_mid = pow((rho_mid * 1.0d-6) * (6.0_dp / 12.0_dp), two_thirds)
   tfermi_mid = 5.9302d9 * (sqrt(u_mid) - 1.0_dp)
   call emit_all_channel_routines('brem_tf_neg', 1.0d8, 8.0_dp, 1.0d3, 3.0_dp, 4.0_dp, 2.0_dp)
   call emit_all_channel_routines('brem_tf_zero', 1.0d8, 8.0_dp, 2.0d6, log10(2.0d6), 4.0_dp, 2.0_dp)
   call emit_all_channel_routines('brem_liq_0p02tf', 0.02_dp * tfermi_mid, log10(0.02_dp * tfermi_mid), rho_mid, 8.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('brem_edge_0p05tf', 0.05_dp * tfermi_mid, log10(0.05_dp * tfermi_mid), rho_mid, 8.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('brem_blend_0p06tf', 0.06_dp * tfermi_mid, log10(0.06_dp * tfermi_mid), rho_mid, 8.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('brem_blend_0p175tf', 0.175_dp * tfermi_mid, log10(0.175_dp * tfermi_mid), rho_mid, 8.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('brem_blend_0p29tf', 0.29_dp * tfermi_mid, log10(0.29_dp * tfermi_mid), rho_mid, 8.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('brem_edge_0p30tf', 0.30_dp * tfermi_mid, log10(0.30_dp * tfermi_mid), rho_mid, 8.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('brem_weak_0p45tf', 0.45_dp * tfermi_mid, log10(0.45_dp * tfermi_mid), rho_mid, 8.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('brem_crust_fe', 5.0d8, log10(5.0d8), 1.0d11, 11.0_dp, 62.0_dp, 26.0_dp)

   ! Reco regimes across nu windows & high zbar
   call emit_all_channel_routines('reco_nu_lt_m20', 1.0d10, 10.0_dp, 1.0d-8, -8.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('reco_nu_neg_fe', 1.0d8, 8.0_dp, 1.0d3, 3.0_dp, 56.0_dp, 26.0_dp)
   call emit_all_channel_routines('reco_nu_near0_neg', 1.0d8, 8.0_dp, 3.0d4, log10(3.0d4), 56.0_dp, 26.0_dp)
   call emit_all_channel_routines('reco_nu_pos_fe', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 56.0_dp, 26.0_dp)
   call emit_all_channel_routines('reco_nu_hi_pos', 1.0d8, 8.0_dp, 2.0d6, log10(2.0d6), 56.0_dp, 26.0_dp)
   call emit_all_channel_routines('reco_nu_gt_10', 2.0d7, log10(2.0d7), 1.0d7, 7.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('reco_zeta_overflow', 1.0d7, 7.0_dp, 1.0d3, 3.0_dp, 600.0_dp, 300.0_dp)
   call emit_all_channel_routines('reco_zbar13_overflow', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 2.0d25, 1.0d25)

   ! Edge values across all 7 channel routines: 0, -0, subnormal, +/-tiny, +/-huge, +/-Inf, NaN
   call emit_all_channel_routines('edge_T_pzero', pzero, ninf, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_T_nzero', nzero, ninf, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_T_psub', psub, -323.306_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_T_ptiny', ptiny, -307.65_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_T_ntiny', ntiny, pqnan, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_T_phuge', phuge, 308.25_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_T_nhuge', nhuge, pqnan, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_T_pinf', pinf, pinf, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_T_ninf', ninf, ninf, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_T_pqnan_logfin', pqnan, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_T_fin_lognan', 1.0d8, pqnan, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_Rho_pzero', 1.0d8, 8.0_dp, pzero, ninf, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_Rho_nzero', 1.0d8, 8.0_dp, nzero, ninf, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_Rho_psub', 1.0d8, 8.0_dp, psub, -323.306_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_Rho_ptiny', 1.0d8, 8.0_dp, ptiny, -307.65_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_Rho_ntiny', 1.0d8, 8.0_dp, ntiny, pqnan, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_Rho_phuge', 1.0d8, 8.0_dp, phuge, 308.25_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_Rho_pinf', 1.0d8, 8.0_dp, pinf, pinf, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_Rho_ninf', 1.0d8, 8.0_dp, ninf, ninf, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_Rho_pqnan_logfin', 1.0d8, 8.0_dp, pqnan, 5.0_dp, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_Rho_fin_lognan', 1.0d8, 8.0_dp, 1.0d5, pqnan, 12.0_dp, 6.0_dp)
   call emit_all_channel_routines('edge_abar_pzero', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, pzero, 6.0_dp)
   call emit_all_channel_routines('edge_abar_nzero', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, nzero, 6.0_dp)
   call emit_all_channel_routines('edge_abar_ptiny', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, ptiny, 6.0_dp)
   call emit_all_channel_routines('edge_abar_phuge', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, phuge, 6.0_dp)
   call emit_all_channel_routines('edge_abar_pinf', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, pinf, 6.0_dp)
   call emit_all_channel_routines('edge_abar_pqnan', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, pqnan, 6.0_dp)
   call emit_all_channel_routines('edge_zbar_pzero', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, pzero)
   call emit_all_channel_routines('edge_zbar_nzero', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, nzero)
   call emit_all_channel_routines('edge_zbar_ptiny', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, ptiny)
   call emit_all_channel_routines('edge_zbar_phuge', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, phuge)
   call emit_all_channel_routines('edge_zbar_pinf', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, pinf)
   call emit_all_channel_routines('edge_zbar_pqnan', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, pqnan)

   ! =========================================================================
   ! 5. Full neu_get AND direct mod_neu::neutrinos (+ neutrinos::store)
   ! =========================================================================
   ! Cutoffs & omitted args & domain guards
   call emit_both_full('cut_tmin_bad_rest', Tmin_neu, arg_not_provided, arg_not_provided, arg_not_provided, -1.0_dp, 0.0_dp, pqnan, all_on)
   call emit_both_full('cut_pzero', pzero, 8.0_dp, -1.0_dp, arg_not_provided, pqnan, 0.0_dp, pqnan, all_on)
   call emit_both_full('cut_nzero', nzero, 8.0_dp, -1.0_dp, arg_not_provided, pqnan, 0.0_dp, pqnan, all_on)
   call emit_both_full('cut_ninf', ninf, arg_not_provided, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('cut_logtmin_omitted_T', arg_not_provided, log10Tmin_neu, -1.0_dp, arg_not_provided, 0.0_dp, -1.0_dp, pqnan, all_on)
   call emit_both_full('cut_logT_ninf', 1.0d8, ninf, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('cut_T_nan_logT_7', pqnan, 7.0_dp, -1.0_dp, 5.0_dp, 0.0_dp, 0.0_dp, pqnan, all_on)
   call emit_both_full('missing_T', arg_not_provided, arg_not_provided, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('omitted_T_above_cut', arg_not_provided, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('omitted_logT_only', 1.0d8, arg_not_provided, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('logT_gt_20', 1.0d8, 20.000001_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('logT_eq_20_ok', 1.0d20, 20.0_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('T_pinf_logT_8', pinf, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('T_nan_logT_8_all_on', pqnan, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('T_nan_logT_8_all_off', pqnan, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_off)
   call emit_both_full('missing_Rho', 1.0d8, 8.0_dp, arg_not_provided, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('omitted_Rho_above_cut', 1.0d8, 8.0_dp, arg_not_provided, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('omitted_logRho_only', 1.0d8, 8.0_dp, 1.0d5, arg_not_provided, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('Rho_pzero', 1.0d8, 8.0_dp, pzero, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('Rho_nzero', 1.0d8, 8.0_dp, nzero, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('Rho_neg', 1.0d8, 8.0_dp, -1.0_dp, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('logRho_gt_20', 1.0d8, 8.0_dp, 1.0d5, 20.000001_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('logRho_eq_20_ok', 1.0d8, 8.0_dp, 1.0d20, 20.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('Rho_pinf_logRho_5', 1.0d8, 8.0_dp, pinf, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('Rho_nan_logRho_5', 1.0d8, 8.0_dp, pqnan, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('Rho_subnormal_bad', 1.0d8, 8.0_dp, psub, -323.306_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('Rho_tiny_bad', 1.0d8, 8.0_dp, ptiny, -307.65_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('abar_pzero_all_on', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, pzero, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('zbar_pzero_all_on', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, pzero, 7.5_dp, all_on)
   call emit_both_full('zbar_pzero_pair_only', 1.0d8, 8.0_dp, 1.0d5, 5.0_dp, 12.0_dp, pzero, 7.5_dp, [.true., .false., .false., .false., .false.])

   ! Ramp & astrophysical stellar profiles + all channel masks
   call emit_both_full('ramp_7p05', exp10(7.05_dp), 7.05_dp, 1.0d4, 4.0_dp, 4.0_dp, 2.0_dp, 7.5_dp, all_on)
   call emit_both_full('ramp_7p25', exp10(7.25_dp), 7.25_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('ramp_7p25_tlim_nan', exp10(7.25_dp), 7.25_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, pqnan, all_on)
   call emit_both_full('ramp_7p25_tlim_ninf', exp10(7.25_dp), 7.25_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, ninf, all_on)
   call emit_both_full('ramp_7p25_tlim_pinf', exp10(7.25_dp), 7.25_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, pinf, all_on)
   call emit_both_full('ramp_7p50_edge', exp10(7.50_dp), 7.50_dp, 1.0d5, 5.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('ramp_8p00_tlim_8p5', 1.0d8, 8.0_dp, 1.0d6, 6.0_dp, 16.0_dp, 8.0_dp, 8.5_dp, all_on)
   call emit_both_full('stellar_default_mask', 5.0d8, log10(5.0d8), 1.0d6, 6.0_dp, 13.5_dp, 6.75_dp, 7.5_dp, stellar_flags)
   call emit_both_full('co_wd_brem_blend', exp10(7.92_dp), 7.92_dp, exp10(9.65_dp), 9.65_dp, 12.0_dp, 6.0_dp, 7.5_dp, all_on)
   call emit_both_full('fe_core_collapse', exp10(9.85_dp), 9.85_dp, exp10(9.30_dp), 9.30_dp, 54.5_dp, 25.2_dp, 7.5_dp, all_on)
   call emit_both_full('reco_active_hi_z', 1.0d8, 8.0_dp, 1.0d4, 4.0_dp, 56.0_dp, 26.0_dp, 7.5_dp, all_on)
   call emit_both_full('t9_eq_10_hi', 1.0d10, 10.0_dp, 1.0d7, 7.0_dp, 28.0_dp, 14.0_dp, 7.5_dp, all_on)

   ch_flags = [.true., .false., .false., .false., .false.]
   call emit_both_full('mask_pair_only', 3.0d9, log10(3.0d9), 1.0d6, 6.0_dp, 16.0_dp, 8.0_dp, 7.5_dp, ch_flags)
   ch_flags = [.false., .true., .false., .false., .false.]
   call emit_both_full('mask_plas_only', 6.0d8, log10(6.0d8), 1.0d8, 8.0_dp, 12.0_dp, 6.0_dp, 7.5_dp, ch_flags)
   ch_flags = [.false., .false., .true., .false., .false.]
   call emit_both_full('mask_phot_only', 4.0d8, log10(4.0d8), 1.0d5, 5.0_dp, 4.0_dp, 2.0_dp, 7.5_dp, ch_flags)
   ch_flags = [.false., .false., .false., .true., .false.]
   call emit_both_full('mask_brem_only', 2.0d8, log10(2.0d8), 1.0d9, 9.0_dp, 24.0_dp, 12.0_dp, 7.5_dp, ch_flags)
   ch_flags = [.false., .false., .false., .false., .true.]
   call emit_both_full('mask_reco_only', 1.0d8, 8.0_dp, 5.0d4, log10(5.0d4), 56.0_dp, 26.0_dp, 7.5_dp, ch_flags)
   call emit_both_full('mask_all_off', 1.0d9, 9.0_dp, 1.0d7, 7.0_dp, 16.0_dp, 8.0_dp, 7.5_dp, all_off)

   close(u)
   write(*, '(A,I0,A)') 'Wrote ', row_count, ' neu_r2_oracles data rows.'

contains

   subroutine read_ver(mdir, ver)
      character(len=*), intent(in) :: mdir
      character(len=*), intent(out) :: ver
      integer :: iu, io
      ver = 'unknown'
      open(newunit=iu, file=trim(mdir)//'/data/version_number', status='old', action='read', iostat=io)
      if (io == 0) then
         read(iu, '(A)', iostat=io) ver
         close(iu)
      end if
   end subroutine read_ver

   pure function h16(x) result(h)
      real(dp), intent(in) :: x
      character(len=16) :: h
      integer(int64) :: bits
      bits = transfer(x, 0_int64)
      write(h, '(Z16.16)') bits
   end function h16

   subroutine emit_ifermi12(label, f)
      character(len=*), intent(in) :: label
      real(dp), intent(in) :: f
      real(dp) :: out
      row_count = row_count + 1
      out = ifermi12(f)
      write(u, '(A,A,I0,A,A,2(A,A))') 'IFERMI12', char(9), row_count, char(9), trim(label), &
         char(9), h16(f), char(9), h16(out)
   end subroutine emit_ifermi12

   subroutine emit_zfermim12(label, x)
      character(len=*), intent(in) :: label
      real(dp), intent(in) :: x
      real(dp) :: out
      row_count = row_count + 1
      out = zfermim12(x)
      write(u, '(A,A,I0,A,A,2(A,A))') 'ZFERMIM12', char(9), row_count, char(9), trim(label), &
         char(9), h16(x), char(9), h16(out)
   end subroutine emit_zfermim12

   subroutine emit_set_inputs_case(label, temp, logtemp, den, logden, abar, zbar)
      character(len=*), intent(in) :: label
      real(dp), intent(in) :: temp, logtemp, den, logden, abar, zbar
      type(inputs) :: inp
      real(dp) :: vals(41)
      integer :: k
      row_count = row_count + 1
      call set_inputs(inp, temp, logtemp, den, logden, abar, zbar)
      vals = [ &
         inp%temp, inp%logtemp, inp%den, inp%logden, inp%den6, &
         inp%ye, inp%deni, inp%tempi, inp%abari, inp%zbari, inp%abar, inp%zbar, &
         inp%t9, inp%xl, inp%xldt, inp%xlp5, inp%xl2, inp%xl3, inp%xl4, inp%xl5, &
         inp%xl6, inp%xl7, inp%xl8, inp%xl9, inp%xlmp5, inp%xlm1, inp%xlm2, inp%xlm3, inp%xlm4, &
         inp%rm, inp%rmdd, inp%rmda, inp%rmdz, inp%rmi, &
         inp%zeta, inp%zetadt, inp%zetadd, inp%zetada, inp%zetadz, inp%zeta2, inp%zeta3 ]
      write(u, '(A,A,I0,A,A,6(A,A))', advance='no') 'SET_INPUTS', char(9), row_count, char(9), trim(label), &
         char(9), h16(temp), char(9), h16(logtemp), char(9), h16(den), &
         char(9), h16(logden), char(9), h16(abar), char(9), h16(zbar)
      do k = 1, 41
         write(u, '(A,A)', advance='no') char(9), h16(vals(k))
      end do
      write(u, '(A)') ''
   end subroutine emit_set_inputs_case

   subroutine make_t8(temp, t8)
      real(dp), intent(in) :: temp
      type(t8s), intent(out) :: t8
      t8% t8   = temp * 1.0d-8
      t8% t812 = sqrt(t8% t8)
      t8% t832 = t8% t8 * t8% t812
      t8% t82  = t8% t8 * t8% t8
      t8% t83  = t8% t82 * t8% t8
      t8% t85  = t8% t82 * t8% t83
      t8% t86  = t8% t85 * t8% t8
      t8% t8m1 = 1.0d0 / t8% t8
      t8% t8m2 = t8% t8m1 * t8% t8m1
      t8% t8m3 = t8% t8m2 * t8% t8m1
      t8% t8m5 = t8% t8m3 * t8% t8m2
      t8% t8m6 = t8% t8m5 * t8% t8m1
   end subroutine make_t8

   subroutine emit_rate_row(routine, label, temp, logtemp, den, logden, abar, zbar, s, sdt, sdd, sda, sdz)
      character(len=*), intent(in) :: routine, label
      real(dp), intent(in) :: temp, logtemp, den, logden, abar, zbar
      real(dp), intent(in) :: s, sdt, sdd, sda, sdz
      row_count = row_count + 1
      write(u, '(A,A,I0,A,A,A,A,11(A,A))') 'RATE', char(9), row_count, char(9), &
         trim(routine), char(9), trim(label), &
         char(9), h16(temp), char(9), h16(logtemp), char(9), h16(den), &
         char(9), h16(logden), char(9), h16(abar), char(9), h16(zbar), &
         char(9), h16(s), char(9), h16(sdt), char(9), h16(sdd), char(9), h16(sda), char(9), h16(sdz)
   end subroutine emit_rate_row

   subroutine emit_all_channel_routines(label, temp, logtemp, den, logden, abar, zbar)
      character(len=*), intent(in) :: label
      real(dp), intent(in) :: temp, logtemp, den, logden, abar, zbar
      type(inputs) :: inp
      type(t8s) :: t8
      real(dp) :: s, sdt, sdd, sda, sdz

      call set_inputs(inp, temp, logtemp, den, logden, abar, zbar)
      call make_t8(inp% temp, t8)

      call pair_neu(s, sdt, sdd, sda, sdz, inp)
      call emit_rate_row('PAIR_NEU', label, temp, logtemp, den, logden, abar, zbar, s, sdt, sdd, sda, sdz)

      call plas_neu(s, sdt, sdd, sda, sdz, inp)
      call emit_rate_row('PLAS_NEU', label, temp, logtemp, den, logden, abar, zbar, s, sdt, sdd, sda, sdz)

      call phot_neu(s, sdt, sdd, sda, sdz, inp)
      call emit_rate_row('PHOT_NEU', label, temp, logtemp, den, logden, abar, zbar, s, sdt, sdd, sda, sdz)

      call brem_neu_weak_degen(s, sdt, sdd, sda, sdz, t8, inp)
      call emit_rate_row('BREM_NEU_WEAK_DEGEN', label, temp, logtemp, den, logden, abar, zbar, s, sdt, sdd, sda, sdz)

      call brem_neu_liquid_metal(s, sdt, sdd, sda, sdz, t8, inp)
      call emit_rate_row('BREM_NEU_LIQUID_METAL', label, temp, logtemp, den, logden, abar, zbar, s, sdt, sdd, sda, sdz)

      call brem_neu(s, sdt, sdd, sda, sdz, inp)
      call emit_rate_row('BREM_NEU', label, temp, logtemp, den, logden, abar, zbar, s, sdt, sdd, sda, sdz)

      call reco_neu(s, sdt, sdd, sda, sdz, inp)
      call emit_rate_row('RECO_NEU', label, temp, logtemp, den, logden, abar, zbar, s, sdt, sdd, sda, sdz)
   end subroutine emit_all_channel_routines

   subroutine emit_full_row(api, label, t, lt, rho, lrho, abar, zbar, ltlim, flags)
      character(len=*), intent(in) :: api, label
      real(dp), intent(in) :: t, lt, rho, lrho, abar, zbar, ltlim
      logical, intent(in) :: flags(num_neu_types)
      real(dp) :: loss(num_neu_rvs), sources(num_neu_types, num_neu_rvs)
      integer :: info, c, d, m
      character(len=5) :: mask_str

      loss = -999.0_dp
      sources = -999.0_dp
      info = 99
      if (api == 'NEU_GET') then
         call neu_get(t, lt, rho, lrho, abar, zbar, ltlim, flags, loss, sources, info)
      else
         call neutrinos(t, lt, rho, lrho, abar, zbar, ltlim, flags, loss, sources, info)
      end if

      do m = 1, num_neu_types
         mask_str(m:m) = merge('1', '0', flags(m))
      end do

      row_count = row_count + 1
      write(u, '(A,A,I0,A,A,A,A,A,A,7(A,A),A,I0)', advance='no') &
         'NEU_FULL', char(9), row_count, char(9), trim(api), char(9), trim(label), char(9), mask_str, &
         char(9), h16(t), char(9), h16(lt), char(9), h16(rho), char(9), h16(lrho), &
         char(9), h16(abar), char(9), h16(zbar), char(9), h16(ltlim), char(9), info
      do d = 1, num_neu_rvs
         write(u, '(A,A)', advance='no') char(9), h16(loss(d))
      end do
      do c = 1, num_neu_types
         do d = 1, num_neu_rvs
            write(u, '(A,A)', advance='no') char(9), h16(sources(c, d))
         end do
      end do
      write(u, '(A)') ''
   end subroutine emit_full_row

   subroutine emit_both_full(label, t, lt, rho, lrho, abar, zbar, ltlim, flags)
      character(len=*), intent(in) :: label
      real(dp), intent(in) :: t, lt, rho, lrho, abar, zbar, ltlim
      logical, intent(in) :: flags(num_neu_types)
      call emit_full_row('NEU_GET', label, t, lt, rho, lrho, abar, zbar, ltlim, flags)
      call emit_full_row('NEUTRINOS', label, t, lt, rho, lrho, abar, zbar, ltlim, flags)
   end subroutine emit_both_full

end program gen_neu_r2_oracles
